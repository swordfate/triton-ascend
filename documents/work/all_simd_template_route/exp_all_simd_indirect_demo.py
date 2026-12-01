import argparse
import csv
import glob
import json
import os
import statistics
import tempfile
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def dot_kloop_indirect_gather_kernel(
    a_ptr, b_ptr, idx_ptr, tbl_ptr, out_ptr,
    K_ITERS: tl.constexpr,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
):
    """Matmul K-loop with indirect per-row scale lookup inside the K-loop."""
    pid = tl.program_id(0)
    offs_m = tl.arange(0, M)
    offs_n = tl.arange(0, N)
    offs_k = tl.arange(0, K)
    acc = tl.zeros((M, N), dtype=tl.float32)
    for ki in range(K_ITERS):
        a_off = (pid * K_ITERS + ki) * M * K + offs_m[:, None] * K + offs_k[None, :]
        b_off = (pid * K_ITERS + ki) * K * N + offs_k[:, None] * N + offs_n[None, :]
        a = tl.load(a_ptr + a_off)
        b = tl.load(b_ptr + b_off)
        idx = tl.load(idx_ptr + (pid * K_ITERS + ki) * M + offs_m)
        scale = tl.load(tbl_ptr + idx)
        c_part = tl.dot(a, b)
        acc += c_part * scale[:, None]
    out_off = pid * M * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr + out_off, acc)


def reference_torch(A, B, idx, tbl):
    c = torch.matmul(A.float(), B.float())
    scale = tbl[idx.long()].unsqueeze(-1)
    return (c * scale).sum(dim=1)


def measure_event_us(fn, grid, args, kw, warmup=10, repeats=30):
    for _ in range(warmup):
        fn[grid](*args, **kw)
    torch.npu.synchronize()
    vals = []
    for _ in range(repeats):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        fn[grid](*args, **kw)
        e.record()
        torch.npu.synchronize()
        vals.append(s.elapsed_time(e) * 1000.0)
    return {
        "median_us": statistics.median(vals),
        "mean_us": statistics.mean(vals),
        "min_us": min(vals),
        "max_us": max(vals),
    }


def measure_profiler_us(fn, grid, args, kw, warmup=5, repeats=15):
    for _ in range(warmup):
        fn[grid](*args, **kw)
    torch.npu.synchronize()
    with tempfile.TemporaryDirectory() as prof_dir:
        exp_cfg = torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        )
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU],
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(prof_dir),
            experimental_config=exp_cfg,
        ):
            for _ in range(repeats):
                fn[grid](*args, **kw)
            torch.npu.synchronize()

        csvs = glob.glob(os.path.join(prof_dir, "**", "kernel_details.csv"), recursive=True)
        durs = []
        for cpath in csvs:
            with open(cpath, newline="") as f:
                for row in csv.DictReader(f):
                    if "dot_kloop_indirect_gather_kernel" in row.get("Name", ""):
                        durs.append(float(row["Duration(us)"]))
        if not durs:
            return None
        return {
            "count": len(durs),
            "median_us": statistics.median(durs),
            "mean_us": statistics.mean(durs),
            "min_us": min(durs),
            "max_us": max(durs),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--grid", type=int, default=448)
    ap.add_argument("--k-iters", type=int, default=16)
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--K", type=int, default=32)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    G, KI, M, N, K = args.grid, args.k_iters, args.M, args.N, args.K
    A = torch.randn(G, KI, M, K, device="npu", dtype=torch.float16) * 0.25
    B = torch.randn(G, KI, K, N, device="npu", dtype=torch.float16) * 0.25
    idx = torch.randint(0, 16384, (G, KI, M), device="npu", dtype=torch.int32)
    tbl = torch.randn(16384, device="npu", dtype=torch.float32) * 0.5
    ref = reference_torch(A, B, idx, tbl)

    A_flat = A.contiguous()
    B_flat = B.contiguous()
    idx_flat = idx.contiguous()

    modes = [
        (
            "auto",
            dict(
                compile_mode="simd_simt",
                auto_simt_scope_mode="auto",
                auto_simt_scope_dump=str(outdir / "auto.route.json"),
                logical_program_count_hint=G,
            ),
        ),
        ("simd", dict(compile_mode="simd")),
        ("simd_simt_template", dict(compile_mode="simd_simt_template")),
        ("simt_only", dict(compile_mode="simt_only")),
    ]

    summary = {"config": dict(grid=G, k_iters=KI, M=M, N=N, K=K), "modes": {}}
    for mode_name, extra_kw in modes:
        C = torch.empty(G, M, N, device="npu", dtype=torch.float32)
        kw = dict(K_ITERS=KI, M=M, N=N, K=K, **extra_kw)
        compiled = dot_kloop_indirect_gather_kernel[(G,)](A_flat, B_flat, idx_flat, tbl, C, **kw)
        torch.npu.synchronize()

        max_err = (C - ref).abs().max().item()
        ok = torch.allclose(C, ref, rtol=1e-2, atol=2e-2)

        for ir_key in ("ttir", "ttadapter"):
            if ir_key in compiled.asm:
                (outdir / f"{mode_name}.{ir_key}.mlir").write_text(compiled.asm[ir_key], encoding="utf-8")

        ttad = compiled.asm.get("ttadapter", "")
        route_info = None
        if mode_name == "auto":
            rpath = outdir / "auto.route.json"
            if rpath.exists():
                route_info = json.loads(rpath.read_text().strip().splitlines()[-1])

        bench_kw = {k: v for k, v in kw.items() if k != "auto_simt_scope_dump"}
        ev = measure_event_us(dot_kloop_indirect_gather_kernel, (G,), (A_flat, B_flat, idx_flat, tbl, C), bench_kw)
        prof = measure_profiler_us(dot_kloop_indirect_gather_kernel, (G,), (A_flat, B_flat, idx_flat, tbl, C), bench_kw)

        entry = {
            "metadata_compile_mode": getattr(compiled.metadata, "compile_mode", None),
            "metadata_parallel_mode": getattr(compiled.metadata, "parallel_mode", None),
            "correct": ok,
            "max_abs_err": max_err,
            "ir_signals": {
                "has_ExtractedLoadOrStore": "ExtractedLoadOrStore" in ttad,
                "has_func_call": "func.call" in ttad or "call @" in ttad,
                "call_lines": [ln.strip() for ln in ttad.splitlines() if "call @" in ln or "func.func private @" in ln],
                "scf_for_count": ttad.count("scf.for "),
            },
            "event_us": ev,
            "profiler_us": prof,
        }
        if route_info:
            entry["route"] = {
                "recommended_decision_kind": route_info.get("recommended_decision_kind"),
                "effective_decision_kind": route_info.get("effective_decision_kind"),
                "candidate_costs": route_info.get("candidate_costs"),
                "candidate_elapsed_costs": route_info.get("candidate_elapsed_costs"),
            }
        summary["modes"][mode_name] = entry
        print(
            f"[{mode_name}] compile_mode={entry['metadata_compile_mode']} "
            f"parallel_mode={entry['metadata_parallel_mode']} ok={ok} (max_err={max_err:.4e}) "
            f"extracted={entry['ir_signals']['has_ExtractedLoadOrStore']} "
            f"calls={entry['ir_signals']['call_lines']} "
            f"event_med={ev['median_us']:.2f}us "
            f"prof_med={(prof['median_us'] if prof else -1):.2f}us"
        )
        if route_info:
            print(f"  route: eff={entry['route']['effective_decision_kind']} costs={entry['route']['candidate_costs']}")

    (outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary to {outdir / 'summary.json'}")


if __name__ == "__main__":
    main()
