#!/usr/bin/env python3
"""Huge-grid pure store & pure load sweep (32 B .. 64 KB) using OUR triton-ascend.

Designed to test whether a very large grid (80 .. 1,152 waves on 56 cores;
exact multiples of 56 * 16 = 896 so all 56 physical cores stay 100% saturated
for every superblock_factor F in {1, 2, 4, 8, 16}) amortizes single-op fixed
latency t0 and reaches full HBM bandwidth (~1.4 TB/s SIMD, ~1.1 TB/s SIMT).

Uses pure uninstrumented kernels timed by official NPU Profiler (`Level1 +
PipeUtilization` `Avg Time(us)`), with 100% cold HBM residency (naturally
264-294 MB > 128 MB L2 for B >= 4 KB; rotated across a 512 MB pool for B <= 2 KB).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl

os.environ.setdefault("TASK_QUEUE_ENABLE", "0")


@triton.jit
def pure_store_kernel(D, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.full([BLOCK], 1.0, dtype=tl.float32) + pid.to(tl.float32) * 0.01
    tl.store(D + offs, v)


@triton.jit
def pure_load_kernel(X, OUT, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offs)
    # 128B-strided scalar sink (32 floats = 128B per program) prevents DCE on
    # all loaded elements while adding <0.1% GM write traffic and zero false sharing.
    tl.store(OUT + pid * 32, tl.sum(x, axis=0))


class ColdPool:
    """512 MiB pool returning fresh 4KB-aligned slices so even small B misses 128 MiB L2."""

    def __init__(self, total_bytes: int = 512 * 1024 * 1024):
        n_f32 = total_bytes // 4
        self.buf = torch.empty(n_f32, dtype=torch.float32, device="npu")
        self.buf.fill_(1.25)
        torch.npu.synchronize()
        self.n_f32 = n_f32
        self.cursor = 0

    def next_slice(self, n_elems: int) -> torch.Tensor:
        step = ((n_elems + 1023) // 1024) * 1024
        if step > self.n_f32:
            raise ValueError(f"requested {step * 4} B exceeds pool")
        if self.cursor + step > self.n_f32:
            self.cursor = 0
        sl = self.buf[self.cursor : self.cursor + n_elems]
        self.cursor += step
        return sl


def choose_grid(nbytes: int, target_bytes: int = 280 * 1024 * 1024, max_grid: int = 64512) -> int:
    """Choose grid as an exact multiple of 56 * 16 = 896 (full 56-core waves up to F=16)."""
    unit = 56 * 16  # 896
    raw = (target_bytes + nbytes - 1) // nbytes
    g = ((raw + unit - 1) // unit) * unit
    g = min(g, (max_grid // unit) * unit)
    g = max(g, unit * 5)  # at least 5 full waves even at F=16 (80 waves at F=1)
    return g


def profile_op(launch_fn, output_dir: Path, kernel_name: str, active: int = 10) -> dict:
    shutil.rmtree(output_dir, ignore_errors=True)
    config = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
    )
    total_steps = 2 + 2 + active + 2
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        schedule=torch_npu.profiler.schedule(wait=0, warmup=2, active=active, repeat=1, skip_first=2),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(output_dir)),
        experimental_config=config,
    ) as prof:
        for _ in range(total_steps):
            launch_fn()
            prof.step()
    torch.npu.synchronize()
    rows = []
    for path in output_dir.rglob("op_statistic.csv"):
        with path.open(newline="") as fh:
            rows.extend(csv.DictReader(fh))
    matches = [row for row in rows if kernel_name in row.get("OP Type", "")]
    shutil.rmtree(output_dir, ignore_errors=True)
    if len(matches) != 1:
        raise RuntimeError(f"expected 1 profiler row for {kernel_name!r}, got {len(matches)}")
    row = matches[0]
    return {
        "count": int(row["Count"]),
        "min_us": float(row["Min Time(us)"]),
        "avg_us": float(row["Avg Time(us)"]),
        "max_us": float(row["Max Time(us)"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument(
        "--bytes",
        type=int,
        nargs="+",
        default=[32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536],
    )
    ap.add_argument("--factors", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--active", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("/tmp/ldst_huge_grid/results_huge.json"))
    args = ap.parse_args()

    torch_npu.npu.set_device(args.device)
    workdir = args.out.parent
    workdir.mkdir(parents=True, exist_ok=True)
    print("TRITON_FILE:", triton.__file__, flush=True)

    pool = ColdPool(512 * 1024 * 1024)
    out_sink = torch.zeros(64512 * 32, dtype=torch.float32, device="npu")
    torch.npu.synchronize()

    configs = [("simd", 4, 1)] + [("simt_only", 4, f) for f in args.factors]
    results = []

    for op in ("store", "load"):
        kernel = pure_store_kernel if op == "store" else pure_load_kernel
        kname = kernel.__name__
        for mode, w, f in configs:
            for nb in args.bytes:
                grid = choose_grid(nb)
                blk = nb // 4
                n_elems = grid * blk
                total_bytes = grid * nb
                waves_56c = grid / 56.0
                kw = dict(
                    compile_mode=mode,
                    num_warps=w,
                    superblock_factor=f,
                    logical_program_count_hint=grid,
                    physical_vector_core_count_hint=56,
                    auto_simt_scope_mode="off",
                    auto_simt_scope_dump="",
                )

                def launch():
                    sl = pool.next_slice(n_elems)
                    if op == "store":
                        kernel[(grid,)](sl, BLOCK=blk, **kw)
                    else:
                        kernel[(grid,)](sl, out_sink, BLOCK=blk, **kw)

                try:
                    # 2 warmups for compilation + JIT stability
                    for _ in range(2):
                        launch()
                    torch.npu.synchronize()
                    pdir = workdir / f"prof_{op}_{mode}_f{f}_b{nb}"
                    prof = profile_op(launch, pdir, kname, active=args.active)
                    avg_us = prof["avg_us"]
                    ns_per_wave56 = avg_us * 1000.0 / waves_56c
                    bw_gbs = total_bytes / (avg_us * 1000.0)
                    rec = {
                        "status": "OK",
                        "op": op,
                        "mode": mode,
                        "W": w,
                        "F": f,
                        "grid": grid,
                        "waves_56c": int(waves_56c),
                        "bytes": nb,
                        "total_mb": round(total_bytes / 1e6, 2),
                        "avg_us": round(avg_us, 3),
                        "min_us": round(prof["min_us"], 3),
                        "max_us": round(prof["max_us"], 3),
                        "ns_per_wave56": round(ns_per_wave56, 1),
                        "bw_gbs": round(bw_gbs, 2),
                    }
                    print(
                        f"{op:5s} {mode:9s} W={w} F={f:2d} B={nb:5d}B grid={grid:5d} ({rec['total_mb']:6.1f}MB): "
                        f"avg={avg_us:8.2f}us  ns/w56={ns_per_wave56:7.1f}ns  BW={bw_gbs:7.1f} GB/s",
                        flush=True,
                    )
                except Exception as exc:
                    rec = {
                        "status": "FAIL",
                        "op": op,
                        "mode": mode,
                        "W": w,
                        "F": f,
                        "grid": grid,
                        "bytes": nb,
                        "error": f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
                    }
                    print(
                        f"{op:5s} {mode:9s} W={w} F={f:2d} B={nb:5d}B grid={grid:5d}: FAIL {rec['error']}",
                        flush=True,
                    )
                results.append(rec)

    args.out.write_text(
        json.dumps({"triton_file": triton.__file__, "results": results}, indent=2),
        encoding="utf-8",
    )
    print("HUGE_GRID_DONE", len(results), flush=True)


if __name__ == "__main__":
    main()
