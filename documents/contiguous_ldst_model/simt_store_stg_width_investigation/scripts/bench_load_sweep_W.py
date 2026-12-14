#!/usr/bin/env python3
"""Controlled pure-Load (B, W, F, dtype) cold-HBM sweep using K=16 loop-carry.

Eliminates cross-warp `tl.sum` reduction distortion (amortized 1/16) and guarantees
100% cold HBM (>146-294 MB > 128 MiB L2) across B = 512 B .. 64 KB and W = 4..64.
Also probes fp16 & int8 Load at 8 KB (W=16/32/64) for LDG.b64 vs LDG.b32 inspection.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl

os.environ.setdefault("TASK_QUEUE_ENABLE", "0")


@triton.jit
def load_k16_f32(X, OUT, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    base = pid * K * BLOCK
    for i in range(K):
        acc += tl.load(X + base + i * BLOCK + lane)
    tl.store(OUT + pid * 32, tl.sum(acc, axis=0))


@triton.jit
def load_k16_f16(X, OUT, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float16)
    base = pid * K * BLOCK
    for i in range(K):
        acc += tl.load(X + base + i * BLOCK + lane)
    tl.store(OUT + pid * 32, tl.sum(acc.to(tl.float32), axis=0))


@triton.jit
def load_k16_i8(X, OUT, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.int8)
    base = pid * K * BLOCK
    for i in range(K):
        acc += tl.load(X + base + i * BLOCK + lane)
    tl.store(OUT + pid * 32, tl.sum(acc.to(tl.int32), axis=0).to(tl.float32))


class ByteColdPool:
    def __init__(self, total_bytes: int = 512 * 1024 * 1024):
        self.raw = torch.empty(total_bytes, dtype=torch.int8, device="npu")
        self.raw.fill_(1)
        torch.npu.synchronize()
        self.total_bytes = total_bytes
        self.cursor = 0

    def next_slice(self, nbytes: int, dtype: torch.dtype) -> torch.Tensor:
        step = ((nbytes + 4095) // 4096) * 4096
        if self.cursor + step > self.total_bytes:
            self.cursor = 0
        sl = self.raw[self.cursor : self.cursor + nbytes].view(dtype)
        self.cursor += step
        return sl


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
        "min_us": float(row["Min Time(us)"]),
        "avg_us": float(row["Avg Time(us)"]),
        "max_us": float(row["Max Time(us)"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=2)
    ap.add_argument("--out", type=Path, default=Path("/tmp/ldst_huge_grid/results_load_sweep_W.json"))
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    print(f"TRITON_FILE: {triton.__file__}", flush=True)
    workdir = args.out.parent
    workdir.mkdir(parents=True, exist_ok=True)

    # Wake NPU
    a = torch.randn((2048, 2048), dtype=torch.float16, device="npu")
    b = torch.randn((2048, 2048), dtype=torch.float16, device="npu")
    for _ in range(15):
        _ = a @ b
    torch.npu.synchronize()

    pool = ByteColdPool(512 * 1024 * 1024)
    out_buf = torch.zeros(20000 * 32, dtype=torch.float32, device="npu")

    K = 16
    grid_by_b = {
        512: 17920,   # 146.8 MB
        1024: 17920,  # 293.6 MB
        2048: 8960,   # 293.6 MB
        4096: 4480,   # 293.6 MB
        8192: 2240,   # 293.6 MB
        16384: 1120,  # 293.6 MB
        32768: 448,   # 234.9 MB
        65536: 224,   # 234.9 MB
    }

    # (dtype, mode, nb, W, F)
    cases = []
    for nb in sorted(grid_by_b.keys()):
        cases.append(("fp32", "simd", nb, 4, 1))
        for w in (4, 8, 16, 32, 64):
            if nb >= 128 * w:  # bpt >= 4 B (I >= 1)
                cases.append(("fp32", "simt_only", nb, w, 1))
        if nb <= 16384:
            cases.append(("fp32", "simt_only", nb, 4, 4))
            cases.append(("fp32", "simt_only", nb, 4, 8))

    # fp16 & int8 Load at 8 KB (W=16/32/64) to inspect LDG.b64 vs LDG.b32
    for dt in ("fp16", "int8"):
        cases.append((dt, "simd", 8192, 4, 1))
        for w in (16, 32, 64):
            cases.append((dt, "simt_only", 8192, w, 1))

    dtype_map = {
        "fp32": (torch.float32, 4, load_k16_f32, "load_k16_f32"),
        "fp16": (torch.float16, 2, load_k16_f16, "load_k16_f16"),
        "int8": (torch.int8, 1, load_k16_i8, "load_k16_i8"),
    }

    results = []
    for idx, (dt, mode, nb, w, f) in enumerate(cases):
        tdtype, eb, fn, kname = dtype_map[dt]
        grid = grid_by_b[nb]
        blk = nb // eb
        total_bytes = grid * K * nb
        bpt = nb / (32.0 * w)
        iv = bpt / 4.0
        kw = dict(compile_mode=mode, num_warps=w, logical_program_count_hint=grid)
        if mode == "simt_only":
            kw["superblock_factor"] = f

        def launch():
            sl = pool.next_slice(total_bytes, tdtype)
            fn[(grid,)](sl, out_buf, K=K, BLOCK=blk, **kw)

        try:
            launch()
            torch.npu.synchronize()
            stats = profile_op(launch, workdir / f"prof_ldw_{idx}_{dt}_{mode}_{nb}_w{w}_f{f}", kname, active=10)
            bw_avg = total_bytes / (stats["avg_us"] * 1000.0)
            bw_min = total_bytes / (stats["min_us"] * 1000.0)
            rec = {
                "status": "OK",
                "dtype": dt,
                "mode": mode,
                "bytes": nb,
                "K": K,
                "grid": grid,
                "total_mb": round(total_bytes / 1e6, 2),
                "W": w,
                "F": f,
                "bpt": bpt,
                "I": iv,
                "avg_us": round(stats["avg_us"], 2),
                "min_us": round(stats["min_us"], 2),
                "max_us": round(stats["max_us"], 2),
                "bw_avg_gbs": round(bw_avg, 2),
                "bw_min_gbs": round(bw_min, 2),
            }
            print(
                f"{dt:4s} {mode:9s} B={nb:5d} W={w:2d} F={f} (I={iv:4.1f}) g={grid:5d} ({total_bytes/1e6:5.1f}MB): "
                f"avg={stats['avg_us']:6.1f}us BW_avg={bw_avg:6.1f} BW_min={bw_min:6.1f} GB/s",
                flush=True,
            )
        except Exception as exc:
            rec = {"status": "ERR", "dtype": dt, "mode": mode, "bytes": nb, "W": w, "F": f, "error": str(exc)[:300]}
            print(f"{dt:4s} {mode:9s} B={nb:5d} W={w:2d} F={f}: ERR {exc}", flush=True)
        results.append(rec)

    args.out.write_text(json.dumps({"triton_file": triton.__file__, "results": results}, indent=2))
    print(f"LOAD_W_DONE {len(results)}", flush=True)


if __name__ == "__main__":
    main()
