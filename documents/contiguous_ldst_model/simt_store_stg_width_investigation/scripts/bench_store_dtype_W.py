#!/usr/bin/env python3
"""Test whether SIMT Store 2.4x HBM cliff depends on bytes/thread (bpt=4*I) or elements/thread (ept).

Sweeps fp32 (4B), fp16 (2B), int8 (1B) at fixed B=8KB & B=16KB (293.6 MB > 2x L2) across W=16/32/64.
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
def store_fp32(D, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.full([BLOCK], 1.0, dtype=tl.float32) + pid.to(tl.float32) * 0.01
    tl.store(D + offs, v)


@triton.jit
def store_fp16(D, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = (tl.full([BLOCK], 1.0, dtype=tl.float16) + (pid % 17).to(tl.float16))
    tl.store(D + offs, v)


@triton.jit
def store_int8(D, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = (tl.full([BLOCK], 1, dtype=tl.int8) + (pid % 17).to(tl.int8))
    tl.store(D + offs, v)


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
    ap.add_argument("--out", type=Path, default=Path("/tmp/ldst_huge_grid/results_store_dtype_W.json"))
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
    dtype_map = {
        "fp32": (torch.float32, 4, store_fp32, "store_fp32"),
        "fp16": (torch.float16, 2, store_fp16, "store_fp16"),
        "int8": (torch.int8, 1, store_int8, "store_int8"),
    }

    cases = []
    for dt in ("fp32", "fp16", "int8"):
        for w in (16, 32, 64):
            cases.append((dt, 8192, 35840, w))
    for dt in ("fp32", "fp16", "int8"):
        for w in (32, 64):
            cases.append((dt, 16384, 17920, w))

    results = []
    for idx, (dt, nb, grid, w) in enumerate(cases):
        tdtype, eb, fn, kname = dtype_map[dt]
        blk = nb // eb
        total_bytes = grid * nb
        bpt = nb / (32.0 * w)
        ept = blk / (32.0 * w)
        iv = bpt / 4.0
        kw = dict(compile_mode="simt_only", num_warps=w, superblock_factor=1, logical_program_count_hint=grid)

        def launch():
            sl = pool.next_slice(total_bytes, tdtype)
            fn[(grid,)](sl, BLOCK=blk, **kw)

        try:
            launch()
            torch.npu.synchronize()
            stats = profile_op(launch, workdir / f"prof_dt_{idx}_{dt}_{nb}_w{w}", kname, active=10)
            bw_avg = total_bytes / (stats["avg_us"] * 1000.0)
            bw_min = total_bytes / (stats["min_us"] * 1000.0)
            rec = {
                "status": "OK",
                "dtype": dt,
                "elem_bytes": eb,
                "bytes": nb,
                "grid": grid,
                "total_mb": round(total_bytes / 1e6, 2),
                "W": w,
                "bpt": bpt,
                "I": iv,
                "ept": ept,
                "avg_us": round(stats["avg_us"], 2),
                "min_us": round(stats["min_us"], 2),
                "max_us": round(stats["max_us"], 2),
                "bw_avg_gbs": round(bw_avg, 2),
                "bw_min_gbs": round(bw_min, 2),
            }
            print(
                f"{dt:4s} B={nb:5d} W={w:2d} | bpt={bpt:4.1f}B (I={iv:3.1f}) ept={ept:4.1f} | "
                f"avg={stats['avg_us']:6.1f}us BW_avg={bw_avg:6.1f} BW_min={bw_min:6.1f} GB/s",
                flush=True,
            )
        except Exception as exc:
            rec = {"status": "ERR", "dtype": dt, "bytes": nb, "W": w, "bpt": bpt, "ept": ept, "error": str(exc)[:300]}
            print(f"{dt:4s} B={nb:5d} W={w:2d}: ERR {exc}", flush=True)
        results.append(rec)

    args.out.write_text(json.dumps({"triton_file": triton.__file__, "results": results}, indent=2))
    print(f"DTYPE_W_DONE {len(results)}", flush=True)


if __name__ == "__main__":
    main()
