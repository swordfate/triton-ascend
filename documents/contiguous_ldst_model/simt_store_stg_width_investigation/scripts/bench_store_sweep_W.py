#!/usr/bin/env python3
"""Controlled W / I sweep on true-HBM (>275 MB) SIMT Store (and Load sanity reference).

Disentangles `I = B / (128 * W)` vs `128 MB L2 write-buffer` on Ascend 950PR using OUR triton-ascend.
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
    tl.store(OUT + pid * 32, tl.sum(x, axis=0))


class ColdPool:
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
    ap.add_argument("--out", type=Path, default=Path("/tmp/ldst_huge_grid/results_store_sweep_W.json"))
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    print(f"TRITON_FILE: {triton.__file__}", flush=True)
    workdir = args.out.parent
    workdir.mkdir(parents=True, exist_ok=True)

    pool = ColdPool(512 * 1024 * 1024)
    out_buf = torch.zeros(300000 * 32, dtype=torch.float32, device="npu")

    # (op, nb, grid, W, F, tag)
    cases = [
        # 1) B=1KB true-HBM (>2x L2 = 275 MB) vs L2-inside (66 MB) at I=2
        ("store", 1024, 64512, 4, 1, "1KB_L2_66MB"),
        ("store", 1024, 268800, 4, 1, "1KB_HBM_275MB"),
        ("store", 1024, 268800, 8, 1, "1KB_HBM_275MB"),
        # 2) B=8KB true-HBM (293.6 MB): W=4..64 -> I=16..1
        ("store", 8192, 35840, 4, 1, "8KB_HBM_294MB"),
        ("store", 8192, 35840, 8, 1, "8KB_HBM_294MB"),
        ("store", 8192, 35840, 16, 1, "8KB_HBM_294MB"),
        ("store", 8192, 35840, 32, 1, "8KB_HBM_294MB"),
        ("store", 8192, 35840, 64, 1, "8KB_HBM_294MB"),
        # 3) B=16KB true-HBM (293.6 MB): W=4..64 -> I=32..2
        ("store", 16384, 17920, 4, 1, "16KB_HBM_294MB"),
        ("store", 16384, 17920, 8, 1, "16KB_HBM_294MB"),
        ("store", 16384, 17920, 16, 1, "16KB_HBM_294MB"),
        ("store", 16384, 17920, 32, 1, "16KB_HBM_294MB"),
        ("store", 16384, 17920, 64, 1, "16KB_HBM_294MB"),
        # 4) B=32KB true-HBM (293.6 MB): W=4,16,32,64 -> I=64,16,8,4
        ("store", 32768, 8960, 4, 1, "32KB_HBM_294MB"),
        ("store", 32768, 8960, 16, 1, "32KB_HBM_294MB"),
        ("store", 32768, 8960, 32, 1, "32KB_HBM_294MB"),
        ("store", 32768, 8960, 64, 1, "32KB_HBM_294MB"),
        # 5) Sanity reference: B=16KB Load true-HBM (293.6 MB): W=4,16,32,64 -> I=32,8,4,2
        ("load", 16384, 17920, 4, 1, "16KB_LOAD_HBM"),
        ("load", 16384, 17920, 16, 1, "16KB_LOAD_HBM"),
        ("load", 16384, 17920, 32, 1, "16KB_LOAD_HBM"),
        ("load", 16384, 17920, 64, 1, "16KB_LOAD_HBM"),
    ]

    # Wake NPU
    a = torch.randn((2048, 2048), dtype=torch.float16, device="npu")
    b = torch.randn((2048, 2048), dtype=torch.float16, device="npu")
    for _ in range(15):
        _ = a @ b
    torch.npu.synchronize()

    results = []
    for idx, (op, nb, grid, w, f, tag) in enumerate(cases):
        blk = nb // 4
        n_elems = grid * blk
        total_bytes = grid * nb
        iv = nb / (128.0 * w)
        kw = dict(compile_mode="simt_only", num_warps=w, superblock_factor=f, logical_program_count_hint=grid)
        kname = "pure_store_kernel" if op == "store" else "pure_load_kernel"

        def launch():
            sl = pool.next_slice(n_elems)
            if op == "store":
                pure_store_kernel[(grid,)](sl, BLOCK=blk, **kw)
            else:
                pure_load_kernel[(grid,)](sl, out_buf, BLOCK=blk, **kw)

        try:
            launch()
            torch.npu.synchronize()
            stats = profile_op(launch, workdir / f"prof_w_{idx}_{op}_{nb}_w{w}", kname, active=10)
            avg_us = stats["avg_us"]
            min_us = stats["min_us"]
            bw_avg = total_bytes / (avg_us * 1000.0)
            bw_min = total_bytes / (min_us * 1000.0)
            ns_w56 = (avg_us * 1000.0) / (grid / 56.0)
            rec = {
                "status": "OK",
                "tag": tag,
                "op": op,
                "bytes": nb,
                "grid": grid,
                "total_mb": round(total_bytes / 1e6, 2),
                "W": w,
                "F": f,
                "I": iv,
                "avg_us": round(avg_us, 2),
                "min_us": round(min_us, 2),
                "max_us": round(stats["max_us"], 2),
                "ns_w56": round(ns_w56, 2),
                "bw_avg_gbs": round(bw_avg, 2),
                "bw_min_gbs": round(bw_min, 2),
            }
            print(
                f"{tag:15s} {op:5s} B={nb:5d} W={w:2d} I={iv:4.1f} g={grid:6d} ({total_bytes/1e6:5.1f}MB): "
                f"avg={avg_us:6.1f}us min={min_us:6.1f}us BW_avg={bw_avg:6.1f} BW_min={bw_min:6.1f} GB/s",
                flush=True,
            )
        except Exception as exc:
            rec = {"status": "ERR", "tag": tag, "op": op, "bytes": nb, "W": w, "I": iv, "error": str(exc)[:300]}
            print(f"{tag:15s} {op:5s} B={nb:5d} W={w:2d} I={iv:4.1f}: ERR {exc}", flush=True)
        results.append(rec)

    args.out.write_text(json.dumps({"triton_file": triton.__file__, "results": results}, indent=2))
    print(f"SWEEP_W_DONE {len(results)}", flush=True)


if __name__ == "__main__":
    main()
