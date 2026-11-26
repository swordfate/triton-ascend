#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IR dump 诊断：检查 LIND/SIND 的 load/store 在 SIMD/SIMT 下降宽度是否被窄化。

背景：fp32 SIMT 实测显示 load_per_iter 在 256B~16KB 区间恒定 ~115ns，
不随 tile 尺寸增长。假设 (a) 编译器把 load 窄化到 sink 使用的 lane0；
假设 (b) load 真的快到被固定开销掩盖。本脚本 dump TTIR/NPUIR 人工检查。

用法（37）：
  python3 ir_dump.py --mode simd --out /tmp/ir_simd
  python3 ir_dump.py --mode simt_only --out /tmp/ir_simt
"""
import argparse
from pathlib import Path

import torch
import triton

import kernels_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("simd", "simt_only"), default="simd")
    ap.add_argument("--out", type=Path, default=Path("/tmp/ir_dump"))
    ap.add_argument("--block", type=int, default=1024)
    args = ap.parse_args()

    torch.manual_seed(0)
    grid = 1
    n = args.block * 16
    inp = torch.zeros(n, dtype=torch.float32, device="npu")
    sink = torch.zeros(n, dtype=torch.float32, device="npu")
    out = torch.zeros(n, dtype=torch.float32, device="npu")

    binary = kernels_all.lp_lind[(grid,)](
        inp, sink, n,
        num_warps=4,
        compile_mode=args.mode,
        superblock_factor=1,
        logical_program_count_hint=grid,
        physical_vector_core_count_hint=56,
        auto_simt_scope_mode="off",
        auto_simt_scope_dump="",
        T=16, BLOCK=args.block, MASKED=False, L=1,
    )
    torch.npu.synchronize()
    print("asm keys:", list(binary.asm.keys()))
    outdir = args.out
    outdir.mkdir(parents=True, exist_ok=True)
    for key in ("ttir", "ttadapter", "npuir"):
        value = binary.asm.get(key)
        if isinstance(value, str):
            (outdir / f"lind.{key}").write_text(value, encoding="utf-8")
            print(f"dumped lind.{key} ({len(value)} chars)")

    binary2 = kernels_all.lp_lsind[(grid,)](
        inp, out, n,
        num_warps=4,
        compile_mode=args.mode,
        superblock_factor=1,
        logical_program_count_hint=grid,
        physical_vector_core_count_hint=56,
        auto_simt_scope_mode="off",
        auto_simt_scope_dump="",
        T=16, BLOCK=args.block, MASKED=False, L=1,
    )
    torch.npu.synchronize()
    for key in ("ttir", "ttadapter", "npuir"):
        value = binary2.asm.get(key)
        if isinstance(value, str):
            (outdir / f"ls.{key}").write_text(value, encoding="utf-8")
            print(f"dumped ls.{key} ({len(value)} chars)")
    print("DUMP_DONE")


if __name__ == "__main__":
    main()
