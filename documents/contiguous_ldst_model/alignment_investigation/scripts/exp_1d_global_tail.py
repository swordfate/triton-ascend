#!/usr/bin/env python3
"""Verify whether real-world 1D global tail `offs = pid*BLOCK + lane; offs < TOTAL_N`
(where ONLY 1 of 224 blocks is a tail!) degrades ALL 224 blocks on SIMT or only the last block!"""
import csv
import os
import shutil
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl

OUT_DIR = Path("/home/c00946898/cal_align_probe/exp_1d_global_tail")
PROF_ROOT = OUT_DIR / "_prof_tmp"


@triton.jit
def k_global_copy(X, Y, TOTAL_N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < TOTAL_N
    x = tl.load(X + offs, mask=m, other=0)
    tl.store(Y + offs, x, mask=m)


@triton.jit
def k_global_store(Y, TOTAL_N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < TOTAL_N
    v = tl.full((BLOCK,), 1, dtype=Y.dtype.element_ty)
    tl.store(Y + offs, v, mask=m)


@triton.jit
def k_burn(X, Y, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + offs, tl.load(X + offs) + 1.0)


def main():
    torch.npu.set_device(0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = str(OUT_DIR / "cache")

    # g = 896, BLOCK = 16384 -> total = 14 MiB (L2 hot, ~15-60 us, 16 full waves on 56 cores!)
    # ONLY 1 out of 896 blocks (0.11% of blocks!) is a tail block!
    g = 896
    BLK_I8 = 16384
    BLK_F16 = 8192
    BLK_F32 = 4096
    xi8 = torch.ones((g * BLK_I8 + 4096,), dtype=torch.int8, device="npu")
    yi8 = torch.zeros_like(xi8)
    xf16 = torch.ones((g * BLK_F16 + 4096,), dtype=torch.float16, device="npu")
    yf16 = torch.zeros_like(xf16)
    xf32 = torch.ones((g * BLK_F32 + 4096,), dtype=torch.float32, device="npu")
    yf32 = torch.zeros_like(xf32)

    items = []
    for dt_name, xt, yt, blk in [
        ("int8", xi8, yi8, BLK_I8),
        ("fp16", xf16, yf16, BLK_F16),
        ("fp32", xf32, yf32, BLK_F32),
    ]:
        full_n = g * blk
        for label, tot_n in [
            ("exact_full", full_n),
            ("minus_32e",  full_n - 32),   # % 16 == 0
            ("minus_1e",   full_n - 1),    # % 16 != 0 (ONLY 1/896 blocks has 1 masked elem!)
        ]:
            for op, fn, args in [
                ("copy",  k_global_copy,  (xt, yt, tot_n)),
                ("store", k_global_store, (yt, tot_n)),
            ]:
                for cm, fac, rw in [("simd", 1, 4), ("simt_only", 1, 16), ("simt_only", 4, 16)]:
                    rname = "simd" if cm == "simd" else f"simt_f{fac}"
                    kw = dict(BLOCK=blk, num_warps=rw, compile_mode=cm, superblock_factor=fac,
                              logical_program_count_hint=g, physical_vector_core_count_hint=56,
                              auto_simt_scope_mode="off")
                    cid = f"glob_{dt_name}_{op}_{label}"
                    items.append((cid, rname, fn.__name__, lambda fn=fn, args=args, kw=kw: fn[(g,)](*args, **kw)))

    for _, _, _, call in items:
        for _ in range(3):
            call()
    torch.npu.synchronize()

    # Wake clock to 1650 MHz
    for _ in range(25):
        k_burn[(224,)](xf32, yf32, BLOCK=4096, num_warps=4, compile_mode="simd", auto_simt_scope_mode="off")
    torch.npu.synchronize()

    shutil.rmtree(PROF_ROOT, ignore_errors=True)
    PROF_ROOT.mkdir(parents=True, exist_ok=True)
    cfg = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
    )
    REPS = 8
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        record_shapes=False, profile_memory=False, with_stack=False,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(PROF_ROOT)),
        experimental_config=cfg,
    ):
        for _, _, _, call in items:
            for _ in range(REPS):
                call()
        torch.npu.synchronize()

    krows = []
    for p in sorted(PROF_ROOT.rglob("kernel_details.csv")):
        with p.open(newline="", encoding="utf-8", errors="ignore") as fh:
            for row in csv.DictReader(fh):
                nm = row.get("Name", "") or row.get("Type", "")
                if nm.startswith("k_global_"):
                    krows.append((nm, float(row["Duration(us)"])))
    assert len(krows) == len(items) * REPS, f"{len(krows)} != {len(items)*REPS}"

    res = {}
    for i, (cid, rname, kname, _) in enumerate(items):
        durs = [d for _, d in krows[i * REPS + 2:(i + 1) * REPS]]
        res[(cid, rname)] = sum(durs) / len(durs)

    print(f"\n=== REAL-WORLD 1D GLOBAL TAIL (g=896 blocks; ONLY 1/896 = 0.11% is a tail!) ===")
    print(f"{'Case':34s} | {'simd':>15s} | {'simt_f1':>15s} | {'simt_f4':>15s}")
    print("-" * 88)
    seen = []
    for cid, _, _, _ in items:
        if cid not in seen:
            seen.append(cid)
    for cid in seen:
        base_cid = cid.rsplit("_", 2)[0] + "_exact_full"
        if cid.endswith("_exact_full"):
            base_cid = None
        cols = []
        for r in ("simd", "simt_f1", "simt_f4"):
            v = res[(cid, r)]
            if base_cid:
                b = res[(base_cid, r)]
                cols.append(f"{v:6.2f}({(v-b)/b*100:+5.1f}%)")
            else:
                cols.append(f"{v:6.2f}us       ")
        print(f"{cid:34s} | {cols[0]:>15s} | {cols[1]:>15s} | {cols[2]:>15s}")


if __name__ == "__main__":
    main()
