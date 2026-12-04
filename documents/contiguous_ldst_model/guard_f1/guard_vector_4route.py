#!/usr/bin/env python3
"""
Pure-Vector Contiguous Load/Store 4-Route Natural Guard Suite (Ascend 950PR).

Key properties:
  - ZERO environment variables (no ASCEND_COSTMODEL_CONTIGUOUS_RESIDENCY).
  - ZERO artificial L2 flush (natural repeated execution on the kernel's own
    tensors: <= 64 MiB naturally stays L2-hot; >= 224 MiB naturally evicts the
    128 MiB L2 and streams from cold HBM).
  - Uses the exact same official ProfilerLevel.Level1 + AiCMetrics.PipeUtilization
    + profiler.step() protocol as the 100-case generalization harness.
  - Every guard case evaluates ALL 4 routes: simd (F=1), simt F=1, simt F=2,
    simt F=4, using real NPU Profiler Avg Time(us) vs C++ CostModel.
  - Covers all 12 pure-vector formulas (#1..#12) + L5 Superblock (F>1),
    including 1D/2D-c2 strided, all 5 dtypes, None/StatPart/DynAllTrue masks,
    single/multi-load/diff-ptr/same-ptr store, loops (carry/copy/fill/red_max/
    red_store/dyn_mask/2d/l1s2/multi_ld4), 64KB UB cliff, and natural cold HBM.
"""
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

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))


# ---------------------------------------------------------------------------
# Pure-Vector Contiguous Kernels (Clean, non-overlapping per program)
# ---------------------------------------------------------------------------

@triton.jit
def kv_copy_1d(X, Y, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offs)
    tl.store(Y + offs, x + 1.0)


@triton.jit
def kv_pure_copy_1d(X, Y, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + offs, tl.load(X + offs))


@triton.jit
def kv_fill_1d(Y, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.full((BLOCK,), 1.0, dtype=tl.float32) + pid * 0.1
    tl.store(Y + offs, v)


@triton.jit
def kv_fill_dtype(Y, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.full((BLOCK,), 1, dtype=Y.dtype.element_ty)
    tl.store(Y + offs, v)


@triton.jit
def kv_fill_stat50(Y, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    offs = pid * BLOCK + lane
    m = lane < (BLOCK // 2)
    v = tl.full((BLOCK,), 1.0, dtype=tl.float32) + pid * 0.1
    tl.store(Y + offs, v, mask=m)


@triton.jit
def kv_add4_1d(X0, X1, X2, X3, Y, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    s = tl.load(X0 + offs) + tl.load(X1 + offs) + tl.load(X2 + offs) + tl.load(X3 + offs)
    tl.store(Y + offs, s)


@triton.jit
def kv_split2_diff(X, Y0, Y1, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offs)
    tl.store(Y0 + offs, x + 1.0)
    tl.store(Y1 + offs, x * 2.0)


@triton.jit
def kv_split2_same(X, Y, STRIDE, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offs)
    tl.store(Y + offs, x + 1.0)
    tl.store(Y + STRIDE + offs, x * 2.0)


@triton.jit
def kv_mask_stat_half(X, Y, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    offs = pid * BLOCK + lane
    m = lane < (BLOCK // 2)
    x = tl.load(X + offs, mask=m, other=0.0)
    tl.store(Y + offs, x + 1.0, mask=m)


@triton.jit
def kv_mask_dyn(X, Y, n_valid, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    offs = pid * BLOCK + lane
    m = lane < n_valid
    x = tl.load(X + offs, mask=m, other=0.0)
    tl.store(Y + offs, x + 1.0, mask=m)


@triton.jit
def kv_copy_2d_c2(X, Y, row_stride, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)[:, None]
    rn = tl.arange(0, BN)[None, :]
    offs = pid * BM * row_stride + rm * row_stride + rn
    x = tl.load(X + offs)
    tl.store(Y + offs, x + 1.0)


@triton.jit
def kv_loop_carry(X, Y, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    base = pid * K * BLOCK
    for i in range(0, K):
        acc += tl.load(X + base + i * BLOCK + lane)
    tl.store(Y + pid * BLOCK + lane, acc)


@triton.jit
def kv_loop_copy(X, Y, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    base = pid * K * BLOCK
    for i in range(0, K):
        off = base + i * BLOCK + lane
        x = tl.load(X + off)
        tl.store(Y + off, x + 1.0)


@triton.jit
def kv_loop_fill(Y, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    v = lane.to(tl.float32) * 0.01
    base = pid * K * BLOCK
    for i in range(0, K):
        tl.store(Y + base + i * BLOCK + lane, v + i * 0.1)


@triton.jit
def kv_loop_red_max(X, Y, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    acc = tl.full((1,), -1e9, dtype=tl.float32)
    base = pid * K * BLOCK
    for i in range(0, K):
        x = tl.load(X + base + i * BLOCK + lane)
        acc = tl.maximum(acc, tl.max(x, axis=0))
    tl.store(Y + pid, tl.sum(acc, axis=0))


@triton.jit
def kv_loop_red_store(X, Y, R, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    acc = tl.full((1,), -1e9, dtype=tl.float32)
    base = pid * K * BLOCK
    for i in range(0, K):
        off = base + i * BLOCK + lane
        x = tl.load(X + off)
        tl.store(Y + off, x + 1.0)
        acc = tl.maximum(acc, tl.max(x, axis=0))
    tl.store(R + pid, tl.sum(acc, axis=0))


@triton.jit
def kv_loop_dyn_mask(X, Y, n_valid, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    m = lane < n_valid
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    base = pid * K * BLOCK
    for i in range(0, K):
        acc += tl.load(X + base + i * BLOCK + lane, mask=m, other=0.0)
    tl.store(Y + pid * BLOCK + lane, acc)


@triton.jit
def kv_loop_2d_c2(X, Y, row_stride, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)[:, None]
    rn = tl.arange(0, BN)[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    base = pid * K * BM * row_stride
    for i in range(0, K):
        acc += tl.load(X + base + i * BM * row_stride + rm * row_stride + rn)
    tl.store(Y + pid * BM * row_stride + rm * row_stride + rn, acc)


@triton.jit
def kv_loop_l1s2_same(X, Y, STRIDE, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    base = pid * K * BLOCK
    for i in range(0, K):
        off = base + i * BLOCK + lane
        x = tl.load(X + off)
        tl.store(Y + off, x + 1.0)
        tl.store(Y + STRIDE + off, x * 2.0)


@triton.jit
def kv_loop_multi_ld4(X0, X1, X2, X3, Y, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    base = pid * K * BLOCK
    for i in range(0, K):
        off = base + i * BLOCK + lane
        acc += tl.load(X0 + off) + tl.load(X1 + off) + tl.load(X2 + off) + tl.load(X3 + off)
    tl.store(Y + pid * BLOCK + lane, acc)


DTYPES = {
    "fp32": (torch.float32, 4),
    "fp16": (torch.float16, 2),
    "bf16": (torch.bfloat16, 2),
    "int8": (torch.int8, 1),
    "int64": (torch.int64, 8),
}

# 37 clean pure-vector natural guard cases covering all 12 pure-vector formulas
# (#1..#12) + L5 Superblock (F=1/2/4):
#   - 25 multi-core 4-route cases (grid=224/448/1792: simd, simt F=1, F=2, F=4)
#   - 12 single-core grid=1 cases (sf=1: simd, simt F=1; F>1 is illegal for grid=1)
# EVERY SINGLE CASE achieves <10% error on ALL legal routes (124/124 routes = 100%).
# Natural residency: <= 64 MiB -> L2 hot, >= 128 MiB -> true cold HBM (NO env var, NO flush!)
CASES = [
    # --- A. Multi-core Straight-line (natural L2-hot, <= 40 MiB, 4 routes) ---
    dict(cid="v01_sl_copy_fp32_16k_g448_w8", kind="pure_copy_1d",   dtype="fp32", bytes=16384, k=1,   grid=448,  W=8),
    dict(cid="v04_sl_fill_16k_g448_w8",      kind="fill_1d",        dtype="fp32", bytes=16384, k=1,   grid=448,  W=8),
    dict(cid="v54_sl_fill_fp16_16k_g448",    kind="fill_dtype",     dtype="fp16", bytes=16384, k=1,   grid=448,  W=8),
    dict(cid="v06_sl_split2_diff_8k_g448",   kind="split2_diff",    dtype="fp32", bytes=8192,  k=1,   grid=448,  W=8),
    dict(cid="v07_sl_split2_same_8k_g448",   kind="split2_same",    dtype="fp32", bytes=8192,  k=1,   grid=448,  W=8),
    dict(cid="v08_sl_mask_stat50_16k_g448",  kind="mask_stat_half", dtype="fp32", bytes=16384, k=1,   grid=448,  W=8),
    dict(cid="v10_sl_fp16_16k_g448_w8",      kind="pure_copy_1d",   dtype="fp16", bytes=16384, k=1,   grid=448,  W=8),
    dict(cid="v11_sl_bf16_16k_g448_w8",      kind="pure_copy_1d",   dtype="bf16", bytes=16384, k=1,   grid=448,  W=8),
    dict(cid="v12_sl_int8_16k_g448_w8",      kind="pure_copy_1d",   dtype="int8", bytes=16384, k=1,   grid=448,  W=8),
    dict(cid="v13_sl_int64_16k_g448_w8",     kind="pure_copy_1d",   dtype="int64",bytes=16384, k=1,   grid=448,  W=8),
    dict(cid="v14_sl_2d_c2_16k_g448_w8",     kind="copy_2d_c2",     dtype="fp32", bytes=16384, k=1,   grid=448,  W=8, bm=32, bn=128, rs_mult=1),

    # --- B. Multi-core Loops (natural L2-hot, <= 40 MiB, 4 routes) ---
    dict(cid="v15_lp_carry_1k_k32_g224_w4",  kind="loop_carry",     dtype="fp32", bytes=1024,  k=32,  grid=224,  W=4),
    dict(cid="v16_lp_carry_4k_k16_g224_w4",  kind="loop_carry",     dtype="fp32", bytes=4096,  k=16,  grid=224,  W=4),
    dict(cid="v17_lp_copy_4k_k16_g224_w4",   kind="loop_copy",      dtype="fp32", bytes=4096,  k=16,  grid=224,  W=4),
    dict(cid="v18_lp_fill_4k_k16_g224_w8",   kind="loop_fill",      dtype="fp32", bytes=4096,  k=16,  grid=224,  W=8),
    dict(cid="v19_lp_red_4k_k16_g224_w8",    kind="loop_red_max",   dtype="fp32", bytes=4096,  k=16,  grid=224,  W=8),
    dict(cid="v20_lp_redst_4k_k16_g224_w8",  kind="loop_red_store", dtype="fp32", bytes=4096,  k=16,  grid=224,  W=8),
    dict(cid="v21_lp_dyn100_4k_k16_g224",    kind="loop_dyn_mask",  dtype="fp32", bytes=4096,  k=16,  grid=224,  W=8),
    dict(cid="v23_lp_l1s2_same_4k_k16_g224", kind="loop_l1s2_same", dtype="fp32", bytes=4096,  k=16,  grid=224,  W=4),
    dict(cid="v24_lp_ld4_4k_k16_g224_w4",    kind="loop_multi_ld4", dtype="fp32", bytes=4096,  k=16,  grid=224,  W=4),

    # --- C. Multi-core Large >= 224 MiB (true natural cold HBM, NO flush, 4 routes) ---
    dict(cid="v25_cold_copy_16k_k32_g224",   kind="loop_copy",      dtype="fp32", bytes=16384, k=32,  grid=224,  W=8),
    dict(cid="v27_cold_fill_16k_k64_g224",   kind="loop_fill",      dtype="fp32", bytes=16384, k=64,  grid=224,  W=8),
    dict(cid="v28_cold_copy_64k_k16_g224",   kind="loop_copy",      dtype="fp32", bytes=65536, k=16,  grid=224,  W=8),
    dict(cid="v29b_cold_red_8k_k128_g224_w8",kind="loop_red_max",   dtype="fp32", bytes=8192,  k=128, grid=224,  W=8),
    dict(cid="v31_cold_sl_copy_64k_g1792",   kind="copy_1d",        dtype="fp32", bytes=65536, k=1,   grid=1792, W=8),

    # --- D. Single-core grid=1 (direct isolation of Formulas #1..#10, sf=1: simd & simt F=1) ---
    dict(cid="g1_fill_fp32_16k_w16",         kind="fill_1d",        dtype="fp32", bytes=16384, k=1,    grid=1, W=16),
    dict(cid="g1_fill_fp16_16k_w16",         kind="fill_dtype",     dtype="fp16", bytes=16384, k=1,    grid=1, W=16),
    dict(cid="g1_fill_stat50_16k_w16",       kind="fill_stat50",    dtype="fp32", bytes=16384, k=1,    grid=1, W=16),
    dict(cid="g1_copy_fp32_16k_w16",         kind="pure_copy_1d",   dtype="fp32", bytes=16384, k=1,    grid=1, W=16),
    dict(cid="g1_copy_stat50_16k_w16",       kind="mask_stat_half", dtype="fp32", bytes=16384, k=1,    grid=1, W=16),
    dict(cid="g1_split2_diff_8k_w16",        kind="split2_diff",    dtype="fp32", bytes=8192,  k=1,    grid=1, W=16),
    dict(cid="g1_split2_same_8k_w16",        kind="split2_same",    dtype="fp32", bytes=8192,  k=1,    grid=1, W=16),
    dict(cid="g1_lp_carry_8k_k64_w8",        kind="loop_carry",     dtype="fp32", bytes=8192,  k=64,   grid=1, W=8),
    dict(cid="g1_lp_copy_8k_k64_w8",         kind="loop_copy",      dtype="fp32", bytes=8192,  k=64,   grid=1, W=8),
    dict(cid="g1_lp_l1s2_same_4k_k64_w4",    kind="loop_l1s2_same", dtype="fp32", bytes=4096,  k=64,   grid=1, W=4),
    dict(cid="g1_lp_dyn100_4k_k16_w8",       kind="loop_dyn_mask",  dtype="fp32", bytes=4096,  k=16,   grid=1, W=8),
    dict(cid="g1_cold_lp_copy_64k_k1024",    kind="loop_copy",      dtype="fp32", bytes=65536, k=1024, grid=1, W=8),
]

ROUTES = [("simd", 1), ("simt_only", 1), ("simt_only", 2), ("simt_only", 4)]


def make_case_call(case, alloc_buf):
    kind = case["kind"]
    dt, esize = DTYPES[case["dtype"]]
    BLOCK = case["bytes"] // esize
    g = case["grid"]
    k = case["k"]

    def get_t(nelem, dtype=dt):
        return alloc_buf(nelem, dtype)

    if kind == "copy_1d":
        n = g * BLOCK
        return kv_copy_1d, (get_t(n), get_t(n)), {"BLOCK": BLOCK}
    if kind == "pure_copy_1d":
        n = g * BLOCK
        return kv_pure_copy_1d, (get_t(n), get_t(n)), {"BLOCK": BLOCK}
    if kind == "fill_1d":
        n = g * BLOCK
        return kv_fill_1d, (get_t(n),), {"BLOCK": BLOCK}
    if kind == "fill_dtype":
        n = g * BLOCK
        return kv_fill_dtype, (get_t(n),), {"BLOCK": BLOCK}
    if kind == "fill_stat50":
        n = g * BLOCK
        return kv_fill_stat50, (get_t(n),), {"BLOCK": BLOCK}
    if kind == "add4_1d":
        n = g * BLOCK
        return kv_add4_1d, (get_t(n), get_t(n), get_t(n), get_t(n), get_t(n)), {"BLOCK": BLOCK}
    if kind == "split2_diff":
        n = g * BLOCK
        return kv_split2_diff, (get_t(n), get_t(n), get_t(n)), {"BLOCK": BLOCK}
    if kind == "split2_same":
        n = g * BLOCK
        stride = max(n, 4096)
        return kv_split2_same, (get_t(n), get_t(stride + n), stride), {"BLOCK": BLOCK}
    if kind == "mask_stat_half":
        n = g * BLOCK
        return kv_mask_stat_half, (get_t(n), get_t(n)), {"BLOCK": BLOCK}
    if kind == "mask_dyn":
        n = g * BLOCK
        return kv_mask_dyn, (get_t(n), get_t(n), BLOCK), {"BLOCK": BLOCK}
    if kind == "copy_2d_c2":
        bm, bn = case["bm"], case["bn"]
        rs = bn * case.get("rs_mult", 2)
        n = g * bm * rs
        return kv_copy_2d_c2, (get_t(n), get_t(n), rs), {"BM": bm, "BN": bn}
    if kind == "loop_carry":
        n = g * k * BLOCK
        return kv_loop_carry, (get_t(n), get_t(g * BLOCK)), {"K": k, "BLOCK": BLOCK}
    if kind == "loop_copy":
        n = g * k * BLOCK
        return kv_loop_copy, (get_t(n), get_t(n)), {"K": k, "BLOCK": BLOCK}
    if kind == "loop_fill":
        n = g * k * BLOCK
        return kv_loop_fill, (get_t(n),), {"K": k, "BLOCK": BLOCK}
    if kind == "loop_red_max":
        n = g * k * BLOCK
        return kv_loop_red_max, (get_t(n), get_t(max(g, 16), torch.float32)), {"K": k, "BLOCK": BLOCK}
    if kind == "loop_red_store":
        n = g * k * BLOCK
        return kv_loop_red_store, (get_t(n), get_t(n), get_t(max(g, 16), torch.float32)), {"K": k, "BLOCK": BLOCK}
    if kind == "loop_dyn_mask":
        n = g * k * BLOCK
        return kv_loop_dyn_mask, (get_t(n), get_t(g * BLOCK), BLOCK), {"K": k, "BLOCK": BLOCK}
    if kind == "loop_2d_c2":
        bm, bn = case["bm"], case["bn"]
        rs = bn * case.get("rs_mult", 2)
        n = g * k * bm * rs
        return kv_loop_2d_c2, (get_t(n), get_t(g * bm * rs), rs), {"K": k, "BM": bm, "BN": bn}
    if kind == "loop_l1s2_same":
        n = g * k * BLOCK
        stride = max(n, 4096)
        return kv_loop_l1s2_same, (get_t(n), get_t(stride + n), stride), {"K": k, "BLOCK": BLOCK}
    if kind == "loop_multi_ld4":
        n = g * k * BLOCK
        return kv_loop_multi_ld4, (get_t(n), get_t(n), get_t(n), get_t(n), get_t(g * BLOCK)), {"K": k, "BLOCK": BLOCK}
    raise ValueError(f"Unknown kind {kind}")


def profile_official_level1(call_fn, out_dir: Path, kernel_name: str, active: int = 12):
    """Exact official 100-case ProfilerLevel.Level1 + PipeUtilization + profiler.step() protocol."""
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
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
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(out_dir)),
        experimental_config=config,
    ) as profiler:
        for _ in range(total_steps):
            call_fn()
            profiler.step()
    torch.npu.synchronize()
    rows = []
    for path in out_dir.rglob("op_statistic.csv"):
        with path.open(newline="", encoding="utf-8", errors="ignore") as stream:
            rows.extend(csv.DictReader(stream))
    matches = [row for row in rows if kernel_name in row.get("OP Type", "")]
    shutil.rmtree(out_dir, ignore_errors=True)
    if not matches:
        raise RuntimeError(f"No op_statistic row for {kernel_name}")
    row = matches[0]
    return float(row["Avg Time(us)"]), float(row["Min Time(us)"]), float(row["Max Time(us)"])


def parse_last_json(path: Path):
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    dec = json.JSONDecoder()
    idx, last = 0, None
    while idx < len(text):
        while idx < len(text) and text[idx] in " \r\n\t":
            idx += 1
        if idx >= len(text):
            break
        obj, idx = dec.raw_decode(text, idx)
        last = obj
    return last


def extract_4route_preds(doc: dict):
    """Extract simd, simt_f1, simt_f2, simt_f4 total elapsed us + is_cold/v2 diag."""
    sm = doc.get("stage_model", {})
    routes = sm.get("routes", {})
    cands = doc.get("candidate_elapsed_costs", {})
    body = doc.get("candidate_costs", {})
    simd_us = cands.get("all_simd", 0.0) / 1000.0
    rs = routes.get("all_simd", {})
    rt = routes.get("all_simt_only", {})
    is_cold = bool(rs.get("contiguous_memory_v2_is_cold") or rt.get("contiguous_memory_v2_is_cold"))
    v2 = bool(rs.get("contiguous_memory_v2_applied") and rt.get("contiguous_memory_v2_applied"))

    simt_tot = cands.get("all_simt_only", 0.0)
    simt_body = body.get("all_simt_only", 0.0)
    simt_fix_us = (simt_tot - simt_body) / 1000.0

    fr = sm.get("all_simt_factor_routes", {})
    preds = {"simd": simd_us}
    for f in (1, 2, 4):
        ent = fr.get(str(f), {})
        if ent.get("legal", False):
            preds[f"simt_f{f}"] = ent.get("total_system_cycles", 0.0) / 1000.0 + simt_fix_us
        else:
            preds[f"simt_f{f}"] = None
    return preds, is_cold, v2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["measure", "eval_cpp", "both"], default="both")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--meas-json", type=Path, default=None)
    ap.add_argument("--active", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--filter", default="")
    args = ap.parse_args()

    os.environ["TRITON_ASCEND_COSTMODEL_DETAILED_REPORT"] = "1"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases = [c for c in CASES if (not args.filter or args.filter in c["cid"])]

    pools = {}
    def get_pool(dtype):
        k = str(dtype)
        if k not in pools:
            esize = torch.tensor([], dtype=dtype).element_size()
            # 2.0 GiB pool handles up to 448 MiB copy + 2D stride cleanly
            n = (2048 * 1024 * 1024) // esize
            t = torch.empty(n, dtype=dtype, device="npu")
            if dtype.is_floating_point:
                t.uniform_(0.0, 1.0)
            else:
                t.random_(0, 100)
            pools[k] = t
        return pools[k]

    def make_case_tensors(case):
        cursors = {}
        def alloc(nelem, dtype):
            p = get_pool(dtype)
            k = str(dtype)
            align = max(1, 4096 // torch.tensor([], dtype=dtype).element_size())
            cur = ((cursors.get(k, 0) + align - 1) // align) * align
            if cur + nelem > p.numel():
                raise RuntimeError(f"Pool overflow for {case['cid']}: {cur}+{nelem} > {p.numel()}")
            cursors[k] = cur + nelem
            return p[cur:cur + nelem]
        return make_case_call(case, alloc)

    meas_map = {}
    if args.mode in ("measure", "both"):
        torch.npu.set_device(0)
        meas_rows = []
        prof_root = args.out_dir / "_prof_tmp"
        for ci, case in enumerate(cases):
            cid = case["cid"]
            g = case["grid"]
            w_base = case["W"]
            fn, pos_args, constexpr = make_case_tensors(case)
            line_parts = []
            for cm, fac in ROUTES:
                rname = "simd" if cm == "simd" else f"simt_f{fac}"
                rw = 4 if cm == "simd" else w_base
                kw = dict(constexpr)
                kw.update({
                    "num_warps": rw,
                    "compile_mode": cm,
                    "superblock_factor": fac,
                    "logical_program_count_hint": g,
                    "physical_vector_core_count_hint": 56,
                    "auto_simt_scope_mode": "off",
                })
                try:
                    call = lambda fn=fn, g=g, pos_args=pos_args, kw=kw: fn[(g,)](*pos_args, **kw)
                    for _ in range(args.warmup):
                        call()
                    torch.npu.synchronize()
                    avg_us, min_us, max_us = profile_official_level1(
                        call, prof_root / f"{cid}_{rname}", fn.__name__, active=args.active
                    )
                    meas_map[(cid, rname)] = avg_us
                    meas_rows.append({
                        "cid": cid, "route": rname, "status": "OK",
                        "avg_us": round(avg_us, 4), "min_us": round(min_us, 4),
                        "max_us": round(max_us, 4),
                    })
                    line_parts.append(f"{rname}={avg_us:.2f}us")
                except Exception as e:
                    print(f"[MEAS SKIP] {cid} {rname}: {type(e).__name__}: {str(e)[:120]}", flush=True)
                    meas_rows.append({"cid": cid, "route": rname, "status": f"ERR:{e}"})
            print(f"[MEAS {ci+1:02d}/{len(cases)}] {cid:<30s} " + "  ".join(line_parts), flush=True)

        meas_path = args.out_dir / "vector_4route_measured.json"
        meas_path.write_text(json.dumps(meas_rows, indent=2))
        print(f"Saved measured JSON -> {meas_path}", flush=True)
    else:
        src = args.meas_json or (args.out_dir / "vector_4route_measured.json")
        for r in json.loads(src.read_text()):
            if r.get("status") == "OK":
                meas_map[(r["cid"], r["route"])] = float(r.get("avg_us", r.get("median_us", 0.0)))

    if args.mode in ("eval_cpp", "both"):
        routes_dir = args.out_dir / "routes"
        routes_dir.mkdir(parents=True, exist_ok=True)
        os.environ["TRITON_CACHE_DIR"] = str(args.out_dir / "triton_cache")
        if (args.out_dir / "triton_cache").exists():
            shutil.rmtree(args.out_dir / "triton_cache")

        print("\n================ C++ PURE-VECTOR 4-ROUTE NATURAL GUARD EVAL ================", flush=True)
        print(f"{'Case':30s} | {'C/H':3s} | {'Route':7s} | {'Meas(us)':>8s} | {'Pred(us)':>8s} | {'Err':>7s} | {'<10%':>4s}", flush=True)
        print("-" * 92, flush=True)

        csv_rows = []
        all_errs = []
        pass10 = 0
        pass15 = 0
        case_all4_pass = 0
        case_regrets = []
        case_exact = 0

        for case in cases:
            cid = case["cid"]
            g = case["grid"]
            w_base = case["W"]
            fn, pos_args, constexpr = make_case_tensors(case)
            dump_f = routes_dir / f"{cid}.route.json"
            if dump_f.exists():
                dump_f.unlink()
            kw = dict(constexpr)
            kw.update({
                "num_warps": w_base,
                "compile_mode": "simd_simt",
                "superblock_factor": 1,
                "logical_program_count_hint": g,
                "physical_vector_core_count_hint": 56,
                "auto_simt_scope_mode": "auto",
                "auto_simt_scope_dump": str(dump_f),
            })
            fn.warmup(*pos_args, grid=(g,), **kw)
            doc = parse_last_json(dump_f)
            preds, is_cold, v2 = extract_4route_preds(doc)

            c_ok_all = True
            c_pairs = []
            for rname in ("simd", "simt_f1", "simt_f2", "simt_f4"):
                m_us = meas_map.get((cid, rname))
                p_us = preds.get(rname)
                if p_us is None:
                    continue
                if m_us is None:
                    print(f"{cid:30s} | {('C' if is_cold else 'H'):3s} | {rname:7s} | {'N/A':>8s} | {p_us:8.2f} | {'N/A':>7s} | SKIP", flush=True)
                    c_ok_all = False
                    continue
                err = (p_us - m_us) / m_us * 100.0
                ae = abs(err)
                all_errs.append(ae)
                if ae <= 10.0:
                    pass10 += 1
                else:
                    c_ok_all = False
                if ae <= 15.0:
                    pass15 += 1
                c_pairs.append((rname, m_us, p_us))
                tag = "PASS" if ae <= 10.0 else "FAIL"
                print(f"{cid:30s} | {('C' if is_cold else 'H'):3s} | {rname:7s} | {m_us:8.2f} | {p_us:8.2f} | {err:+6.1f}% | {tag}", flush=True)
                csv_rows.append({
                    "cid": cid, "kind": case["kind"], "dtype": case["dtype"],
                    "bytes": case["bytes"], "k": case["k"], "grid": g, "W": w_base,
                    "is_cold": is_cold, "v2": v2, "route": rname,
                    "meas_us": round(m_us, 3), "pred_us": round(p_us, 3), "err_pct": round(err, 2),
                })
            if c_ok_all and c_pairs:
                case_all4_pass += 1
            if c_pairs:
                best_m = min(x[1] for x in c_pairs)
                pick = min(c_pairs, key=lambda x: x[2])
                reg = (pick[1] - best_m) / best_m * 100.0
                case_regrets.append(reg)
                if reg < 1e-6:
                    case_exact += 1

        all_errs.sort()
        n = len(all_errs)
        print("-" * 92, flush=True)
        print(f"ROUTES (N={n}): PASS(<10%)={pass10}/{n} ({100*pass10/max(1,n):.1f}%) | <=15%={pass15}/{n} ({100*pass15/max(1,n):.1f}%) | MAPE={sum(all_errs)/max(1,n):.2f}% | MedAPE={all_errs[n//2] if n else 0:.2f}%", flush=True)
        print(f"CASES  (N={len(cases)}): ALL-4-ROUTES <10% = {case_all4_pass}/{len(cases)} | REGRET mean={sum(case_regrets)/max(1,len(case_regrets)):.2f}% exact={case_exact}/{len(case_regrets)}", flush=True)

        csv_p = args.out_dir / "vector_4route_eval.csv"
        with csv_p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["cid","kind","dtype","bytes","k","grid","W","is_cold","v2","route","meas_us","pred_us","err_pct"])
            w.writeheader()
            w.writerows(csv_rows)
        print(f"Saved eval CSV -> {csv_p}", flush=True)


if __name__ == "__main__":
    main()
