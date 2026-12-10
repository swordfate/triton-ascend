#!/usr/bin/env python3
"""
Fast Batched-Level1 NPU-2 Hardware Alignment Experiment Matrix (Ascend 950PR, 1650 MHz).

Uses exact official ProfilerLevel.Level1 + AiCMetrics.PipeUtilization, batching
~25 (case, route) executions per profiler session and verifying 1-to-1 chronological
correspondence in kernel_details.csv (Duration(us)). ~10x faster with identical
hardware timing precision.
"""
import csv
import json
import os
import shutil
import statistics
import time
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl

OUT_DIR = Path("/home/c00946898/cal_align_probe/exp_run2")
CACHE_DIR = Path("/home/c00946898/cal_align_probe/exp_run1/triton_cache")
PROF_ROOT = OUT_DIR / "_prof_tmp"

DTYPE_MAP = {"int8": torch.int8, "fp16": torch.float16, "fp32": torch.float32}
ELEM_BYTES = {"int8": 1, "fp16": 2, "fp32": 4}
KERNEL_PREFIXES = ("k_sanity", "k1d_", "k2d_")


# ===========================================================================
# Kernels
# ===========================================================================

@triton.jit
def k_sanity_copy(X, Y, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + offs, tl.load(X + offs) + 1.0)


@triton.jit
def k1d_off_copy(X, Y, OFF, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    base = pid * (K * BLOCK) + OFF
    for k in range(K):
        offs = base + k * BLOCK + lane
        tl.store(Y + offs, tl.load(X + offs))


@triton.jit
def k1d_off_copy_c(X, Y, OFF: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    base = pid * (K * BLOCK) + OFF
    for k in range(K):
        offs = base + k * BLOCK + lane
        tl.store(Y + offs, tl.load(X + offs))


@triton.jit
def k1d_off_load(X, OUT, OFF, K: tl.constexpr, BLOCK: tl.constexpr, IS_INT: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    base = pid * (K * BLOCK) + OFF
    acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for k in range(K):
        offs = base + k * BLOCK + lane
        acc = acc + tl.load(X + offs)
    if IS_INT:
        tl.store(OUT + pid, tl.sum(acc.to(tl.int32)).to(tl.float32))
    else:
        tl.store(OUT + pid, tl.sum(acc.to(tl.float32)))


@triton.jit
def k1d_off_store(Y, OFF, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    base = pid * (K * BLOCK) + OFF
    v = tl.full((BLOCK,), 1, dtype=Y.dtype.element_ty)
    for k in range(K):
        offs = base + k * BLOCK + lane
        tl.store(Y + offs, v)


@triton.jit
def k1d_tail_copy_stat(X, Y, N: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr, USE_OTHER: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    m = lane < N
    base = pid * (K * BLOCK)
    for k in range(K):
        offs = base + k * BLOCK + lane
        if USE_OTHER:
            x = tl.load(X + offs, mask=m, other=0)
        else:
            x = tl.load(X + offs, mask=m)
        tl.store(Y + offs, x, mask=m)


@triton.jit
def k1d_tail_copy_dyn(X, Y, N, K: tl.constexpr, BLOCK: tl.constexpr, USE_OTHER: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    m = lane < N
    base = pid * (K * BLOCK)
    for k in range(K):
        offs = base + k * BLOCK + lane
        if USE_OTHER:
            x = tl.load(X + offs, mask=m, other=0)
        else:
            x = tl.load(X + offs, mask=m)
        tl.store(Y + offs, x, mask=m)


@triton.jit
def k1d_tail_load_stat(X, OUT, N: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr,
                       USE_OTHER: tl.constexpr, IS_INT: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    m = lane < N
    base = pid * (K * BLOCK)
    acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for k in range(K):
        offs = base + k * BLOCK + lane
        if USE_OTHER:
            x = tl.load(X + offs, mask=m, other=0)
        else:
            x = tl.load(X + offs, mask=m)
        acc = acc + x
    if IS_INT:
        tl.store(OUT + pid, tl.sum(acc.to(tl.int32)).to(tl.float32))
    else:
        tl.store(OUT + pid, tl.sum(acc.to(tl.float32)))


@triton.jit
def k1d_tail_load_dyn(X, OUT, N, K: tl.constexpr, BLOCK: tl.constexpr,
                      USE_OTHER: tl.constexpr, IS_INT: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    m = lane < N
    base = pid * (K * BLOCK)
    acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for k in range(K):
        offs = base + k * BLOCK + lane
        if USE_OTHER:
            x = tl.load(X + offs, mask=m, other=0)
        else:
            x = tl.load(X + offs, mask=m)
        acc = acc + x
    if IS_INT:
        tl.store(OUT + pid, tl.sum(acc.to(tl.int32)).to(tl.float32))
    else:
        tl.store(OUT + pid, tl.sum(acc.to(tl.float32)))


@triton.jit
def k1d_tail_store_stat(Y, N: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    m = lane < N
    base = pid * (K * BLOCK)
    v = tl.full((BLOCK,), 1, dtype=Y.dtype.element_ty)
    for k in range(K):
        offs = base + k * BLOCK + lane
        tl.store(Y + offs, v, mask=m)


@triton.jit
def k1d_tail_store_dyn(Y, N, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    m = lane < N
    base = pid * (K * BLOCK)
    v = tl.full((BLOCK,), 1, dtype=Y.dtype.element_ty)
    for k in range(K):
        offs = base + k * BLOCK + lane
        tl.store(Y + offs, v, mask=m)


@triton.jit
def k2d_copy_stat(X, Y, M: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr,
                  K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, USE_OTHER: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)[:, None]
    rn = tl.arange(0, BN)[None, :]
    m = (rm < M) & (rn < N)
    tile_span = M * STRIDE
    base = pid * (K * tile_span)
    for k in range(K):
        offs = base + k * tile_span + rm * STRIDE + rn
        if USE_OTHER:
            x = tl.load(X + offs, mask=m, other=0)
        else:
            x = tl.load(X + offs, mask=m)
        tl.store(Y + offs, x, mask=m)


@triton.jit
def k2d_copy_dyn(X, Y, M, N, STRIDE, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, USE_OTHER: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)[:, None]
    rn = tl.arange(0, BN)[None, :]
    m = (rm < M) & (rn < N)
    tile_span = M * STRIDE
    base = pid * (K * tile_span)
    for k in range(K):
        offs = base + k * tile_span + rm * STRIDE + rn
        if USE_OTHER:
            x = tl.load(X + offs, mask=m, other=0)
        else:
            x = tl.load(X + offs, mask=m)
        tl.store(Y + offs, x, mask=m)


@triton.jit
def k2d_load_stat(X, OUT, M: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr,
                  K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                  USE_OTHER: tl.constexpr, IS_INT: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)[:, None]
    rn = tl.arange(0, BN)[None, :]
    m = (rm < M) & (rn < N)
    tile_span = M * STRIDE
    base = pid * (K * tile_span)
    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k in range(K):
        offs = base + k * tile_span + rm * STRIDE + rn
        if USE_OTHER:
            x = tl.load(X + offs, mask=m, other=0)
        else:
            x = tl.load(X + offs, mask=m)
        acc = acc + x
    if IS_INT:
        tl.store(OUT + pid, tl.sum(acc.to(tl.int32)).to(tl.float32))
    else:
        tl.store(OUT + pid, tl.sum(acc.to(tl.float32)))


@triton.jit
def k2d_store_stat(Y, M: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr,
                   K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)[:, None]
    rn = tl.arange(0, BN)[None, :]
    m = (rm < M) & (rn < N)
    tile_span = M * STRIDE
    base = pid * (K * tile_span)
    v = tl.full((BM, BN), 1, dtype=Y.dtype.element_ty)
    for k in range(K):
        offs = base + k * tile_span + rm * STRIDE + rn
        tl.store(Y + offs, v, mask=m)


@triton.jit
def k2d_blkptr_copy_stat(X, Y, M: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr,
                         K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    tile_span = M * STRIDE
    base = pid * (K * tile_span)
    for k in range(K):
        off = base + k * tile_span
        xp = tl.make_block_ptr(base=X + off, shape=(M, N), strides=(STRIDE, 1),
                               offsets=(0, 0), block_shape=(BM, BN), order=(1, 0))
        yp = tl.make_block_ptr(base=Y + off, shape=(M, N), strides=(STRIDE, 1),
                               offsets=(0, 0), block_shape=(BM, BN), order=(1, 0))
        x = tl.load(xp, boundary_check=(0, 1), padding_option="zero")
        tl.store(yp, x, boundary_check=(0, 1))


@triton.jit
def k2d_sl_copy_stat(X, Y, M: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, USE_OTHER: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)[:, None]
    rn = tl.arange(0, BN)[None, :]
    m = (rm < M) & (rn < N)
    offs = pid * (M * STRIDE) + rm * STRIDE + rn
    if USE_OTHER:
        x = tl.load(X + offs, mask=m, other=0)
    else:
        x = tl.load(X + offs, mask=m)
    tl.store(Y + offs, x, mask=m)


# ===========================================================================
# Batched Level1 Profiler
# ===========================================================================

def profile_batch(batch_items, prof_dir: Path, reps: int = 8, drop: int = 2):
    """Profile a list of (rec, call_fn, kernel_name) inside ONE Level1 session.
    Warms up all items first (handling compile/run errors cleanly), then profiles
    all valid items in exact sequence and parses kernel_details.csv."""
    valid = []
    out_recs = []
    for rec, call_fn, kname in batch_items:
        try:
            for _ in range(3):
                call_fn()
            torch.npu.synchronize()
            valid.append((rec, call_fn, kname))
        except Exception as e:
            rec = dict(rec)
            rec["status"] = f"ERR:{str(e)[:120]}"
            out_recs.append(rec)

    if not valid:
        return out_recs

    shutil.rmtree(prof_dir, ignore_errors=True)
    prof_dir.mkdir(parents=True, exist_ok=True)
    config = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
    )
    torch.npu.synchronize()
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(prof_dir)),
        experimental_config=config,
    ):
        for _, call_fn, _ in valid:
            for _ in range(reps):
                call_fn()
        torch.npu.synchronize()

    # Parse kernel_details.csv
    krows = []
    for p in sorted(prof_dir.rglob("kernel_details.csv")):
        with p.open(newline="", encoding="utf-8", errors="ignore") as fh:
            for row in csv.DictReader(fh):
                nm = row.get("Name", "") or row.get("Type", "")
                if any(pref in nm for pref in KERNEL_PREFIXES):
                    krows.append((nm, float(row["Duration(us)"])))
    shutil.rmtree(prof_dir, ignore_errors=True)

    expected = len(valid) * reps
    if len(krows) != expected:
        raise RuntimeError(f"Batch row mismatch: got {len(krows)} != expected {expected} (sample={[x[0] for x in krows[:5]]})")

    for i, (rec, _, kname) in enumerate(valid):
        sl = krows[i * reps:(i + 1) * reps]
        # Verify kernel name match
        if not all(kname in nm for nm, _ in sl):
            raise RuntimeError(f"Name mismatch at idx {i}: expected {kname}, got {[nm for nm, _ in sl]}")
        durs = [d for _, d in sl[drop:]]
        rec = dict(rec)
        rec["status"] = "OK"
        rec["avg_us"] = round(sum(durs) / len(durs), 3)
        rec["med_us"] = round(statistics.median(durs), 3)
        rec["min_us"] = round(min(durs), 3)
        rec["max_us"] = round(max(durs), 3)
        out_recs.append(rec)
    return out_recs


def main():
    t0 = time.time()
    torch.npu.set_device(0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = str(CACHE_DIR)

    pools = {}
    for dt_name, dt in DTYPE_MAP.items():
        eb = ELEM_BYTES[dt_name]
        n_each = (320 * 1024 * 1024) // eb
        x = torch.empty(n_each, dtype=dt, device="npu")
        y = torch.empty(n_each, dtype=dt, device="npu")
        x.fill_(1.0 if dt.is_floating_point else 1)
        y.zero_()
        pools[dt_name] = (x, y)
    out_buf = torch.zeros(1024, dtype=torch.float32, device="npu")

    R_ALL = [("simd", 1, 4), ("simt_only", 1, 16), ("simt_only", 2, 16), ("simt_only", 4, 16)]
    R_3 = [("simd", 1, 4), ("simt_only", 1, 16), ("simt_only", 4, 16)]
    R_2 = [("simd", 1, 4), ("simt_only", 1, 16)]

    # Build item list grouped cleanly
    items = []

    def add_case(group, cid, fn, pos_args, constexpr, g, routes, meta):
        for cm, fac, rw in routes:
            rname = "simd" if cm == "simd" else f"simt_f{fac}"
            kw = dict(constexpr)
            kw.update({
                "num_warps": rw,
                "compile_mode": cm,
                "superblock_factor": fac,
                "logical_program_count_hint": g,
                "physical_vector_core_count_hint": 56,
                "auto_simt_scope_mode": "off",
            })
            rec = {"group": group, "cid": cid, "route": rname, **meta}
            call = lambda fn=fn, g=g, pos_args=pos_args, kw=kw: fn[(g,)](*pos_args, **kw)
            items.append((rec, call, fn.__name__))

    xf32, yf32 = pools["fp32"]
    xi8, yi8 = pools["int8"]

    # G0: Clock sanity
    add_case("G0_sanity", "sanity_copy_fp32_16k_g224",
             k_sanity_copy, (xf32, yf32), {"BLOCK": 4096}, 224, [("simd", 1, 4)],
             {"dtype": "fp32", "op": "copy", "bytes": 16384})

    # G1A: int8 16KB full base-pointer offset sweep (0,1,2,4,8,16,31) x copy/load/store
    for op_name in ("copy", "load", "store"):
        for off_b in (0, 1, 2, 4, 8, 16, 31):
            rts = R_ALL if off_b in (0, 1, 16) else R_2
            cid = f"a1_int8_16k_{op_name}_off{off_b}"
            meta = {"dtype": "int8", "op": op_name, "bytes": 16384, "off_b": off_b, "regime": "hot"}
            if op_name == "copy":
                add_case("G1_baseoff", cid, k1d_off_copy, (xi8, yi8, off_b), {"K": 8, "BLOCK": 16384}, 224, rts, meta)
            elif op_name == "load":
                add_case("G1_baseoff", cid, k1d_off_load, (xi8, out_buf, off_b), {"K": 8, "BLOCK": 16384, "IS_INT": True}, 224, rts, meta)
            else:
                add_case("G1_baseoff", cid, k1d_off_store, (yi8, off_b), {"K": 8, "BLOCK": 16384}, 224, rts, meta)

    add_case("G1_baseoff", "a1_int8_16k_copy_off1_constexpr",
             k1d_off_copy_c, (xi8, yi8), {"OFF": 1, "K": 8, "BLOCK": 16384}, 224, R_2,
             {"dtype": "int8", "op": "copy", "bytes": 16384, "off_b": 1, "regime": "hot", "static_off": True})

    # G1B: fp16 & fp32 base-pointer offset at 16KB hot
    for dt_name, offs_list in [("fp16", [0, 2, 4, 8, 16, 30]), ("fp32", [0, 4, 8, 16, 28])]:
        eb = ELEM_BYTES[dt_name]
        blk = 16384 // eb
        xt, yt = pools[dt_name]
        for op_name in ("copy", "load", "store"):
            for off_b in offs_list:
                rts = R_3 if off_b in (0, eb, 16) else R_2
                off_e = off_b // eb
                cid = f"a1_{dt_name}_16k_{op_name}_off{off_b}"
                meta = {"dtype": dt_name, "op": op_name, "bytes": 16384, "off_b": off_b, "regime": "hot"}
                if op_name == "copy":
                    add_case("G1_baseoff", cid, k1d_off_copy, (xt, yt, off_e), {"K": 8, "BLOCK": blk}, 224, rts, meta)
                elif op_name == "load":
                    add_case("G1_baseoff", cid, k1d_off_load, (xt, out_buf, off_e), {"K": 8, "BLOCK": blk, "IS_INT": False}, 224, rts, meta)
                else:
                    add_case("G1_baseoff", cid, k1d_off_store, (yt, off_e), {"K": 8, "BLOCK": blk}, 224, rts, meta)

    # G1C: Size & Hot/Cold base-pointer offset (int8: 1KB, 4KB, 64KB hot, 64KB cold)
    for label, blk_b, k_iter, g_val, reg, rts in [
        ("1k_hot",    1024, 32, 224, "hot",  R_3),
        ("4k_hot",    4096, 16, 224, "hot",  R_3),
        ("64k_hot",  65536,  2, 224, "hot",  R_2),
        ("64k_cold", 65536, 16, 224, "cold", R_2),
    ]:
        for op_name in ("copy", "load", "store"):
            for off_b in (0, 1, 16):
                cid = f"a1_int8_{label}_{op_name}_off{off_b}"
                meta = {"dtype": "int8", "op": op_name, "bytes": blk_b, "off_b": off_b, "regime": reg}
                if op_name == "copy":
                    add_case("G1_baseoff_sz", cid, k1d_off_copy, (xi8, yi8, off_b), {"K": k_iter, "BLOCK": blk_b}, g_val, rts, meta)
                elif op_name == "load":
                    add_case("G1_baseoff_sz", cid, k1d_off_load, (xi8, out_buf, off_b), {"K": k_iter, "BLOCK": blk_b, "IS_INT": True}, g_val, rts, meta)
                else:
                    add_case("G1_baseoff_sz", cid, k1d_off_store, (yi8, off_b), {"K": k_iter, "BLOCK": blk_b}, g_val, rts, meta)

    # G2A: 1D Tail Length Misalignment x Mask Modes x Severity (int8 4KB hot)
    for op_name in ("copy", "load", "store"):
        cid = f"a2_int8_4k_{op_name}_nomask_4096"
        meta = {"dtype": "int8", "op": op_name, "blk_b": 4096, "n_b": 4096, "mask": "nomask", "regime": "hot"}
        if op_name == "copy":
            add_case("G2_1dtail", cid, k1d_off_copy, (xi8, yi8, 0), {"K": 16, "BLOCK": 4096}, 224, R_ALL, meta)
        elif op_name == "load":
            add_case("G2_1dtail", cid, k1d_off_load, (xi8, out_buf, 0), {"K": 16, "BLOCK": 4096, "IS_INT": True}, 224, R_ALL, meta)
        else:
            add_case("G2_1dtail", cid, k1d_off_store, (yi8, 0), {"K": 16, "BLOCK": 4096}, 224, R_ALL, meta)

        tail_lens = [4096, 4064, 4095, 4092, 4080, 4065, 3937, 2048, 2047] if op_name == "copy" else [4096, 4064, 4095, 3937]
        for n_b in tail_lens:
            if op_name == "store":
                modes = [("stat", False), ("dyn", False)]
            elif n_b in (4064, 4095, 3937):
                modes = [("stat", True), ("stat", False), ("dyn", True), ("dyn", False)]
            elif n_b == 4096:
                modes = [("dyn", True), ("dyn", False)]
            else:
                modes = [("stat", True), ("dyn", True)]
            rts = R_ALL if (op_name == "copy" and n_b in (4064, 4095, 3937)) else (R_3 if n_b in (4064, 4095, 3937) else R_2)
            for mk, use_other in modes:
                if mk == "stat" and n_b == 4096:
                    continue
                tag = f"{mk}_o{1 if use_other else 0}" if op_name != "store" else mk
                cid = f"a2_int8_4k_{op_name}_{tag}_n{n_b}"
                meta = {"dtype": "int8", "op": op_name, "blk_b": 4096, "n_b": n_b, "mask": tag, "regime": "hot"}
                if op_name == "copy":
                    if mk == "stat":
                        add_case("G2_1dtail", cid, k1d_tail_copy_stat, (xi8, yi8), {"N": n_b, "K": 16, "BLOCK": 4096, "USE_OTHER": use_other}, 224, rts, meta)
                    else:
                        add_case("G2_1dtail", cid, k1d_tail_copy_dyn, (xi8, yi8, n_b), {"K": 16, "BLOCK": 4096, "USE_OTHER": use_other}, 224, rts, meta)
                elif op_name == "load":
                    if mk == "stat":
                        add_case("G2_1dtail", cid, k1d_tail_load_stat, (xi8, out_buf), {"N": n_b, "K": 16, "BLOCK": 4096, "USE_OTHER": use_other, "IS_INT": True}, 224, rts, meta)
                    else:
                        add_case("G2_1dtail", cid, k1d_tail_load_dyn, (xi8, out_buf, n_b), {"K": 16, "BLOCK": 4096, "USE_OTHER": use_other, "IS_INT": True}, 224, rts, meta)
                else:
                    if mk == "stat":
                        add_case("G2_1dtail", cid, k1d_tail_store_stat, (yi8,), {"N": n_b, "K": 16, "BLOCK": 4096}, 224, rts, meta)
                    else:
                        add_case("G2_1dtail", cid, k1d_tail_store_dyn, (yi8, n_b), {"K": 16, "BLOCK": 4096}, 224, rts, meta)

    # G2B: Dtype x Size sweep for 1D tail
    for dt_name in ("int8", "fp16", "fp32"):
        eb = ELEM_BYTES[dt_name]
        xt, yt = pools[dt_name]
        for slabel, blk_b, k_iter, g_val, reg, rts in [
            ("1k_hot",    1024, 32, 224, "hot",  R_2),
            ("16k_hot",  16384,  8, 224, "hot",  R_3),
            ("64k_hot",  65536,  2, 224, "hot",  R_2),
            ("64k_cold", 65536, 16, 224, "cold", R_2),
        ]:
            if dt_name != "int8" and slabel in ("1k_hot", "64k_hot"):
                continue
            blk_e = blk_b // eb
            for tag, n_e, mk in [
                ("nomask",    blk_e,              "nomask"),
                ("stat_m32B", blk_e - (32 // eb), "stat"),
                ("stat_m1e",  blk_e - 1,          "stat"),
                ("dyn_m32B",  blk_e - (32 // eb), "dyn"),
                ("dyn_m1e",   blk_e - 1,          "dyn"),
            ]:
                cid = f"a2_{dt_name}_{slabel}_copy_{tag}"
                meta = {"dtype": dt_name, "op": "copy", "blk_b": blk_b, "n_b": n_e * eb, "mask": tag, "regime": reg}
                if mk == "nomask":
                    add_case("G2_1dtail_sz", cid, k1d_off_copy, (xt, yt, 0), {"K": k_iter, "BLOCK": blk_e}, g_val, rts, meta)
                elif mk == "stat":
                    add_case("G2_1dtail_sz", cid, k1d_tail_copy_stat, (xt, yt), {"N": n_e, "K": k_iter, "BLOCK": blk_e, "USE_OTHER": True}, g_val, rts, meta)
                else:
                    add_case("G2_1dtail_sz", cid, k1d_tail_copy_dyn, (xt, yt, n_e), {"K": k_iter, "BLOCK": blk_e, "USE_OTHER": True}, g_val, rts, meta)

    # G3A: Colleague's exact 2D int8 shapes (BM=32, BN=128)
    shapes_i8 = [
        ("32x128_s128", 32, 128, 128),
        ("32x127_s127", 32, 127, 127),
        ("32x127_s128", 32, 127, 128),
        ("31x127_s127", 31, 127, 127),
        ("31x127_s128", 31, 127, 128),
        ("31x128_s128", 31, 128, 128),
        ("32x96_s96",   32,  96,  96),
        ("32x96_s128",  32,  96, 128),
        ("32x112_s112", 32, 112, 112),
    ]
    for sname, M, N, S in shapes_i8:
        rts = R_ALL if sname in ("32x128_s128", "32x127_s127", "31x127_s127", "31x128_s128", "32x96_s96") else R_2
        mb = {"dtype": "int8", "shape": sname, "M": M, "N": N, "stride": S, "bytes": M * N, "regime": "hot"}
        add_case("G3_2d_i8", f"a3_i8_copy_stat1_{sname}",
                 k2d_copy_stat, (xi8, yi8), {"M": M, "N": N, "STRIDE": S, "K": 16, "BM": 32, "BN": 128, "USE_OTHER": True},
                 224, rts, {**mb, "op": "copy", "mask": "stat_o1"})
        add_case("G3_2d_i8", f"a3_i8_load_stat1_{sname}",
                 k2d_load_stat, (xi8, out_buf), {"M": M, "N": N, "STRIDE": S, "K": 16, "BM": 32, "BN": 128, "USE_OTHER": True, "IS_INT": True},
                 224, rts, {**mb, "op": "load", "mask": "stat_o1"})
        add_case("G3_2d_i8", f"a3_i8_store_stat_{sname}",
                 k2d_store_stat, (yi8,), {"M": M, "N": N, "STRIDE": S, "K": 16, "BM": 32, "BN": 128},
                 224, rts, {**mb, "op": "store", "mask": "stat"})
        if sname in ("32x128_s128", "32x127_s127", "31x127_s127", "31x128_s128", "32x96_s96"):
            add_case("G3_2d_i8", f"a3_i8_copy_stat0_{sname}",
                     k2d_copy_stat, (xi8, yi8), {"M": M, "N": N, "STRIDE": S, "K": 16, "BM": 32, "BN": 128, "USE_OTHER": False},
                     224, R_2, {**mb, "op": "copy", "mask": "stat_o0"})
            add_case("G3_2d_i8", f"a3_i8_copy_dyn1_{sname}",
                     k2d_copy_dyn, (xi8, yi8, M, N, S), {"K": 16, "BM": 32, "BN": 128, "USE_OTHER": True},
                     224, R_3, {**mb, "op": "copy", "mask": "dyn_o1"})
            add_case("G3_2d_i8", f"a3_i8_copy_blkptr_{sname}",
                     k2d_blkptr_copy_stat, (xi8, yi8), {"M": M, "N": N, "STRIDE": S, "K": 16, "BM": 32, "BN": 128},
                     224, R_2, {**mb, "op": "copy", "mask": "blkptr_stat"})
            add_case("G3_2d_i8_sl", f"a3_i8_sl_copy_stat1_{sname}",
                     k2d_sl_copy_stat, (xi8, yi8), {"M": M, "N": N, "STRIDE": S, "BM": 32, "BN": 128, "USE_OTHER": True},
                     448, R_3, {**mb, "op": "copy_sl", "mask": "stat_o1"})

    # G3B: fp16 (4KB) & fp32 (4KB & 16KB)
    for dt_name, BM, BN, k_iter, s_list in [
        ("fp16", 32, 64, 16, [(32,64,64), (32,63,63), (31,63,63), (31,64,64), (32,48,48)]),
        ("fp32", 32, 32, 16, [(32,32,32), (32,31,31), (31,31,31), (31,32,32), (32,24,24)]),
        ("fp32", 32, 128, 8, [(32,128,128), (32,127,127), (31,127,127), (31,128,128), (32,96,96)]),
    ]:
        xt, yt = pools[dt_name]
        eb = ELEM_BYTES[dt_name]
        tile_kb = (BM * BN * eb) // 1024
        for M, N, S in s_list:
            sname = f"{M}x{N}_s{S}"
            mb = {"dtype": dt_name, "tile_kb": tile_kb, "shape": sname, "M": M, "N": N, "stride": S, "bytes": M * N * eb, "regime": "hot"}
            add_case(f"G3_2d_{dt_name}_{tile_kb}k", f"a3_{dt_name}_{tile_kb}k_copy_{sname}",
                     k2d_copy_stat, (xt, yt), {"M": M, "N": N, "STRIDE": S, "K": k_iter, "BM": BM, "BN": BN, "USE_OTHER": True},
                     224, R_3, {**mb, "op": "copy", "mask": "stat_o1"})
            add_case(f"G3_2d_{dt_name}_{tile_kb}k", f"a3_{dt_name}_{tile_kb}k_load_{sname}",
                     k2d_load_stat, (xt, out_buf), {"M": M, "N": N, "STRIDE": S, "K": k_iter, "BM": BM, "BN": BN, "USE_OTHER": True, "IS_INT": False},
                     224, R_2, {**mb, "op": "load", "mask": "stat_o1"})
            add_case(f"G3_2d_{dt_name}_{tile_kb}k", f"a3_{dt_name}_{tile_kb}k_store_{sname}",
                     k2d_store_stat, (yt,), {"M": M, "N": N, "STRIDE": S, "K": k_iter, "BM": BM, "BN": BN},
                     224, R_2, {**mb, "op": "store", "mask": "stat"})

    print(f"Total (case, route) items to measure: {len(items)}", flush=True)

    # Execute in batches of 30 (cold cases get reps=5, drop=2; hot cases get reps=8, drop=2)
    all_results = []
    BATCH_SZ = 30
    for bi in range(0, len(items), BATCH_SZ):
        chunk = items[bi:bi + BATCH_SZ]
        is_cold_chunk = any(x[0].get("regime") == "cold" for x in chunk)
        reps = 5 if is_cold_chunk else 8
        bt0 = time.time()
        recs = profile_batch(chunk, PROF_ROOT / f"b{bi:04d}", reps=reps, drop=2)
        all_results.extend(recs)
        ok_cnt = sum(1 for r in recs if r.get("status") == "OK")
        print(f"[BATCH {bi // BATCH_SZ + 1:02d}/{(len(items) + BATCH_SZ - 1) // BATCH_SZ:02d}] "
              f"items={bi+1}..{bi+len(chunk)} ok={ok_cnt}/{len(chunk)} dt={time.time()-bt0:.1f}s "
              f"(elapsed={time.time()-t0:.1f}s)", flush=True)
        # Incremental save
        (OUT_DIR / "align_probe_results.json").write_text(json.dumps(all_results, indent=2))

    # Print compact case-level summary
    by_cid = {}
    order = []
    for r in all_results:
        k = (r["group"], r["cid"])
        if k not in by_cid:
            by_cid[k] = []
            order.append(k)
        by_cid[k].append(r)
    for grp, cid in order:
        parts = []
        for r in by_cid[(grp, cid)]:
            if r["status"] == "OK":
                parts.append(f"{r['route']}={r['avg_us']:.2f}us")
            else:
                parts.append(f"{r['route']}=ERR")
        print(f"[{grp}] {cid:<44s} | " + "  ".join(parts), flush=True)

    print(f"\nALL DONE in {time.time() - t0:.1f}s! Total={len(all_results)}", flush=True)


if __name__ == "__main__":
    main()
