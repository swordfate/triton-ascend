#!/usr/bin/env python3
"""
Targeted SIMT Alignment / Vectorization-Width Calibration Matrix (Ascend 950PR, 1650 MHz).

Isolates the exact physical scaling law when Triton's AxisInfo reduces SIMT
vectorization width `vec = min(128/elemBits, ptrAlign, ptrContig, maskConstancy)`:
  S1. Core mechanism comparison (same bytes=4KB & 16KB, W=16, g=224):
      1D base-offset (no mask) vs 1D static mask vs 1D global dynamic tail vs 2D row tail
      across vecBytes in {1, 2, 4, 8, 16} and dtypes in {int8, fp16, bf16, fp32, int64}.
  S2. Scaling with W (4, 8, 16, 32), block bytes (1KB, 4KB, 16KB), F (1, 2, 4),
      and single-core g=1 vs full-chip g=56 vs multi-wave g=224!
  S3. Straight-line (K=1) vs Loop (K=16) and Hot L2 vs Cold HBM (64KB, 224-448 MiB).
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

OUT_DIR = Path("/home/c00946898/cal_simt_align/run1")
PROF_ROOT = OUT_DIR / "_prof_tmp"

DTYPE_MAP = {
    "int8": torch.int8,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
    "int64": torch.int64,
}
ELEM_BYTES = {"int8": 1, "fp16": 2, "bf16": 2, "fp32": 4, "int64": 8}


@triton.jit
def k_burnin(X, Y, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + offs, tl.load(X + offs) + 1.0)


# --- Straight-line 1D global tail (real-world 1D pattern) ---
@triton.jit
def ks_sl_copy_glob(X, Y, TOTAL_N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < TOTAL_N
    tl.store(Y + offs, tl.load(X + offs, mask=m, other=0), mask=m)


@triton.jit
def ks_sl_store_glob(Y, TOTAL_N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < TOTAL_N
    v = tl.full((BLOCK,), 1, dtype=Y.dtype.element_ty)
    tl.store(Y + offs, v, mask=m)


@triton.jit
def ks_sl_load_glob(X, OUT, TOTAL_N, BLOCK: tl.constexpr, IS_INT: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < TOTAL_N
    x = tl.load(X + offs, mask=m, other=0)
    if IS_INT:
        tl.store(OUT + pid, tl.sum(x.to(tl.int32)).to(tl.float32))
    else:
        tl.store(OUT + pid, tl.sum(x.to(tl.float32)))


# --- Loop 1D base-pointer offset (no mask) ---
@triton.jit
def ks_lp_copy_off(X, Y, OFF, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    base = pid * (K * BLOCK) + OFF
    for k in range(K):
        offs = base + k * BLOCK + lane
        tl.store(Y + offs, tl.load(X + offs))


@triton.jit
def ks_lp_store_off(Y, OFF, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    base = pid * (K * BLOCK) + OFF
    v = tl.full((BLOCK,), 1, dtype=Y.dtype.element_ty)
    for k in range(K):
        offs = base + k * BLOCK + lane
        tl.store(Y + offs, v)


@triton.jit
def ks_lp_load_off(X, OUT, OFF, K: tl.constexpr, BLOCK: tl.constexpr, IS_INT: tl.constexpr):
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


# --- Loop 1D static mask ---
@triton.jit
def ks_lp_copy_stat(X, Y, N: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    m = lane < N
    base = pid * (K * BLOCK)
    for k in range(K):
        offs = base + k * BLOCK + lane
        tl.store(Y + offs, tl.load(X + offs, mask=m, other=0), mask=m)


@triton.jit
def ks_lp_store_stat(Y, N: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    m = lane < N
    base = pid * (K * BLOCK)
    v = tl.full((BLOCK,), 1, dtype=Y.dtype.element_ty)
    for k in range(K):
        offs = base + k * BLOCK + lane
        tl.store(Y + offs, v, mask=m)


@triton.jit
def ks_lp_load_stat(X, OUT, N: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr, IS_INT: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    m = lane < N
    base = pid * (K * BLOCK)
    acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for k in range(K):
        offs = base + k * BLOCK + lane
        acc = acc + tl.load(X + offs, mask=m, other=0)
    if IS_INT:
        tl.store(OUT + pid, tl.sum(acc.to(tl.int32)).to(tl.float32))
    else:
        tl.store(OUT + pid, tl.sum(acc.to(tl.float32)))


# --- Loop 1D dynamic mask ---
@triton.jit
def ks_lp_copy_dyn(X, Y, N, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    m = lane < N
    base = pid * (K * BLOCK)
    for k in range(K):
        offs = base + k * BLOCK + lane
        tl.store(Y + offs, tl.load(X + offs, mask=m, other=0), mask=m)


@triton.jit
def ks_lp_store_dyn(Y, N, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    m = lane < N
    base = pid * (K * BLOCK)
    v = tl.full((BLOCK,), 1, dtype=Y.dtype.element_ty)
    for k in range(K):
        offs = base + k * BLOCK + lane
        tl.store(Y + offs, v, mask=m)


# --- Loop 2D row-tail ---
@triton.jit
def ks_lp_2d_copy(X, Y, M: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr,
                  K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)[:, None]
    rn = tl.arange(0, BN)[None, :]
    m = (rm < M) & (rn < N)
    tile_span = M * STRIDE
    base = pid * (K * tile_span)
    for k in range(K):
        offs = base + k * tile_span + rm * STRIDE + rn
        tl.store(Y + offs, tl.load(X + offs, mask=m, other=0), mask=m)


@triton.jit
def ks_lp_2d_store(Y, M: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr,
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


def profile_batch(batch_items, burnin_fn, prof_dir: Path, reps: int = 8, drop: int = 2):
    valid = []
    out = []
    for rec, call_fn, kname in batch_items:
        try:
            for _ in range(3):
                call_fn()
            torch.npu.synchronize()
            valid.append((rec, call_fn, kname))
        except Exception as e:
            r = dict(rec)
            r["status"] = f"ERR:{str(e)[:120]}"
            out.append(r)

    if not valid:
        return out

    # Clean 1650 MHz burn-in right before profiling every batch!
    for _ in range(25):
        burnin_fn()
    torch.npu.synchronize()

    shutil.rmtree(prof_dir, ignore_errors=True)
    prof_dir.mkdir(parents=True, exist_ok=True)
    cfg = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
    )
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        record_shapes=False, profile_memory=False, with_stack=False,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(prof_dir)),
        experimental_config=cfg,
    ):
        for _, call_fn, _ in valid:
            for _ in range(reps):
                call_fn()
        torch.npu.synchronize()

    krows = []
    for p in sorted(prof_dir.rglob("kernel_details.csv")):
        with p.open(newline="", encoding="utf-8", errors="ignore") as fh:
            for row in csv.DictReader(fh):
                nm = row.get("Name", "") or row.get("Type", "")
                if nm.startswith("ks_"):
                    krows.append((nm, float(row["Duration(us)"])))
    shutil.rmtree(prof_dir, ignore_errors=True)
    assert len(krows) == len(valid) * reps, f"Row mismatch: {len(krows)} != {len(valid)*reps}"

    for i, (rec, _, kname) in enumerate(valid):
        sl = krows[i * reps:(i + 1) * reps]
        assert all(kname in nm for nm, _ in sl), f"Mismatch {kname} vs {sl[0][0]}"
        durs = [d for _, d in sl[drop:]]
        r = dict(rec)
        r["status"] = "OK"
        r["avg_us"] = round(sum(durs) / len(durs), 3)
        r["med_us"] = round(statistics.median(durs), 3)
        r["min_us"] = round(min(durs), 3)
        r["max_us"] = round(max(durs), 3)
        out.append(r)
    return out


def main():
    t0 = time.time()
    torch.npu.set_device(0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = str(OUT_DIR / "triton_cache")

    pools = {}
    for dt_name, dt in DTYPE_MAP.items():
        eb = ELEM_BYTES[dt_name]
        n_each = (260 * 1024 * 1024) // eb
        x = torch.empty(n_each, dtype=dt, device="npu")
        y = torch.empty(n_each, dtype=dt, device="npu")
        x.fill_(1.0 if dt.is_floating_point else 1)
        y.zero_()
        pools[dt_name] = (x, y)
    out_buf = torch.zeros(2048, dtype=torch.float32, device="npu")

    xf32, yf32 = pools["fp32"]
    burnin = lambda: k_burnin[(224,)](xf32, yf32, BLOCK=4096, num_warps=4, compile_mode="simd", auto_simt_scope_mode="off")
    burnin()
    torch.npu.synchronize()

    items = []

    def add(suite, cid, fn, pos_args, constexpr, g, W, F, meta):
        kw = dict(constexpr)
        kw.update({
            "num_warps": W,
            "compile_mode": "simt_only",
            "superblock_factor": F,
            "logical_program_count_hint": g,
            "physical_vector_core_count_hint": 56,
            "auto_simt_scope_mode": "off",
        })
        rec = {"suite": suite, "cid": cid, "g": g, "W": W, "F": F, **meta}
        items.append((rec, lambda fn=fn, g=g, pos_args=pos_args, kw=kw: fn[(g,)](*pos_args, **kw), fn.__name__))

    # =========================================================================
    # S1: Exact vecBytes step sweep across ALL 5 dtypes (4KB, W=16, F=1, g=224, K=16)
    #     Static mask delta in {0(nomask), 16e, 8e, 4e, 2e, 1e} -> tests EVERY vecBytes tier!
    # =========================================================================
    for dt_name in ("int8", "fp16", "bf16", "fp32", "int64"):
        eb = ELEM_BYTES[dt_name]
        is_int = dt_name in ("int8", "int64")
        blk_e = 4096 // eb
        xt, yt = pools[dt_name]
        # delta_e determines mask constancy = gcd(blk_e - delta_e, 16)
        deltas = [0, 16, 8, 4, 2, 1] if eb <= 2 else ([0, 16, 4, 2, 1] if eb == 4 else [0, 16, 1])
        for de in deltas:
            n_e = blk_e - de
            # Compute theoretical vecElems = min(16//eb, gcd(n_e, 16))
            import math
            vec_e = min(max(1, 16 // eb), math.gcd(n_e, 16) if de > 0 else 16)
            vec_b = vec_e * eb
            mb = {"dtype": dt_name, "eb": eb, "blk_b": 4096, "K": 16, "de": de, "vec_e": vec_e, "vec_b": vec_b, "regime": "hot"}
            if de == 0:
                add("S1_vec_tier", f"s1_{dt_name}_4k_store_d0", ks_lp_store_off, (yt, 0), {"K": 16, "BLOCK": blk_e}, 224, 16, 1, {**mb, "op": "store", "src": "nomask"})
                add("S1_vec_tier", f"s1_{dt_name}_4k_copy_d0",  ks_lp_copy_off,  (xt, yt, 0), {"K": 16, "BLOCK": blk_e}, 224, 16, 1, {**mb, "op": "copy", "src": "nomask"})
                add("S1_vec_tier", f"s1_{dt_name}_4k_load_d0",  ks_lp_load_off,  (xt, out_buf, 0), {"K": 16, "BLOCK": blk_e, "IS_INT": is_int}, 224, 16, 1, {**mb, "op": "load", "src": "nomask"})
            else:
                add("S1_vec_tier", f"s1_{dt_name}_4k_store_d{de}", ks_lp_store_stat, (yt,), {"N": n_e, "K": 16, "BLOCK": blk_e}, 224, 16, 1, {**mb, "op": "store", "src": "stat"})
                add("S1_vec_tier", f"s1_{dt_name}_4k_copy_d{de}",  ks_lp_copy_stat,  (xt, yt), {"N": n_e, "K": 16, "BLOCK": blk_e}, 224, 16, 1, {**mb, "op": "copy", "src": "stat"})
                if de in (16, 4, 2, 1):
                    add("S1_vec_tier", f"s1_{dt_name}_4k_load_d{de}", ks_lp_load_stat, (xt, out_buf), {"N": n_e, "K": 16, "BLOCK": blk_e, "IS_INT": is_int}, 224, 16, 1, {**mb, "op": "load", "src": "stat"})

    # =========================================================================
    # S2: Scaling with W (4, 8, 16, 32), F (1, 2, 4), block size (1KB, 4KB, 16KB),
    #     and grid (g=1 single-core vs g=56 1-wave vs g=224 4-wave)!
    #     Compare aligned (d=0 / d=16) vs unaligned (d=1 -> vecBytes = elemBytes)!
    # =========================================================================
    for dt_name in ("int8", "fp16", "fp32"):
        eb = ELEM_BYTES[dt_name]
        xt, yt = pools[dt_name]
        # 2A: W sweep at 4KB (g=224, K=16, F=1)
        blk_e = 4096 // eb
        for W in (4, 8, 16, 32):
            for de in (16, 1):
                n_e = blk_e - de
                vec_b = eb if de == 1 else min(16, 16 * eb)
                mb = {"dtype": dt_name, "eb": eb, "blk_b": 4096, "K": 16, "de": de, "vec_b": vec_b, "regime": "hot"}
                add("S2_W_scale", f"s2w_{dt_name}_4k_W{W}_store_d{de}", ks_lp_store_stat, (yt,), {"N": n_e, "K": 16, "BLOCK": blk_e}, 224, W, 1, {**mb, "op": "store"})
                add("S2_W_scale", f"s2w_{dt_name}_4k_W{W}_copy_d{de}",  ks_lp_copy_stat,  (xt, yt), {"N": n_e, "K": 16, "BLOCK": blk_e}, 224, W, 1, {**mb, "op": "copy"})
        # 2B: F sweep (F=1, 2, 4) & Size sweep (1KB, 4KB, 16KB) at W=16, g=224
        for blk_b, k_it in [(1024, 32), (4096, 16), (16384, 8)]:
            blk_e = blk_b // eb
            for F in (1, 2, 4):
                if blk_b == 16384 and dt_name == "int8" and F > 1:
                    continue
                for de in (16, 1):
                    n_e = blk_e - de
                    vec_b = eb if de == 1 else min(16, 16 * eb)
                    mb = {"dtype": dt_name, "eb": eb, "blk_b": blk_b, "K": k_it, "de": de, "vec_b": vec_b, "regime": "hot"}
                    add("S2_F_sz", f"s2f_{dt_name}_{blk_b//1024}k_F{F}_store_d{de}", ks_lp_store_stat, (yt,), {"N": n_e, "K": k_it, "BLOCK": blk_e}, 224, 16, F, {**mb, "op": "store"})
                    add("S2_F_sz", f"s2f_{dt_name}_{blk_b//1024}k_F{F}_copy_d{de}",  ks_lp_copy_stat,  (xt, yt), {"N": n_e, "K": k_it, "BLOCK": blk_e}, 224, 16, F, {**mb, "op": "copy"})
        # 2C: Grid scaling (g=1 vs g=56 vs g=224, 4KB, W=16, F=1, K=32) -> isolates local vs chip BW!
        blk_e = 4096 // eb
        for g_val in (1, 56, 224):
            for de in (16, 1):
                n_e = blk_e - de
                vec_b = eb if de == 1 else min(16, 16 * eb)
                mb = {"dtype": dt_name, "eb": eb, "blk_b": 4096, "K": 32, "de": de, "vec_b": vec_b, "regime": "hot"}
                add("S2_grid", f"s2g_{dt_name}_4k_g{g_val}_store_d{de}", ks_lp_store_stat, (yt,), {"N": n_e, "K": 32, "BLOCK": blk_e}, g_val, 16, 1, {**mb, "op": "store"})
                add("S2_grid", f"s2g_{dt_name}_4k_g{g_val}_copy_d{de}",  ks_lp_copy_stat,  (xt, yt), {"N": n_e, "K": 32, "BLOCK": blk_e}, g_val, 16, 1, {**mb, "op": "copy"})

    # =========================================================================
    # S3: Straight-line (K=1, global tail g=896, 1KB/4KB/16KB) + Cold HBM (64KB, g=224, K=12)
    #     + 2D row-tail (int8 32x127, fp16 32x63, fp32 32x31)
    # =========================================================================
    for dt_name in ("int8", "fp16", "fp32"):
        eb = ELEM_BYTES[dt_name]
        is_int = (dt_name == "int8")
        xt, yt = pools[dt_name]
        # Straight-line global tail (g=896, blk=4KB & 16KB, W=16, F=1 & F=4)
        for blk_b in (4096, 16384):
            blk_e = blk_b // eb
            full_n = 896 * blk_e
            for tag, tot_n, vec_b in [
                ("aligned", full_n - 16, min(16, 16 * eb)),
                ("unalign1", full_n - 1, eb),
            ]:
                for F in (1, 4):
                    mb = {"dtype": dt_name, "eb": eb, "blk_b": blk_b, "K": 1, "tag": tag, "vec_b": vec_b, "regime": "hot"}
                    add("S3_sl_glob", f"s3sl_{dt_name}_{blk_b//1024}k_F{F}_store_{tag}", ks_sl_store_glob, (yt, tot_n), {"BLOCK": blk_e}, 896, 16, F, {**mb, "op": "store"})
                    add("S3_sl_glob", f"s3sl_{dt_name}_{blk_b//1024}k_F{F}_copy_{tag}",  ks_sl_copy_glob,  (xt, yt, tot_n), {"BLOCK": blk_e}, 896, 16, F, {**mb, "op": "copy"})
                    if F == 1:
                        add("S3_sl_glob", f"s3sl_{dt_name}_{blk_b//1024}k_F{F}_load_{tag}", ks_sl_load_glob, (xt, out_buf, tot_n), {"BLOCK": blk_e, "IS_INT": is_int}, 896, 16, F, {**mb, "op": "load"})

        # Cold HBM (64KB, g=224, K=12 -> 168 MiB read / 336 MiB copy)
        blk_e = 65536 // eb
        for de in (16, 1):
            n_e = blk_e - de
            vec_b = eb if de == 1 else min(16, 16 * eb)
            mb = {"dtype": dt_name, "eb": eb, "blk_b": 65536, "K": 12, "de": de, "vec_b": vec_b, "regime": "cold"}
            add("S3_cold", f"s3c_{dt_name}_64k_store_d{de}", ks_lp_store_stat, (yt,), {"N": n_e, "K": 12, "BLOCK": blk_e}, 224, 16, 1, {**mb, "op": "store"})
            add("S3_cold", f"s3c_{dt_name}_64k_copy_d{de}",  ks_lp_copy_stat,  (xt, yt), {"N": n_e, "K": 12, "BLOCK": blk_e}, 224, 16, 1, {**mb, "op": "copy"})

    print(f"Total SIMT calibration items: {len(items)}", flush=True)
    all_res = []
    BATCH = 32
    for bi in range(0, len(items), BATCH):
        chunk = items[bi:bi + BATCH]
        is_cold = any(x[0].get("regime") == "cold" for x in chunk)
        reps = 5 if is_cold else 8
        bt0 = time.time()
        recs = profile_batch(chunk, burnin, PROF_ROOT / f"b{bi:04d}", reps=reps, drop=2)
        all_res.extend(recs)
        ok = sum(1 for r in recs if r.get("status") == "OK")
        print(f"[BATCH {bi//BATCH+1:02d}/{(len(items)+BATCH-1)//BATCH:02d}] "
              f"items={bi+1}..{bi+len(chunk)} ok={ok}/{len(chunk)} dt={time.time()-bt0:.1f}s "
              f"(elapsed={time.time()-t0:.1f}s)", flush=True)
        (OUT_DIR / "simt_align_cal.json").write_text(json.dumps(all_res, indent=2))

    print(f"\nDONE in {time.time()-t0:.1f}s! Saved {len(all_res)} records.", flush=True)


if __name__ == "__main__":
    main()
