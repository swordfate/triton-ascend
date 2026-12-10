#!/usr/bin/env python3
"""
Hardware NPU-2 measurement of:
  1. Direct non-power-of-2 Triton-Ascend SIMD kernels (tl.arange(0, 32/31) x tl.arange(0, 127))
     vs masked power-of-2 (BM=32, BN=128) kernels, for packed (stride=N) vs strided (stride=128).
  2. Clean 1650 MHz burn-in recheck of any batch-boundary items from exp_run2.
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

OUT_DIR = Path("/home/c00946898/cal_align_probe/exp_nonpow2_hw")
CACHE_DIR = Path("/home/c00946898/cal_align_probe/exp_run1/triton_cache")
PROF_ROOT = OUT_DIR / "_prof_tmp"


@triton.jit
def k_burnin(X, Y, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + offs, tl.load(X + offs) + 1.0)


@triton.jit
def k_dir_copy(X, Y, M: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, M)[:, None]
    rn = tl.arange(0, N)[None, :]
    tile_span = M * STRIDE
    base = pid * (K * tile_span)
    for k in range(K):
        offs = base + k * tile_span + rm * STRIDE + rn
        tl.store(Y + offs, tl.load(X + offs))


@triton.jit
def k_dir_copy_aligned_tile(X, Y, M: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr,
                            TILE_SPAN: tl.constexpr, K: tl.constexpr):
    """Same as k_dir_copy, but TILE_SPAN is 32B-aligned (e.g. 4096) so k=1..15 start 32B-aligned too!"""
    pid = tl.program_id(0)
    rm = tl.arange(0, M)[:, None]
    rn = tl.arange(0, N)[None, :]
    base = pid * (K * TILE_SPAN)
    for k in range(K):
        offs = base + k * TILE_SPAN + rm * STRIDE + rn
        tl.store(Y + offs, tl.load(X + offs))


@triton.jit
def k_dir_add(X, Y, M: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, M)[:, None]
    rn = tl.arange(0, N)[None, :]
    tile_span = M * STRIDE
    base = pid * (K * tile_span)
    for k in range(K):
        offs = base + k * tile_span + rm * STRIDE + rn
        tl.store(Y + offs, tl.load(X + offs) + 1)


@triton.jit
def k_dir_load(X, OUT, M: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, M)[:, None]
    rn = tl.arange(0, N)[None, :]
    tile_span = M * STRIDE
    base = pid * (K * tile_span)
    acc = tl.zeros((M, N), dtype=tl.int8)
    for k in range(K):
        offs = base + k * tile_span + rm * STRIDE + rn
        acc = acc + tl.load(X + offs)
    tl.store(OUT + pid, tl.sum(acc.to(tl.int32)).to(tl.float32))


@triton.jit
def k_dir_store(Y, M: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, M)[:, None]
    rn = tl.arange(0, N)[None, :]
    tile_span = M * STRIDE
    base = pid * (K * tile_span)
    v = tl.full((M, N), 1, dtype=tl.int8)
    for k in range(K):
        offs = base + k * tile_span + rm * STRIDE + rn
        tl.store(Y + offs, v)


@triton.jit
def k1d_off_copy_chk(X, Y, OFF, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    base = pid * (K * BLOCK) + OFF
    for k in range(K):
        offs = base + k * BLOCK + lane
        tl.store(Y + offs, tl.load(X + offs))


def profile_batch(batch_items, burnin_fn, prof_dir: Path, reps: int = 8, drop: int = 2):
    valid = []
    for rec, call_fn, kname in batch_items:
        for _ in range(3):
            call_fn()
        torch.npu.synchronize()
        valid.append((rec, call_fn, kname))

    # Wake NPU DVFS clock cleanly to 1650 MHz right before profiling!
    for _ in range(25):
        burnin_fn()
    torch.npu.synchronize()

    shutil.rmtree(prof_dir, ignore_errors=True)
    prof_dir.mkdir(parents=True, exist_ok=True)
    config = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
    )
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

    krows = []
    for p in sorted(prof_dir.rglob("kernel_details.csv")):
        with p.open(newline="", encoding="utf-8", errors="ignore") as fh:
            for row in csv.DictReader(fh):
                nm = row.get("Name", "") or row.get("Type", "")
                if nm.startswith(("k_dir_", "k1d_off_copy_chk")):
                    krows.append((nm, float(row["Duration(us)"])))
    shutil.rmtree(prof_dir, ignore_errors=True)
    assert len(krows) == len(valid) * reps, f"Got {len(krows)} != {len(valid)*reps}"

    out = []
    for i, (rec, _, kname) in enumerate(valid):
        sl = krows[i * reps:(i + 1) * reps]
        assert all(kname in nm for nm, _ in sl)
        durs = [d for _, d in sl[drop:]]
        r = dict(rec)
        r["avg_us"] = round(sum(durs) / len(durs), 3)
        r["min_us"] = round(min(durs), 3)
        r["max_us"] = round(max(durs), 3)
        out.append(r)
    return out


def main():
    torch.npu.set_device(0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = str(CACHE_DIR)

    xi8 = torch.ones((64 * 1024 * 1024,), dtype=torch.int8, device="npu")
    yi8 = torch.zeros_like(xi8)
    xf32 = torch.ones((16 * 1024 * 1024,), dtype=torch.float32, device="npu")
    yf32 = torch.zeros_like(xf32)
    out_buf = torch.zeros(1024, dtype=torch.float32, device="npu")

    burnin = lambda: k_burnin[(224,)](xf32, yf32, BLOCK=4096, num_warps=4, compile_mode="simd", auto_simt_scope_mode="off")
    burnin()
    torch.npu.synchronize()

    simd_kw = dict(num_warps=4, compile_mode="simd", superblock_factor=1,
                   logical_program_count_hint=224, physical_vector_core_count_hint=56,
                   auto_simt_scope_mode="off")

    shapes = [
        ("32x128_s128", 32, 128, 128),
        ("32x127_s127", 32, 127, 127),
        ("32x127_s128", 32, 127, 128),
        ("31x127_s127", 31, 127, 127),
        ("31x127_s128", 31, 127, 128),
        ("31x128_s128", 31, 128, 128),
        ("32x96_s96",   32,  96,  96),
        ("32x96_s128",  32,  96, 128),
        ("32x112_s112", 32, 112, 112),
        ("32x112_s128", 32, 112, 128),
    ]
    items = []
    for sname, M, N, S in shapes:
        items.append(({"cid": f"dir_copy_{sname}", "op": "copy", "shape": sname, "M": M, "N": N, "S": S},
                      lambda M=M, N=N, S=S: k_dir_copy[(224,)](xi8, yi8, M=M, N=N, STRIDE=S, K=16, **simd_kw),
                      "k_dir_copy"))
        items.append(({"cid": f"dir_copy_aligntile_{sname}", "op": "copy_aligntile", "shape": sname, "M": M, "N": N, "S": S},
                      lambda M=M, N=N, S=S: k_dir_copy_aligned_tile[(224,)](xi8, yi8, M=M, N=N, STRIDE=S, TILE_SPAN=4096, K=16, **simd_kw),
                      "k_dir_copy_aligned_tile"))
        items.append(({"cid": f"dir_add_{sname}", "op": "add", "shape": sname, "M": M, "N": N, "S": S},
                      lambda M=M, N=N, S=S: k_dir_add[(224,)](xi8, yi8, M=M, N=N, STRIDE=S, K=16, **simd_kw),
                      "k_dir_add"))
        items.append(({"cid": f"dir_load_{sname}", "op": "load", "shape": sname, "M": M, "N": N, "S": S},
                      lambda M=M, N=N, S=S: k_dir_load[(224,)](xi8, out_buf, M=M, N=N, STRIDE=S, K=16, **simd_kw),
                      "k_dir_load"))
        items.append(({"cid": f"dir_store_{sname}", "op": "store", "shape": sname, "M": M, "N": N, "S": S},
                      lambda M=M, N=N, S=S: k_dir_store[(224,)](yi8, M=M, N=N, STRIDE=S, K=16, **simd_kw),
                      "k_dir_store"))

    # Also recheck 1KB & 4KB base-pointer copy at clean 1650 MHz!
    for lbl, blk, k_it in [("1k", 1024, 32), ("4k", 4096, 16)]:
        for off in (0, 1, 16):
            for cm, fac, rw in [("simd", 1, 4), ("simt_only", 1, 16), ("simt_only", 4, 16)]:
                rname = "simd" if cm == "simd" else f"simt_f{fac}"
                kw = dict(num_warps=rw, compile_mode=cm, superblock_factor=fac,
                          logical_program_count_hint=224, physical_vector_core_count_hint=56,
                          auto_simt_scope_mode="off")
                items.append(({"cid": f"rechk_{lbl}_copy_off{off}_{rname}", "op": "rechk", "route": rname, "blk": blk, "off": off},
                              lambda off=off, blk=blk, k_it=k_it, kw=kw: k1d_off_copy_chk[(224,)](xi8, yi8, off, K=k_it, BLOCK=blk, **kw),
                              "k1d_off_copy_chk"))

    res = profile_batch(items, burnin, PROF_ROOT / "b0", reps=8, drop=2)
    out_p = OUT_DIR / "nonpow2_hw_results.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"\n=== DIRECT NON-POW2 SIMD HARDWARE RESULTS (1650 MHz clean) ===")
    base = {}
    for r in res:
        if r.get("shape") == "32x128_s128":
            base[r["op"]] = r["avg_us"]
    for r in res:
        b = base.get(r["op"])
        pct = f" ({(r['avg_us']-b)/b*100:+5.1f}%)" if (b and r.get("shape") != "32x128_s128") else ""
        print(f"  {r['cid']:<38s} | avg={r['avg_us']:6.2f}us [{r['min_us']:.2f}..{r['max_us']:.2f}]{pct}")


if __name__ == "__main__":
    main()
