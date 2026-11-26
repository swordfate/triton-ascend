#!/usr/bin/env python3
"""Phase-isolation probe for vector_add_n98432.

Three kernels with identical launch shape (n=98432, grid=97, BLOCK=1024, W=4, masked):
  A store_only : tl.store(out, const, mask)
  B copy       : x = load(x); store(out, x)
  C full       : x=load(x); y=load(y); store(out, x+y)   <- the real kernel

Measured with profiler kernel Duration (3 sessions x N samples, median of medians,
ABAB-ordered).  Deltas give the marginal cost of one masked 4KB load and of the
add, to compare against the costmodel's per-stage prices.
"""
import argparse, json, statistics
from pathlib import Path
import torch, torch_npu, triton
import triton.language as tl
from profile_utils import profile_kernel

@triton.jit
def va_store_only(out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(out_ptr + offs, tl.full((BLOCK,), 1.0, tl.float32), mask=m)

@triton.jit
def va_minimal(out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    tl.store(out_ptr + pid, 1.0)

@triton.jit
def va_store_unmasked(out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.full((BLOCK,), 1.0, tl.float32))

@triton.jit
def va_copy(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    tl.store(out_ptr + offs, x, mask=m)

@triton.jit
def va_full(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    tl.store(out_ptr + offs, x + y, mask=m)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=1)
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--batch", type=int, default=20)
    a = ap.parse_args()
    import os
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(a.dev)
    torch_npu.npu.set_device(0)
    n, BLOCK = 98432, 1024
    grid = triton.cdiv(n, BLOCK)
    x = torch.rand(n, device="npu")
    y = torch.rand(n, device="npu")
    out = torch.empty_like(x)
    kw = dict(num_warps=4, compile_mode="simd_simt", superblock_factor=1,
              logical_program_count_hint=grid)
    fns = {
        "minimal": lambda: va_minimal[(grid,)](out, n, BLOCK, **kw),
        "store_unmasked": lambda: va_store_unmasked[(grid,)](out, n, BLOCK, **kw),
        "store_only": lambda: va_store_only[(grid,)](out, n, BLOCK, **kw),
        "copy": lambda: va_copy[(grid,)](x, out, n, BLOCK, **kw),
        "full": lambda: va_full[(grid,)](x, y, out, n, BLOCK, **kw),
    }
    order = ["minimal", "store_unmasked", "store_only", "copy", "full"]
    res = {}
    for name in order:
        fn = fns[name]
        for _ in range(5):
            fn()
        torch.npu.synchronize()
        meds = []
        for s in range(a.sessions):
            prof = profile_kernel(fn, Path("/tmp/va_prof_%s_%d" % (name, s)), "va_" + name)
            meds.append(prof.get("average_us"))
        res[name] = statistics.median(meds)
        print("%-12s profiler_kernel_avg = %.3f us   (sessions: %s)" %
              (name, res[name], [round(m, 3) for m in meds]), flush=True)
    print()
    print("DERIVED:")
    print("  boundary+dispatch (scalar store)      = %.3f us" % res["minimal"])
    print("  4KB store unmasked all-in             = %.3f us" % res["store_unmasked"])
    print("  4KB store masked all-in               = %.3f us" % res["store_only"])
    print("  mask cost on store                    = %.3f us" % (res["store_only"] - res["store_unmasked"]))
    print("  one masked 4KB load        = copy - store_only = %.3f us" % (res["copy"] - res["store_only"]))
    print("  one masked 4KB load + add  = full - copy       = %.3f us" % (res["full"] - res["copy"]))
    print("  full kernel                = %.3f us  (reference 1.0.1 measured = 2.623 us)" % res["full"])
    json.dump(res, open("/tmp/va_phases.json", "w"), indent=1)

main()
