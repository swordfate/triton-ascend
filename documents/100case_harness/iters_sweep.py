#!/usr/bin/env python3
"""Serial-chain kernel: sweep ITERS at fixed per-iter geometry.
Tests: per-iter cost = marginal (§3.2) + unamortized_latency/iters ?"""
import json, statistics, sys
from pathlib import Path
import torch, torch_npu, triton
import triton.language as tl
from profile_utils import profile_kernel

@triton.jit(do_not_specialize=["iters"])
def serial_chain(inp, out, numel, iters, STEP: tl.constexpr):
    offset = tl.program_id(0) * (iters * STEP)
    lane = tl.arange(0, STEP)
    acc = tl.zeros((STEP,), dtype=tl.float32)
    for sub in range(iters):
        index = offset + sub * STEP + lane
        mask = index < numel
        acc += tl.load(inp + index, mask=mask, other=0.0)
    tl.store(out + tl.program_id(0) * STEP + lane, acc)

def main():
    import argparse, os
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=1)
    a = ap.parse_args()
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(a.dev)
    torch_npu.npu.set_device(0)

    STEP = 256            # elems per iteration (fp32: 1KB per iter, te=8 @ W4)
    grid, W = 1, 4
    kw = {"num_warps": W, "compile_mode": "simt_only", "superblock_factor": 1}
    maxit = 2048
    numel = grid * maxit * STEP
    src = (torch.rand(numel) * 7).to(torch.float32).to("npu")
    out = torch.zeros(grid * STEP, dtype=torch.float32, device="npu")

    res = []
    for iters in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
        n = grid * iters * STEP
        fn = lambda: serial_chain[(grid,)](src, out, n, iters, STEP, **kw)
        for _ in range(3):
            fn()
        torch.npu.synchronize()
        s = []
        for _ in range(5):
            b = torch.npu.Event(enable_timing=True); e = torch.npu.Event(enable_timing=True)
            b.record()
            for _ in range(10):
                fn()
            e.record(); torch.npu.synchronize()
            s.append(float(b.elapsed_time(e)) * 1000.0 / 10)
        prof = profile_kernel(fn, Path("/tmp/iters_prof"), "serial_chain")
        res.append({"iters": iters, "event_us": round(statistics.median(s), 3),
                     "kernel_us": round(prof.get("average_us"), 3),
                     "per_iter_ns": round(prof.get("average_us") * 1000.0 / iters, 1)})
        print(json.dumps(res[-1]))
    print("TABLE")
    for r in res:
        print("  iters=%4d kernel=%8.3f us  per-iter=%7.1f ns" % (r["iters"], r["kernel_us"], r["per_iter_ns"]))
    # linear fit on the tail (iters>=128): total = C0 + m*iters
    import numpy as np
    x = np.array([r["iters"] for r in res if r["iters"] >= 128], dtype=float)
    y = np.array([r["kernel_us"] for r in res if r["iters"] >= 128], dtype=float)
    A = np.vstack([np.ones_like(x), x]).T
    c, m = np.linalg.lstsq(A, y, rcond=None)[0]
    print("TAIL FIT: total_us = %.3f + %.4f * iters  -> marginal=%.1f ns/iter, fixed=%.3f us" %
          (c, m, m * 1000.0, c))

main()
