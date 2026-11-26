#!/usr/bin/env python3
"""Chain-latency sweeps: 9 (W, bytes-per-iter) geometries x iters 1..2048."""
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

ITERS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]

def run_geom(dev, W, step, tag):
    import os
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(dev)
    torch_npu.npu.set_device(0)
    grid = 1
    kw = {"num_warps": W, "compile_mode": "simt_only", "superblock_factor": 1}
    maxit = max(ITERS)
    numel = grid * maxit * step
    src = (torch.rand(numel) * 7).to(torch.float32).to("npu")
    out = torch.zeros(grid * step, dtype=torch.float32, device="npu")
    pts = []
    for iters in ITERS:
        n = grid * iters * step
        fn = lambda: serial_chain[(grid,)](src, out, n, iters, step, **kw)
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
        try:
            prof = profile_kernel(fn, Path("/tmp/sweep9_prof"), "serial_chain")
            kus = prof.get("average_us")
        except Exception:
            kus = None
        pts.append({"W": W, "step": step, "iters": iters,
                     "bytes": step * 4, "te": step / (32.0 * W),
                     "kernel_us": kus, "event_us": round(statistics.median(s), 3)})
        print(json.dumps(pts[-1]), flush=True)
    json.dump(pts, open("/tmp/sweep9_%s.json" % tag, "w"), indent=1)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)   # 0: W1,W4  1: W8 + leftovers
    ap.add_argument("--dev", type=int, default=1)
    a = ap.parse_args()
    jobs = {0: [(1, 128), (1, 256), (1, 1024), (4, 128), (4, 256)],
            1: [(4, 1024), (8, 128), (8, 256), (8, 1024)]}[a.shard]
    for W, step in jobs:
        run_geom(a.dev, W, step, "W%d_s%d" % (W, step))
    print("SHARD%d_DONE" % a.shard)

main()
