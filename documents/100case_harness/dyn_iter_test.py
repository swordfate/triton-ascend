#!/usr/bin/env python3
"""Static (constexpr-unrolled) vs dynamic (runtime iters) serial chain kernel A/B."""
import json, statistics, sys
from pathlib import Path
import torch, torch_npu, triton
import triton.language as tl
from profile_utils import profile_kernel

@triton.jit
def serial_static(inp, out, numel, XBLOCK: tl.constexpr, XSUB: tl.constexpr):
    offset = tl.program_id(0) * XBLOCK
    acc = tl.zeros((XSUB,), dtype=tl.float32)
    for sub in range(0, XBLOCK, XSUB):
        index = offset + sub + tl.arange(0, XSUB)
        mask = index < numel
        acc += tl.load(inp + index, mask=mask, other=0.0)
    tl.store(out + tl.program_id(0) * XSUB + tl.arange(0, XSUB), acc,
             mask=tl.program_id(0) * XSUB + tl.arange(0, XSUB) < numel)

@triton.jit(do_not_specialize=["iters"])
def serial_dynamic(inp, out, numel, iters, XSUB: tl.constexpr):
    offset = tl.program_id(0) * iters * XSUB
    acc = tl.zeros((XSUB,), dtype=tl.float32)
    for sub in range(iters):
        index = offset + sub * XSUB + tl.arange(0, XSUB)
        mask = index < numel
        acc += tl.load(inp + index, mask=mask, other=0.0)
    tl.store(out + tl.program_id(0) * XSUB + tl.arange(0, XSUB), acc)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=1)
    a = ap.parse_args()
    import os
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(a.dev)
    torch_npu.npu.set_device(0)

    XB, XS, grid, W = 4096, 128, 1, 4     # guard_serial_f32_w4_b4k_i4 shape
    iters = XB // XS                       # 32
    numel = grid * XB
    src = (torch.rand(numel) * 7).to(torch.float32).to("npu")
    out_s = torch.zeros(grid * XS, dtype=torch.float32, device="npu")
    out_d = torch.zeros(grid * XS, dtype=torch.float32, device="npu")

    kw = {"num_warps": W, "compile_mode": "simt_only", "superblock_factor": 1}
    f_s = lambda: serial_static[(grid,)](src, out_s, numel, XB, XS, **kw)
    it = iters
    f_d = lambda: serial_dynamic[(grid,)](src, out_d, numel, it, XS, **kw)
    for _ in range(3):
        f_s(); f_d()
    torch.npu.synchronize()
    exp = src.reshape(grid, iters, XS).sum(1).reshape(grid * XS)
    ok_s = torch.allclose(out_s, exp, atol=1e-3)
    ok_d = torch.allclose(out_d, exp, atol=1e-3)

    def med(fn):
        s = []
        for _ in range(3):
            fn()
        torch.npu.synchronize()
        for _ in range(5):
            b = torch.npu.Event(enable_timing=True); e = torch.npu.Event(enable_timing=True)
            b.record()
            for _ in range(20):
                fn()
            e.record(); torch.npu.synchronize()
            s.append(float(b.elapsed_time(e)) * 1000.0 / 20)
        return statistics.median(s)

    prof_s = profile_kernel(f_s, Path("/tmp/dyn_prof"), "serial_static")
    prof_d = profile_kernel(f_d, Path("/tmp/dyn_prof"), "serial_dynamic")
    print(json.dumps({
        "correct_static": ok_s, "correct_dynamic": ok_d,
        "event_us": {"static": round(med(f_s), 3), "dynamic": round(med(f_d), 3)},
        "profiler_kernel_us": {"static": prof_s.get("average_us"), "dynamic": prof_d.get("average_us")},
        "per_iter_us": {"static": round((prof_s.get("average_us") or 0) / iters, 1),
                         "dynamic": round((prof_d.get("average_us") or 0) / iters, 1)},
        "iters": iters, "shape": "fp32 W4 grid1 %dB/prog te=1.0/sub" % (XB * 4),
    }, indent=1))

main()
