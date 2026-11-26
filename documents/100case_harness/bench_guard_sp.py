#!/usr/bin/env python3
"""Serial and parallel guard cases with sequential (non-rotate) addressing.

These use constexpr ITERS and sequential block addressing so the
StagePartitioner can recognize the loop structure and the contiguous
cost model can claim the accesses.
"""
import argparse, json, statistics
from pathlib import Path
import torch, torch_npu, triton
import triton.language as tl
from triton.runtime import driver
from profile_utils import profile_kernel

@triton.jit
def serial_seq(src, o_ptr, ITERS: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), src.dtype.element_ty)
    for step in range(ITERS):
        acc += tl.load(src + step * BLOCK + lane)
    tl.store(o_ptr + lane, acc)

@triton.jit
def parallel_seq(src, dst, ITERS: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    for step in range(ITERS):
        v = tl.load(src + step * BLOCK + lane)
        tl.store(dst + step * BLOCK + lane, v)

def route_kwargs(args):
    vc = int(driver.active.utils.get_device_properties(torch.npu.current_device())["num_vectorcore"])
    return {"num_warps": args.warps, "compile_on_910_95": True,
            "compile_mode": "simd_simt" if args.route == "auto" else args.route,
            "superblock_factor": 1, "logical_program_count_hint": 1,
            "physical_vector_core_count_hint": vc,
            "auto_simt_scope_mode": "auto" if args.route == "auto" else "off"}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True)
    p.add_argument("--route", default="auto")
    p.add_argument("--warps", type=int, default=1)
    p.add_argument("--factor", type=int, default=1)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--compile-only", action="store_true")
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--profile-dir", type=Path)
    args = p.parse_args()
    kw = route_kwargs(args)
    iters, block = 16, 256
    if args.case.startswith("guard_serial"):
        dtype = torch.float32 if "f32" in args.case else torch.float16
        w = 1 if "w1" in args.case else 4
        kw["num_warps"] = w
        src = (torch.rand(iters * block) * 7).to(dtype).to("npu")
        o = torch.zeros(block, dtype=dtype, device="npu")
        expected = src[:iters * block].reshape(iters, block).sum(0).to(dtype)
        fn = lambda: serial_seq[(1,)](src, o, iters, block, **kw)
        kn = "serial_seq"
    elif args.case.startswith("guard_par"):
        dtype = torch.float32 if "f32" in args.case else torch.float16
        w = 1 if "w1" in args.case else 4
        kw["num_warps"] = w
        src = (torch.rand(iters * block) * 7).to(dtype).to("npu")
        dst = torch.zeros(iters * block, dtype=dtype, device="npu")
        expected = src.clone()
        fn = lambda: parallel_seq[(1,)](src, dst, iters, block, **kw)
        kn = "parallel_seq"
    else:
        raise ValueError(args.case)
    fn(); torch.npu.synchronize()
    max_abs = float((actual - expected).abs().max()) if (actual := o if "serial" in args.case else dst) is not None else 0
    tol = (2e-2, 2e-2) if actual.dtype == torch.float16 else (1e-3, 1e-3)
    torch.testing.assert_close(actual, expected, rtol=tol[0], atol=tol[1])
    if args.compile_only:
        print(json.dumps({"case": args.case, "correct": True, "compile_only": True}, indent=2))
        return
    for _ in range(args.warmup): fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(args.repeats):
        b = torch.npu.Event(enable_timing=True); e = torch.npu.Event(enable_timing=True)
        b.record()
        for _ in range(args.batch): fn()
        e.record(); torch.npu.synchronize()
        samples.append(float(b.elapsed_time(e)) * 1000.0 / args.batch)
    samples.sort()
    prof = profile_kernel(fn, args.profile_dir, kn) if args.profile_dir else None
    print(json.dumps({"case": args.case, "elapsed_us": {"median": statistics.median(samples)},
        "profiler_kernel_duration_average_us": prof.get("average_us") if prof else None}, indent=2))

if __name__ == "__main__":
    main()
