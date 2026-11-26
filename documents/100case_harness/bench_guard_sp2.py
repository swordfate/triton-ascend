#!/usr/bin/env python3
"""Serial and parallel guard cases with grid=56 (matching real-world usage).

Serial: each program has its own acc chain over ITERS loads (dependency).
Parallel: each program does independent load/store pairs (no dependency).
Both use sequential addressing and constexpr ITERS for recognizability.
"""
import argparse, json, statistics
from pathlib import Path
import torch, torch_npu, triton
import triton.language as tl
from triton.runtime import driver
from profile_utils import profile_kernel

@triton.jit
def serial_multi(src, o_ptr, GRID: tl.constexpr, ITERS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    base = pid * BLOCK
    acc = tl.zeros((BLOCK,), src.dtype.element_ty)
    for step in range(ITERS):
        acc += tl.load(src + step * GRID * BLOCK + base + lane)
    tl.store(o_ptr + base + lane, acc)

@triton.jit
def parallel_multi(src, dst, ITERS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    base = pid * ITERS * BLOCK
    for step in range(ITERS):
        v = tl.load(src + base + step * BLOCK + lane)
        tl.store(dst + base + step * BLOCK + lane, v)

def route_kwargs(args, grid):
    vc = int(driver.active.utils.get_device_properties(
        torch.npu.current_device())["num_vectorcore"])
    return {"num_warps": args.warps, "compile_on_910_95": True,
            "compile_mode": "simd_simt" if args.route == "auto" else args.route,
            "superblock_factor": 1, "logical_program_count_hint": grid,
            "physical_vector_core_count_hint": vc,
            "auto_simt_scope_mode": "auto" if args.route == "auto" else "off"}

CASES = {
    "guard_serial_f32_w1_4kb":   dict(dtype=torch.float32, W=1, grid=4,  ITERS=16, BLOCK=256),
    "guard_serial_f32_w4_2kb":   dict(dtype=torch.float32, W=4, grid=4,  ITERS=16, BLOCK=128),
    "guard_serial_f16_w4_2kb":   dict(dtype=torch.float16, W=4, grid=4,  ITERS=16, BLOCK=256),
    "guard_parallel_f32_w1_4kb": dict(dtype=torch.float32, W=1, grid=56, ITERS=16, BLOCK=256),
    "guard_parallel_f32_w4_2kb": dict(dtype=torch.float32, W=4, grid=56, ITERS=16, BLOCK=128),
    "guard_parallel_f16_w8_4kb": dict(dtype=torch.float16, W=8, grid=56, ITERS=16, BLOCK=256),
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True, choices=list(CASES.keys()))
    p.add_argument("--route", default="auto")
    p.add_argument("--warps", type=int, default=None)
    p.add_argument("--factor", type=int, default=1)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--compile-only", action="store_true")
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--profile-dir", type=Path)
    args = p.parse_args()
    cfg = CASES[args.case]
    W = args.warps or cfg["W"]
    grid, iters, block = cfg["grid"], cfg["ITERS"], cfg["BLOCK"]
    dtype = cfg["dtype"]
    kw = route_kwargs(args, grid)
    kw["num_warps"] = W

    total = grid * iters * block
    src = (torch.rand(total) * 7).to(dtype).to("npu")

    if args.case.startswith("guard_serial"):
        o = torch.zeros(grid * block, dtype=dtype, device="npu")
        # program pid reads: src[step*GRID*BLOCK + pid*BLOCK + lane] for step in 0..ITERS-1
        # = src.reshape(ITERS, GRID, BLOCK).sum(0)[pid, :]
        expected = src[:iters * grid * block].reshape(iters, grid, block).sum(0).reshape(grid * block).to(dtype)
        fn = lambda: serial_multi[(grid,)](src, o, grid, iters, block, **kw)
        actual = o
    else:
        dst = torch.zeros(total, dtype=dtype, device="npu")
        expected = src.clone()
        fn = lambda: parallel_multi[(grid,)](src, dst, iters, block, **kw)
        actual = dst

    fn(); torch.npu.synchronize()
    max_abs = float((actual.float() - expected.float()).abs().max())
    tol = (2e-2, 2e-2) if dtype == torch.float16 else (1e-3, 1e-3)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=tol[0], atol=tol[1])

    if args.compile_only:
        print(json.dumps({"case": args.case, "correct": True,
                          "compile_only": True, "grid": grid,
                          **{k: v for k, v in metadata(args, cfg, grid).items()}},
                         indent=2, sort_keys=True))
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
    prof = profile_kernel(fn, args.profile_dir, get_kernel_name(args.case)) if args.profile_dir else None
    print(json.dumps({"case": args.case,
        "elapsed_us": {"median": statistics.median(samples), "minimum": samples[0]},
        "profiler_kernel_duration_average_us":
            prof.get("average_us") if prof else None}, indent=2, sort_keys=True))

def get_kernel_name(case):
    return "serial_multi" if "serial" in case else "parallel_multi"

def metadata(args, cfg, grid):
    return dict(grid=grid, W=cfg["W"], ITERS=cfg["ITERS"], BLOCK=cfg["BLOCK"],
                scenario="serial" if "serial" in args.case else "pipelined")

if __name__ == "__main__":
    main()
