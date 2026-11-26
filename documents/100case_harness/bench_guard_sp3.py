#!/usr/bin/env python3
"""Serial and parallel guard cases modeled after working 100-case kernel patterns.

Pattern copied from pytest_strided_scatter_f32_s16 which gets a simt F1 route:
- tl.program_id(0) for offset
- inner loop range(0, XBLOCK, XBLOCK_SUB) with constexpr bounds
- load + store in loop body with mask
- grid > 1

Serial variants add an acc chain (cross-iteration dependency).
Parallel variants use independent load+store (no dependency).
"""
import argparse, json, statistics
from pathlib import Path
import torch, torch_npu, triton
import triton.language as tl
from triton.runtime import driver
from profile_utils import profile_kernel


@triton.jit
def serial_guard(inp, out, numel, XBLOCK: tl.constexpr, XSUB: tl.constexpr):
    offset = tl.program_id(0) * XBLOCK
    acc = tl.zeros((XSUB,), dtype=tl.float32)
    for sub in range(0, XBLOCK, XSUB):
        index = offset + sub + tl.arange(0, XSUB)
        mask = index < numel
        acc += tl.load(inp + index, mask=mask, other=0.0)
    tl.store(out + tl.program_id(0) * XSUB + tl.arange(0, XSUB),
             acc, mask=tl.program_id(0) * XSUB + tl.arange(0, XSUB) < numel)


@triton.jit
def parallel_guard(inp, out, numel, XBLOCK: tl.constexpr, XSUB: tl.constexpr):
    offset = tl.program_id(0) * XBLOCK
    for sub in range(0, XBLOCK, XSUB):
        index = offset + sub + tl.arange(0, XSUB)
        mask = index < numel
        v = tl.load(inp + index, mask=mask, other=0.0)
        tl.store(out + index, v, mask=mask)


def route_kwargs(args, grid):
    vc = int(driver.active.utils.get_device_properties(
        torch.npu.current_device())["num_vectorcore"])
    return {"num_warps": args.warps, "compile_on_910_95": True,
            "compile_mode": "simd_simt" if args.route == "auto" else args.route,
            "superblock_factor": 1, "logical_program_count_hint": grid,
            "physical_vector_core_count_hint": vc,
            "auto_simt_scope_mode": "auto" if args.route == "auto" else "off",
            "auto_simt_scope_dump": (str(args.report) + ".route.json") if args.route == "auto" else ""}


# 20 cases: 10 serial + 10 parallel, sweeping dtype/W/XBLOCK/XSUB/grid
SERIAL_CASES = {
    "guard_serial_f32_w1_b2k_i8":   dict(dtype=torch.float32, W=1, grid=1,  XB=2048, XS=256),
    "guard_serial_f32_w1_b4k_i4":   dict(dtype=torch.float32, W=1, grid=1,  XB=4096, XS=256),
    "guard_serial_f32_w4_b4k_i4":   dict(dtype=torch.float32, W=4, grid=1,  XB=4096, XS=128),
    "guard_serial_f16_w1_b2k_i2":   dict(dtype=torch.float16, W=1, grid=1,  XB=2048, XS=256),
    "guard_serial_f16_w4_b2k_i2":   dict(dtype=torch.float16, W=4, grid=1,  XB=2048, XS=128),
    "guard_serial_f16_w8_b4k_i2":   dict(dtype=torch.float16, W=8, grid=1,  XB=4096, XS=128),
    "guard_serial_i64_w4_b8k_i8":   dict(dtype=torch.int64,   W=4, grid=1,  XB=8192, XS=256),
    "guard_serial_i8_w1_b1k_i1":    dict(dtype=torch.int8,    W=1, grid=1,  XB=1024, XS=256),
    "guard_serial_f32_w8_b8k_i8":   dict(dtype=torch.float32, W=8, grid=1,  XB=8192, XS=256),
    "guard_serial_f16_w2_b1k_i2":   dict(dtype=torch.float16, W=2, grid=1,  XB=1024, XS=128),
}
PARALLEL_CASES = {
    "guard_parallel_f32_w1_b2k_i8":   dict(dtype=torch.float32, W=1, grid=56, XB=2048, XS=256),
    "guard_parallel_f32_w1_b4k_i4":   dict(dtype=torch.float32, W=1, grid=56, XB=4096, XS=256),
    "guard_parallel_f32_w4_b4k_i4":   dict(dtype=torch.float32, W=4, grid=56, XB=4096, XS=128),
    "guard_parallel_f16_w1_b2k_i2":   dict(dtype=torch.float16, W=1, grid=56, XB=2048, XS=256),
    "guard_parallel_f16_w4_b2k_i2":   dict(dtype=torch.float16, W=4, grid=56, XB=2048, XS=128),
    "guard_parallel_f16_w8_b4k_i2":   dict(dtype=torch.float16, W=8, grid=56, XB=4096, XS=128),
    "guard_parallel_i64_w4_b8k_i8":   dict(dtype=torch.int64,   W=4, grid=56, XB=8192, XS=256),
    "guard_parallel_i8_w1_b1k_i1":    dict(dtype=torch.int8,    W=1, grid=56, XB=1024, XS=256),
    "guard_parallel_f32_w8_b8k_i8":   dict(dtype=torch.float32, W=8, grid=56, XB=8192, XS=256),
    "guard_parallel_f16_w2_b1k_i2":   dict(dtype=torch.float16, W=2, grid=56, XB=1024, XS=128),
}
ALL_CASES = {**SERIAL_CASES, **PARALLEL_CASES}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True, choices=list(ALL_CASES.keys()))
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

    cfg = ALL_CASES[args.case]
    dtype, W, grid = cfg["dtype"], cfg["dtype"], cfg["grid"]
    W = args.warps or cfg["W"]
    XB, XS = cfg["XB"], cfg["XS"]
    total = grid * XB
    kw = route_kwargs(args, grid)
    kw["num_warps"] = W

    is_serial = args.case.startswith("guard_serial")
    numel = grid * XB
    inp = (torch.rand(numel) * 7).to(dtype).to("npu")

    if is_serial:
        n_out = grid * XS
        out = torch.zeros(n_out, dtype=dtype, device="npu")
        expected = inp.reshape(grid, XB // XS, XS).sum(1).to(dtype).reshape(n_out)
        fn = lambda: serial_guard[(grid,)](inp, out, numel, XB, XS, **kw)
    else:
        out = torch.zeros(numel, dtype=dtype, device="npu")
        expected = inp.clone()
        fn = lambda: parallel_guard[(grid,)](inp, out, numel, XB, XS, **kw)

    fn(); torch.npu.synchronize()
    max_abs = float((actual := out).float().sub(expected.float()).abs().max())
    tol = (2e-2, 2e-2) if dtype == torch.float16 else (1e-3, 1e-3)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=tol[0], atol=tol[1])

    if args.compile_only:
        print(json.dumps({"case": args.case, "correct": True,
                          "compile_only": True, "grid": grid,
                          "scenario": "serial" if is_serial else "pipelined",
                          "report": str(args.report)}, indent=2))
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
    kn = "serial_guard" if is_serial else "parallel_guard"
    prof = profile_kernel(fn, args.profile_dir, kn) if args.profile_dir else None
    print(json.dumps({"case": args.case,
        "elapsed_us": {"median": statistics.median(samples), "minimum": samples[0]},
        "profiler_kernel_duration_average_us":
            prof.get("average_us") if prof else None}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
