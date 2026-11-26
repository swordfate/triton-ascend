#!/usr/bin/env python3
"""Strided direct-access holdouts for the StridedShort + hasLoop formula domain.

Every kernel here performs an UNMASKED strided memory operation inside a real
loop, which is exactly the domain the closed-form strided direct completion
slots were calibrated on (rotate-loop Event slopes).  Nothing else in the
100-case matrix reaches that domain:

  * strided_compaction / strided_scatter / chunk_cumsum are masked;
  * block_ptr_strided has no owning loop.

ITERATION GEOMETRY (this revision)
----------------------------------
The calibration probe rotates through fresh memory with STEP = 8192 B, which is
larger than one access footprint, so consecutive probe iterations share nothing.
An earlier revision of this driver used a per-iteration advance smaller than the
footprint (50%-94% overlap), which makes the measured marginal cost lower than
the calibrated slope.  The kernels below now advance by at least one full
footprint per iteration, and each program owns a private, non-overlapping span:

  r1:  step = BLOCK * STRIDE                       >= span = (BLOCK-1)*STRIDE + 1
  r2:  step = ROWS * PITCH + COLS * STRIDE         >= span = (ROWS-1)*PITCH + (COLS-1)*STRIDE + 1
  per_prog = ITERS * step + span
  base     = pid * per_prog

so overlap = 1 - step/span <= 0 (i.e. zero overlap) for every case.

Slot geometry is unchanged (the per-access shape/strides are the same), so the
same calibrated slots are exercised:
  fp32 (eb=4); r1 s2 -> isb == 2*eb = 8;  r1 s16 -> isb = 64 <= 128;
  r2 s2 -> isb = 8, R=8, C=32;  r2 s16 -> isb = 64, pitch = 512 B.
ISB=256 (stride 64) is deliberately absent: it is outside the PHYS scope.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl
from triton.runtime import driver

from profile_utils import profile_kernel


@triton.jit
def strided_loop_load_kernel(x_ptr, out_ptr, ITERS: tl.constexpr, BLOCK: tl.constexpr, STRIDE: tl.constexpr,
                             ROTATE_MASK: tl.constexpr = 0, ROTATE_STEP: tl.constexpr = 0):
    pid = tl.program_id(0)
    arange = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK, ), dtype=tl.float32)
    per_prog: tl.constexpr = ITERS * BLOCK * STRIDE + (BLOCK - 1) * STRIDE + 1
    base = pid * per_prog
    for i in range(ITERS):
        if ROTATE_MASK > 0:
            # Fixed footprint: the loop rotates inside one window so the slope in
            # ITERS is a pure marginal and not a cache-footprint effect.
            acc += tl.load(x_ptr + (i & ROTATE_MASK) * ROTATE_STEP + arange * STRIDE)
        else:
            acc += tl.load(x_ptr + base + i * BLOCK * STRIDE + arange * STRIDE)
    tl.store(out_ptr + pid * BLOCK + arange, acc)


@triton.jit
def strided_loop_store_kernel(x_ptr, out_ptr, ITERS: tl.constexpr, BLOCK: tl.constexpr, STRIDE: tl.constexpr,
                              ROTATE_MASK: tl.constexpr = 0, ROTATE_STEP: tl.constexpr = 0):
    pid = tl.program_id(0)
    arange = tl.arange(0, BLOCK)
    value = tl.load(x_ptr + pid * BLOCK + arange)
    per_prog: tl.constexpr = ITERS * BLOCK * STRIDE + (BLOCK - 1) * STRIDE + 1
    base = pid * per_prog
    for i in range(ITERS):
        if ROTATE_MASK > 0:
            # Fixed footprint: the loop rotates inside one window so the slope in
            # ITERS is a pure marginal and not a cache-footprint effect.
            tl.store(out_ptr + (i & ROTATE_MASK) * ROTATE_STEP + arange * STRIDE, value)
        else:
            tl.store(out_ptr + base + i * BLOCK * STRIDE + arange * STRIDE, value)


@triton.jit
def strided_loop_load_r2_kernel(x_ptr, out_ptr, ITERS: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr,
                                PITCH: tl.constexpr, STRIDE: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, ROWS)[:, None]
    c = tl.arange(0, COLS)[None, :]
    acc = tl.zeros((ROWS, COLS), dtype=tl.float32)
    step: tl.constexpr = ROWS * PITCH + COLS * STRIDE
    per_prog: tl.constexpr = ITERS * step + (ROWS - 1) * PITCH + (COLS - 1) * STRIDE + 1
    base = pid * per_prog
    for i in range(ITERS):
        acc += tl.load(x_ptr + base + r * PITCH + i * step + c * STRIDE)
    tl.store(out_ptr + pid * ROWS * COLS + r * COLS + c, acc)


@triton.jit
def strided_loop_store_r2_kernel(x_ptr, out_ptr, ITERS: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr,
                                 PITCH: tl.constexpr, STRIDE: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, ROWS)[:, None]
    c = tl.arange(0, COLS)[None, :]
    value = tl.load(x_ptr + pid * ROWS * COLS + r * COLS + c)
    step: tl.constexpr = ROWS * PITCH + COLS * STRIDE
    per_prog: tl.constexpr = ITERS * step + (ROWS - 1) * PITCH + (COLS - 1) * STRIDE + 1
    base = pid * per_prog
    for i in range(ITERS):
        tl.store(out_ptr + base + r * PITCH + i * step + c * STRIDE, value)


# name -> (kind, spec, input elements)
CASES = {
    "strided_loop_load_r1_s2": ("load_r1", dict(BLOCK=256, STRIDE=2, ITERS=8, GRID=8), 65536),
    "strided_loop_load_r1_s16": ("load_r1", dict(BLOCK=256, STRIDE=16, ITERS=8, GRID=8), 393216),
    "strided_loop_store_r1_s2": ("store_r1", dict(BLOCK=256, STRIDE=2, ITERS=8, GRID=8), 65536),
    "strided_loop_store_r1_s16": ("store_r1", dict(BLOCK=256, STRIDE=16, ITERS=8, GRID=8), 393216),
    # r2 PITCH sits inside the calibration grid: min pitch = C*16 bytes.
    #   s2 : PITCH 128 elem = 512 B  (isb=8,  row span 63  elem <= 128  -> rows disjoint)
    #   s16: PITCH 1024 elem = 4096 B (isb=64, row span 497 elem <= 1024 -> rows disjoint)
    # PITCH=64/128 elem made r2_s16 rows overlap, which corrupts a strided STORE.
    "strided_loop_load_r2_s2": ("load_r2", dict(ROWS=8, COLS=32, PITCH=128, STRIDE=2, ITERS=8, GRID=8), 131072),
    "strided_loop_load_r2_s16": ("load_r2", dict(ROWS=8, COLS=32, PITCH=1024, STRIDE=16, ITERS=8, GRID=8), 1048576),
    "strided_loop_store_r2_s2": ("store_r2", dict(ROWS=8, COLS=32, PITCH=128, STRIDE=2, ITERS=8, GRID=8), 131072),
    "strided_loop_store_r2_s16": ("store_r2", dict(ROWS=8, COLS=32, PITCH=1024, STRIDE=16, ITERS=8, GRID=8), 1048576),
}


def route_kwargs(args: argparse.Namespace, logical_programs: int) -> dict:
    props = driver.active.utils.get_device_properties(torch.npu.current_device())
    return {
        # The strided calibration swept the launched warp count at
        # superblock_factor == 1, so a factor sweep must be able to pin the
        # per-program warp count.  Default 4 keeps the historical behaviour.
        "num_warps": args.num_warps,
        "compile_on_910_95": True,
        "compile_mode": "simd_simt" if args.route == "auto" else args.route,
        "superblock_factor": args.factor,
        "logical_program_count_hint": logical_programs,
        "physical_vector_core_count_hint": int(props["num_vectorcore"]),
        "auto_simt_scope_mode": "auto" if args.route == "auto" else "off",
        "auto_simt_scope_dump": str(args.report) if args.route == "auto" else "",
    }


def build_case(args: argparse.Namespace):
    torch.manual_seed(0)
    kind, spec, numel = CASES[args.case]
    spec = dict(spec)
    grid = args.grid if args.grid is not None else spec["GRID"]
    iters = args.iters if args.iters is not None else spec["ITERS"]
    if args.stride is not None:
        spec["STRIDE"] = args.stride
    if args.block is not None:
        spec["BLOCK"] = args.block
    if args.numel is not None:
        numel = args.numel
    if args.stride is not None and args.numel is None and grid * iters * spec.get("BLOCK", 0) * spec["STRIDE"] > numel:
        numel = grid * iters * spec["BLOCK"] * spec["STRIDE"] + (spec.get("BLOCK", 1)) * spec["STRIDE"] + 4096
        print("widened buffer to numel=%d" % numel)
    x = torch.randn(numel, dtype=torch.float32, device="npu")
    pid = torch.arange(grid, device="npu")

    if kind in ("load_r1", "store_r1"):
        block, stride = spec["BLOCK"], spec["STRIDE"]
        step = block * stride
        rstep = args.rotate_step if args.rotate_step > 0 else step
        if args.rotate > 0:
            need = (args.rotate - 1) * rstep + (block - 1) * stride + 1
            if need > numel:
                numel = need + 4096
                x = torch.randn(numel, dtype=torch.float32, device="npu")
                print("rotate buffer widened to numel=%d" % numel)
        span = (block - 1) * stride + 1
        per_prog = iters * step + span
        idx = pid[:, None] * per_prog + torch.arange(block, device="npu")[None, :] * stride
        if kind == "load_r1":
            out = torch.empty(grid * block, dtype=torch.float32, device="npu")
            acc = torch.zeros((grid, block), dtype=torch.float32, device="npu")
            for i in range(iters):
                acc = acc + x[idx + i * step]
            expected = acc.reshape(-1)
            rkw = dict(ROTATE_MASK=max(0, args.rotate - 1), ROTATE_STEP=rstep)
            launch = lambda: strided_loop_load_kernel[(grid, )](x, out, ITERS=iters, BLOCK=block, STRIDE=stride,
                                                                **rkw, **route_kwargs(args, grid))
            return ("bench_strided_loop_costmodel.py", launch, out, expected, "strided_loop_load_kernel",
                    {"kind": kind, "grid": grid, "step": step, "span": span, "per_prog": per_prog,
                     **{k: v for k, v in spec.items() if k != "GRID"}}, numel)
        out = torch.zeros(numel, dtype=torch.float32, device="npu")
        value = x[:grid * block].reshape(grid, block)
        expected = torch.zeros(numel, dtype=torch.float32, device="npu")
        for i in range(iters):
            if args.rotate > 0:
                expected[(i & (args.rotate - 1)) * rstep + torch.arange(block, device="npu") * stride] = value[0]
            else:
                expected[idx + i * step] = value
        rkw = dict(ROTATE_MASK=max(0, args.rotate - 1), ROTATE_STEP=rstep)
        launch = lambda: strided_loop_store_kernel[(grid, )](x, out, ITERS=iters, BLOCK=block, STRIDE=stride,
                                                             **rkw, **route_kwargs(args, grid))
        return ("bench_strided_loop_costmodel.py", launch, out, expected, "strided_loop_store_kernel",
                {"kind": kind, "grid": grid, "step": step, "span": span, "per_prog": per_prog,
                 **{k: v for k, v in spec.items() if k != "GRID"}}, numel)

    rows, cols, pitch, stride = spec["ROWS"], spec["COLS"], spec["PITCH"], spec["STRIDE"]
    step = rows * pitch + cols * stride
    span = (rows - 1) * pitch + (cols - 1) * stride + 1
    per_prog = iters * step + span
    r = torch.arange(rows, device="npu")[:, None]
    c = torch.arange(cols, device="npu")[None, :]
    idx = pid[:, None, None] * per_prog + r[None, :, :] * pitch + c[None, :, :] * stride

    if kind == "load_r2":
        out = torch.empty(grid * rows * cols, dtype=torch.float32, device="npu")
        acc = torch.zeros((grid, rows, cols), dtype=torch.float32, device="npu")
        for i in range(iters):
            acc = acc + x[idx + i * step]
        expected = acc.reshape(-1)
        launch = lambda: strided_loop_load_r2_kernel[(grid, )](x, out, ITERS=iters, ROWS=rows, COLS=cols,
                                                               PITCH=pitch, STRIDE=stride, **route_kwargs(args, grid))
        return ("bench_strided_loop_costmodel.py", launch, out, expected, "strided_loop_load_r2_kernel",
                {"kind": kind, "grid": grid, "step": step, "span": span, "per_prog": per_prog,
                 **{k: v for k, v in spec.items() if k != "GRID"}}, numel)

    out = torch.zeros(numel, dtype=torch.float32, device="npu")
    value = x[:grid * rows * cols].reshape(grid, rows, cols)
    expected = torch.zeros(numel, dtype=torch.float32, device="npu")
    for i in range(iters):
        expected[idx + i * step] = value
    launch = lambda: strided_loop_store_r2_kernel[(grid, )](x, out, ITERS=iters, ROWS=rows, COLS=cols,
                                                            PITCH=pitch, STRIDE=stride, **route_kwargs(args, grid))
    return ("bench_strided_loop_costmodel.py", launch, out, expected, "strided_loop_store_r2_kernel",
            {"kind": kind, "grid": grid, "step": step, "span": span, "per_prog": per_prog,
             **{k: v for k, v in spec.items() if k != "GRID"}}, numel)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--route", choices=("auto", "simd", "simt_only"), default="auto")
    parser.add_argument("--factor", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument(
        "--num-warps",
        type=int,
        default=4,
        help="logical program warp count; calibration used factor 1 and swept this",
    )
    parser.add_argument("--block", type=int, default=None, help="override BLOCK (the per-iteration element count)")
    parser.add_argument("--rotate", type=int, default=0,
                        help="rotate windows: keeps the footprint fixed so dT/dITERS is a pure marginal")
    parser.add_argument("--rotate-step", type=int, default=0)
    parser.add_argument("--stride", type=int, default=None, help="override STRIDE")
    parser.add_argument("--numel", type=int, default=None, help="override buffer element count")
    parser.add_argument("--grid", type=int, default=None,
                        help="override GRID; calibration was collected at grid=1")
    parser.add_argument("--iters", type=int, default=None,
                        help="override ITERS; sweeping it gives the per-iteration slope")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--profile-dir", type=Path)
    args = parser.parse_args()

    source, launch, actual, expected, kernel_name, metadata, numel = build_case(args)
    launch()
    torch.npu.synchronize()
    max_abs = float((actual.float() - expected.float()).abs().max())
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    if args.compile_only:
        print(json.dumps({"case": args.case, "source_pytest": source, "correct": True, "max_abs": max_abs,
                          "compile_only": True, **metadata}, indent=2))
        return

    for _ in range(args.warmup):
        launch()
    torch.npu.synchronize()
    samples = []
    for _ in range(args.repeats):
        begin = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        begin.record()
        for _ in range(args.batch):
            launch()
        end.record()
        torch.npu.synchronize()
        samples.append(float(begin.elapsed_time(end)) * 1000.0 / args.batch)
    samples.sort()
    profiler = profile_kernel(launch, args.profile_dir, kernel_name) if args.profile_dir else None
    print(
        json.dumps(
            {
                "case": args.case,
                "source_pytest": source,
                "route_requested": args.route,
                "compile_mode": "simd_simt" if args.route == "auto" else args.route,
                "factor": args.factor,
                "correct": True,
                "max_abs": max_abs,
                "elapsed_us": {"median": statistics.median(samples), "minimum": samples[0], "maximum": samples[-1],
                               "samples": samples},
                "measurement_target": "profiler.average_us",
                "report": str(args.report),
                "profiler": profiler,
                **metadata,
            }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
