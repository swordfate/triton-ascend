"""StridedWide direct-access guard benchmark.

StridedWide is *not* StridedShort: every kernel here has a rank-2 access with
exactly one unit-stride inner axis, a contiguous run of at least 32 B per row,
and a row pitch larger than the run (a gap between rows).  StridedShort instead
has an inner stride > 1 and is covered by
`bench_strided_loop_costmodel.py` / `cases/personal/strided/strided_short/`.

The 16 guard cases below are the exact kernels and shapes used by the
StridedWide closed-form model acceptance set (`rows_per_program`, `run`,
`gap`, `loops`, `grid`); do not rename the kernels or change the geometry.

The copy kernels are the same kernels used by the calibration/guard harness:
`masked_layout_copy_kernel` for a dynamically all-true row mask and
`unmasked_layout_copy_kernel` for the unmasked variant.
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
def masked_layout_copy_kernel(
    input_ptr,
    output_ptr,
    rows,
    ROWS_PER_PROGRAM: tl.constexpr,
    LOGICAL_COLS: tl.constexpr,
    VECTOR_COLS: tl.constexpr,
    STRIDE_COLS: tl.constexpr,
    LOOPS: tl.constexpr,
):
    pid = tl.program_id(0)
    row_lane = tl.arange(0, ROWS_PER_PROGRAM)[:, None]
    col = tl.arange(0, VECTOR_COLS)[None, :]
    for repeat in range(LOOPS):
        row = (pid * LOOPS + repeat) * ROWS_PER_PROGRAM + row_lane
        mask = (row < rows) & (col < LOGICAL_COLS)
        offsets = row * STRIDE_COLS + col
        value = tl.load(input_ptr + offsets, mask=mask, other=0.0)
        tl.store(output_ptr + offsets, value + 1.0, mask=mask)


@triton.jit
def unmasked_layout_copy_kernel(
    input_ptr,
    output_ptr,
    rows,
    ROWS_PER_PROGRAM: tl.constexpr,
    LOGICAL_COLS: tl.constexpr,
    VECTOR_COLS: tl.constexpr,
    STRIDE_COLS: tl.constexpr,
    LOOPS: tl.constexpr,
):
    pid = tl.program_id(0)
    row_lane = tl.arange(0, ROWS_PER_PROGRAM)[:, None]
    col = tl.arange(0, VECTOR_COLS)[None, :]
    for repeat in range(LOOPS):
        row = (pid * LOOPS + repeat) * ROWS_PER_PROGRAM + row_lane
        offsets = row * STRIDE_COLS + col
        value = tl.load(input_ptr + offsets)
        tl.store(output_ptr + offsets, value + 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="StridedWide direct-access guard cases")
    parser.add_argument("--path", choices=("masked", "unmasked"), required=True)
    parser.add_argument("--case-name", required=True)
    parser.add_argument("--rows-per-program", type=int, required=True)
    parser.add_argument("--logical-cols", type=int, required=True)
    parser.add_argument("--vector-cols", type=int, required=True)
    parser.add_argument("--stride-cols", type=int, required=True)
    parser.add_argument("--loops", type=int, required=True)
    parser.add_argument("--grid", type=int, default=56)
    parser.add_argument("--route", choices=("auto", "simd", "simt_only"), required=True)
    parser.add_argument("--factor", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--profile-dir", type=Path)
    args = parser.parse_args()

    if args.rows_per_program <= 0 or args.logical_cols <= 0 or args.vector_cols <= 0:
        parser.error("rows/logical/vector must be positive")
    if args.stride_cols <= 0 or args.loops <= 0 or args.grid <= 0:
        parser.error("stride/loops/grid must be positive")
    if args.logical_cols > args.vector_cols or args.logical_cols > args.stride_cols:
        parser.error("logical cols must not exceed vector/stride cols")
    if args.route != "auto" and args.factor * 4 > 64:
        parser.error("explicit factor * num_warps must not exceed 64")

    rows = args.grid * args.loops * args.rows_per_program
    torch.manual_seed(0)
    source = torch.randn((rows, args.stride_cols), dtype=torch.float32, device="npu")
    output = torch.full_like(source, float("nan"))

    kernel = masked_layout_copy_kernel if args.path == "masked" else unmasked_layout_copy_kernel
    kernel_name = kernel.__name__
    vector_cores = int(driver.active.utils.get_device_properties(
        torch.npu.current_device())["num_vectorcore"])
    compile_mode = "simd_simt" if args.route == "auto" else args.route

    def launch() -> None:
        kernel[(args.grid, )](
            source,
            output,
            rows,
            ROWS_PER_PROGRAM=args.rows_per_program,
            LOGICAL_COLS=args.logical_cols,
            VECTOR_COLS=args.vector_cols,
            STRIDE_COLS=args.stride_cols,
            LOOPS=args.loops,
            num_warps=4,
            compile_mode=compile_mode,
            superblock_factor=args.factor,
            logical_program_count_hint=args.grid,
            physical_vector_core_count_hint=vector_cores,
            auto_simt_scope_mode="auto" if args.route == "auto" else "off",
            auto_simt_scope_dump=str(args.report) if args.route == "auto" else "",
            multibuffer=True,
            enable_vf_fusion=True,
            vf_fusion_mode=None,
            vf_merge_level=1,
            hfusion_enable_multiple_consumer_fusion=False,
        )

    launch()
    torch.npu.synchronize()
    active = source[:, :args.logical_cols]
    expected = active + 1.0
    actual = output[:, :args.logical_cols]
    max_abs = float((actual - expected).abs().max())
    torch.testing.assert_close(actual, expected, rtol=1.0e-5, atol=1.0e-5)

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
    profiler = (profile_kernel(launch, args.profile_dir, kernel_name)
                if args.profile_dir else None)

    row_bytes = args.vector_cols * 4
    gap_bytes = (args.stride_cols - args.vector_cols) * 4
    print(json.dumps({
        "case": args.case_name,
        "path": args.path,
        "kind": "copy",
        "route_requested": args.route,
        "compile_mode": compile_mode,
        "factor": args.factor,
        "num_warps": 4,
        "correct": True,
        "max_abs": max_abs,
        "geometry": {
            "rows_per_program": args.rows_per_program,
            "logical_cols": args.logical_cols,
            "vector_cols": args.vector_cols,
            "stride_cols": args.stride_cols,
            "loops": args.loops,
            "grid": args.grid,
            "rows": rows,
            "run_bytes": row_bytes,
            "gap_bytes": gap_bytes,
            "masked": args.path == "masked",
        },
        "elapsed_us": {
            "median": statistics.median(samples),
            "minimum": samples[0],
            "maximum": samples[-1],
            "samples": samples,
        },
        "report": str(args.report) if args.report else None,
        "profiler": profiler,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
