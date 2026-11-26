#!/usr/bin/env python3
"""Guard cases for the contiguous (stride==1) costmodel formulas.

9 hint==1 (grid=1) kernels, all inside the calibrated single-shot domain:

  guard_direct_1l_1kb      1 f32 1KB load + 1KB store          (load.A/store.A @1KB anchor)
  guard_direct_2l_2kb      2 f16 2KB loads + 2KB store         (load.A/store.A @2KB)
  guard_direct_3l_4kb      3 f32 4KB loads + 4KB store         (load.A/store.A @4KB)
  guard_masked_store_tail  2 f32 4KB loads + masked 4KB store  (load.A + store.B)
  guard_small_group_u4     4x64B i64 loads + sum + tiny store  (small.group.u4 + refund)
  guard_small_group_u2     2x512B f32 loads + add + 512B store (small.group.u2 + te<8)
  guard_scatter_s8         256B load + stride-8 scatter        (coexistence penalty, s8)
  guard_scatter_s32        256B load + stride-32 scatter       (coexistence penalty, s32)
  guard_gather_tail_1kb    indices -> gather -> 1KB store      (store.A chain tail + indirect)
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

SOURCE = "guard cases for contiguous_ldst single-shot formulas (this file)"


@triton.jit
def direct_1l_1kb(x_ptr, y_ptr, BLOCK: tl.constexpr):
    off = tl.arange(0, BLOCK)
    v = tl.load(x_ptr + off)
    tl.store(y_ptr + off, v + 1.0)


@triton.jit
def direct_2l_2kb(x_ptr, y_ptr, o_ptr, BLOCK: tl.constexpr):
    off = tl.arange(0, BLOCK)
    a = tl.load(x_ptr + off)
    b = tl.load(y_ptr + off)
    tl.store(o_ptr + off, a + b)


@triton.jit
def direct_3l_4kb(x_ptr, y_ptr, z_ptr, o_ptr, BLOCK: tl.constexpr):
    off = tl.arange(0, BLOCK)
    a = tl.load(x_ptr + off)
    b = tl.load(y_ptr + off)
    c = tl.load(z_ptr + off)
    tl.store(o_ptr + off, a + b + c)


@triton.jit
def masked_store_tail(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    off = tl.arange(0, BLOCK)
    m = off < n
    a = tl.load(x_ptr + off, mask=m, other=0.0)
    b = tl.load(y_ptr + off, mask=m, other=0.0)
    tl.store(o_ptr + off, a * 2.0 + b, mask=m)


@triton.jit
def small_group_u4(i0, i1, i2, i3, o_ptr):
    a = tl.load(i0 + tl.arange(0, 8))
    b = tl.load(i1 + tl.arange(0, 8))
    c = tl.load(i2 + tl.arange(0, 8))
    d = tl.load(i3 + tl.arange(0, 8))
    tl.store(o_ptr + tl.arange(0, 8), a + b + c + d)


@triton.jit
def small_group_u2(x_ptr, y_ptr, o_ptr, BLOCK: tl.constexpr):
    off = tl.arange(0, BLOCK)
    a = tl.load(x_ptr + off)
    b = tl.load(y_ptr + off)
    tl.store(o_ptr + off, a + b)


@triton.jit
def scatter_stride(v_ptr, o_ptr, numel, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off < numel
    v = tl.load(v_ptr + off, mask=m, other=0.0)
    tl.store(o_ptr + off * STRIDE, v, mask=m)


@triton.jit
def gather_tail(src, indices, o_ptr, D: tl.constexpr, N: tl.constexpr):
    row = tl.arange(0, N)
    idx = tl.load(indices + row)
    v = tl.load(src + idx[:, None] * D + tl.arange(0, D)[None, :])
    tl.store(o_ptr + row[:, None] * D + tl.arange(0, D)[None, :], v)


@triton.jit(do_not_specialize=["iters"])
def ser_load_loop(src, o_ptr, iters, BLOCK: tl.constexpr, MASK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), src.dtype.element_ty)
    for step in range(iters):
        acc += tl.load(src + (step & MASK) * BLOCK + lane)
    tl.store(o_ptr + lane, acc)


@triton.jit(do_not_specialize=["iters"])
def bw_load_store_loop(src, dst, iters, BLOCK: tl.constexpr, MASK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    for step in range(iters):
        v = tl.load(src + (step & MASK) * BLOCK + lane)
        tl.store(dst + (step & 7) * BLOCK + lane, v)


def route_kwargs(args: argparse.Namespace) -> dict:
    vector_cores = int(driver.active.utils.get_device_properties(
        torch.npu.current_device())["num_vectorcore"])
    return {
        "num_warps": 4,
        "compile_on_910_95": True,
        "compile_mode": "simd_simt" if args.route == "auto" else args.route,
        "superblock_factor": args.factor,
        "logical_program_count_hint": 1,
        "physical_vector_core_count_hint": vector_cores,
        "auto_simt_scope_mode": "auto" if args.route == "auto" else "off",
        "auto_simt_scope_dump": str(args.report) if args.route == "auto" else "",
    }


def build_case(args):
    case = args.case
    if case == "guard_direct_1l_1kb":
        x = torch.rand(256, device="npu")
        y = torch.zeros(256, device="npu")
        return (lambda: direct_1l_1kb[(1,)](x, y, BLOCK=256, **route_kwargs(args))), \
            y, x + 1.0, "direct_1l_1kb", {"grid": 1, "bytes": 1024}
    if case == "guard_direct_2l_2kb":
        x = torch.rand(1024, dtype=torch.float16, device="npu")
        y = torch.rand(1024, dtype=torch.float16, device="npu")
        o = torch.zeros(1024, dtype=torch.float16, device="npu")
        return (lambda: direct_2l_2kb[(1,)](x, y, o, BLOCK=1024, **route_kwargs(args))), \
            o, x + y, "direct_2l_2kb", {"grid": 1, "bytes": 2048}
    if case == "guard_direct_3l_4kb":
        x = torch.rand(1024, device="npu")
        y = torch.rand(1024, device="npu")
        z = torch.rand(1024, device="npu")
        o = torch.zeros(1024, device="npu")
        return (lambda: direct_3l_4kb[(1,)](x, y, z, o, BLOCK=1024, **route_kwargs(args))), \
            o, x + y + z, "direct_3l_4kb", {"grid": 1, "bytes": 4096}
    if case == "guard_masked_store_tail":
        x = torch.rand(1024, device="npu")
        y = torch.rand(1024, device="npu")
        o = torch.zeros(1024, device="npu")
        return (lambda: masked_store_tail[(1,)](x, y, o, 1024, BLOCK=1024,
                                                **route_kwargs(args))), \
            o, x * 2.0 + y, "masked_store_tail", {"grid": 1, "bytes": 4096,
                                                  "masked": True}
    if case == "guard_small_group_u4":
        i0 = torch.ones(8, dtype=torch.int64, device="npu")
        i1 = torch.full((8,), 2, dtype=torch.int64, device="npu")
        i2 = torch.full((8,), 3, dtype=torch.int64, device="npu")
        i3 = torch.full((8,), 4, dtype=torch.int64, device="npu")
        o = torch.zeros(8, dtype=torch.int64, device="npu")
        return (lambda: small_group_u4[(1,)](i0, i1, i2, i3, o,
                                             **route_kwargs(args))), \
            o, i0 + i1 + i2 + i3, "small_group_u4", {"grid": 1, "loads": 4,
                                                     "bytes_each": 64}
    if case == "guard_small_group_u2":
        x = torch.rand(128, device="npu")
        y = torch.rand(128, device="npu")
        o = torch.zeros(128, device="npu")
        return (lambda: small_group_u2[(1,)](x, y, o, BLOCK=128,
                                             **route_kwargs(args))), \
            o, x + y, "small_group_u2", {"grid": 1, "loads": 2,
                                         "bytes_each": 512}
    if case in ("guard_scatter_s8", "guard_scatter_s32"):
        stride = 8 if case.endswith("s8") else 32
        numel = 256
        v = torch.rand(numel, device="npu")
        o = torch.zeros(numel * stride, device="npu")
        expected = torch.zeros_like(o)
        expected[::stride] = v
        return (lambda: scatter_stride[(1,)](v, o, numel, STRIDE=stride,
                                             BLOCK=numel,
                                             **route_kwargs(args))), \
            o, expected, "scatter_stride", {"grid": 1, "stride": stride,
                                                  "bytes": 1024}
    if case == "guard_gather_tail_1kb":
        src = torch.rand(16, 16, device="npu")
        indices = torch.tensor([3, 10, 0, 15, 7, 12, 14, 1, 9, 14, 2, 8, 5, 12,
                                6, 11], dtype=torch.int64, device="npu")
        o = torch.zeros(16, 16, device="npu")
        expected = src[indices]
        return (lambda: gather_tail[(1,)](src, indices, o, D=16, N=16,
                                          **route_kwargs(args))), \
            o, expected, "gather_tail", {"grid": 1, "bytes": 1024}
    if case in ("guard_ser_f32_w1_4kb", "guard_ser_f16_w4_2kb"):
        w = 1 if case.endswith("w1_4kb") else 4
        eb = 4 if w == 1 else 2
        iters, mask = 16, 15
        block = 256 * w
        src = (torch.rand(iters * block) * 7).to(
            torch.float32 if w == 1 else torch.float16).to("npu")
        o = torch.zeros(block, dtype=src.dtype, device="npu")
        expected = src[:iters * block].reshape(iters, block).sum(0).to(src.dtype)
        kw = dict(compile_mode="simd_simt", num_warps=w, superblock_factor=1,
                  logical_program_count_hint=1,
                  physical_vector_core_count_hint=56,
                  auto_simt_scope_mode="auto")
        return (lambda: ser_load_loop[(1,)](src, o, iters, block, mask, **kw)), \
            o, expected, "ser_load_loop", \
            {"grid": 1, "iters": iters, "W": w, "bytes": block * eb,
             "scenario": "serial"}
    if case in ("guard_bw_f32_w1_4kb", "guard_bw_f32_w4_2kb",
                "guard_bw_f16_w8_4kb"):
        if case.endswith("w1_4kb"):
            w, eb, block = 1, 4, 256
        elif case.endswith("w4_2kb"):
            w, eb, block = 4, 4, 128
        else:
            w, eb, block = 8, 2, 256
        iters, mask = 16, 15
        src = (torch.rand(iters * block) * 7).to(
            torch.float32 if eb == 4 else torch.float16).to("npu")
        dst = torch.zeros(8 * block, dtype=src.dtype, device="npu")
        expected = src[8 * block: 16 * block].clone()
        kw = dict(compile_mode="simd_simt", num_warps=w, superblock_factor=1,
                  logical_program_count_hint=1,
                  physical_vector_core_count_hint=56,
                  auto_simt_scope_mode="auto")
        return (lambda: bw_load_store_loop[(1,)](src, dst, iters, block, mask,
                                                 **kw)), \
            dst, expected, "bw_load_store_loop", {"grid": 1, "iters": iters, "W": w,
                                            "bytes": block * eb,
                                            "scenario": "pipelined"}
    raise AssertionError("unknown case %s" % case)


def _ext_cases():
    return (
        "guard_direct_1l_512b_f32", "guard_direct_1l_256b_f16",
        "guard_direct_1l_8kb_f32", "guard_direct_1l_4kb_i64",
        "guard_direct_1l_2kb_f16", "guard_direct_1l_16kb_f16",
        "guard_direct_2l_1kb_f32", "guard_masked_2l_2kb_f16",
        "guard_masked_1l_1kb_f16", "guard_small_group_u3_f16",
        "guard_small_group_u8_f32", "guard_small_group_u2_i64",
        "guard_scatter_s16_w4", "guard_simt_direct_4kb",
        "guard_simt_direct_1kb", "guard_direct_3l_2kb_f16",
    )


def build_ext_case(args):
    case = args.case
    kw = route_kwargs(args)

    def _mk(launch, actual, expected, name, meta):
        return (launch, actual, expected, name, meta)

    dt_f32 = torch.float32
    dt_f16 = torch.float16
    dt_i64 = torch.int64
    dt_i8 = torch.int8

    if case == "guard_direct_1l_512b_f32":
        x = torch.rand(128, dtype=dt_f32, device="npu")
        o = torch.zeros(128, dtype=dt_f32, device="npu")
        return _mk(lambda: direct_1l_1kb[(1,)](x, o, BLOCK=128, **kw),
                   o, x + 1.0, "direct_1l_1kb", {"grid": 1, "bytes": 512, "te": 4})
    if case == "guard_direct_1l_256b_f16":
        x = torch.rand(128, dtype=dt_f16, device="npu")
        o = torch.zeros(128, dtype=dt_f16, device="npu")
        return _mk(lambda: direct_1l_1kb[(1,)](x, o, BLOCK=128, **kw),
                   o, x + 1.0, "direct_1l_1kb", {"grid": 1, "bytes": 256, "te": 4})
    if case == "guard_direct_1l_8kb_f32":
        x = torch.rand(2048, dtype=dt_f32, device="npu")
        o = torch.zeros(2048, dtype=dt_f32, device="npu")
        return _mk(lambda: direct_1l_1kb[(1,)](x, o, BLOCK=2048, **kw),
                   o, x + 1.0, "direct_1l_1kb", {"grid": 1, "bytes": 8192, "te": 64})
    if case == "guard_direct_1l_4kb_i64":
        x = torch.full((512,), 3, dtype=dt_i64, device="npu")
        o = torch.zeros(512, dtype=dt_i64, device="npu")
        return _mk(lambda: direct_1l_1kb[(1,)](x, o, BLOCK=512, **kw),
                   o, x + 1, "direct_1l_1kb", {"grid": 1, "bytes": 4096, "te": 32})
    if case == "guard_direct_1l_2kb_f16":
        x = torch.rand(1024, dtype=dt_f16, device="npu")
        o = torch.zeros(1024, dtype=dt_f16, device="npu")
        return _mk(lambda: direct_1l_1kb[(1,)](x, o, BLOCK=1024, **kw),
                   o, x + 1.0, "direct_1l_1kb", {"grid": 1, "bytes": 2048, "te": 32})
    if case == "guard_direct_1l_16kb_f16":
        x = torch.rand(8192, dtype=dt_f16, device="npu")
        o = torch.zeros(8192, dtype=dt_f16, device="npu")
        return _mk(lambda: direct_1l_1kb[(1,)](x, o, BLOCK=8192, **kw),
                   o, x + 1.0, "direct_1l_1kb", {"grid": 1, "bytes": 16384, "te": 256})
    if case == "guard_direct_2l_1kb_f32":
        x = torch.rand(256, dtype=dt_f32, device="npu")
        y = torch.rand(256, dtype=dt_f32, device="npu")
        o = torch.zeros(256, dtype=dt_f32, device="npu")
        return _mk(lambda: direct_2l_2kb[(1,)](x, y, o, BLOCK=256, **kw),
                   o, x + y, "direct_2l_2kb", {"grid": 1, "bytes": 1024, "te": 8})
    if case == "guard_masked_2l_2kb_f16":
        x = torch.rand(1024, dtype=dt_f16, device="npu")
        y = torch.rand(1024, dtype=dt_f16, device="npu")
        o = torch.zeros(1024, dtype=dt_f16, device="npu")
        return _mk(lambda: masked_store_tail[(1,)](x, y, o, 1024, BLOCK=1024, **kw),
                   o, x * 2.0 + y, "masked_store_tail", {"grid": 1, "bytes": 4096, "masked": True})
    if case == "guard_masked_1l_1kb_f16":
        x = torch.rand(256, dtype=dt_f16, device="npu")
        o = torch.zeros(256, dtype=dt_f16, device="npu")
        return _mk(lambda: masked_store_tail[(1,)](x, x, o, 256, BLOCK=256, **kw),
                   o, x * 3.0, "masked_store_tail", {"grid": 1, "bytes": 1024, "masked": True})
    if case == "guard_small_group_u3_f16":
        i0 = torch.ones(64, dtype=dt_f16, device="npu")
        i1 = torch.full((64,), 2, dtype=dt_f16, device="npu")
        i2 = torch.full((64,), 3, dtype=dt_f16, device="npu")
        o = torch.zeros(64, dtype=dt_f16, device="npu")
        return _mk(lambda: direct_3l_4kb[(1,)](i0, i1, i2, o, BLOCK=64, **kw),
                   o, i0 + i1 + i2, "direct_3l_4kb", {"grid": 1, "loads": 3, "bytes_each": 128})
    if case == "guard_small_group_u8_f32":
        src = torch.rand(8, 64, dtype=dt_f32, device="npu")
        o = torch.zeros(64, dtype=dt_f32, device="npu")
        expected = src.sum(0)
        return _mk(lambda: ser_load_loop[(1,)](src.reshape(-1), o, 8, 64, 7, **kw),
                   o, expected, "ser_load_loop", {"grid": 1, "loads": 8, "bytes_each": 256})
    if case == "guard_small_group_u2_i64":
        i0 = torch.full((8,), 3, dtype=dt_i64, device="npu")
        i1 = torch.full((8,), 5, dtype=dt_i64, device="npu")
        o = torch.zeros(8, dtype=dt_i64, device="npu")
        return _mk(lambda: small_group_u2[(1,)](i0, i1, o, BLOCK=8, **kw),
                   o, i0 + i1, "small_group_u2", {"grid": 1, "loads": 2, "bytes_each": 64})
    if case == "guard_scatter_s16_w4":
        numel = 256
        v = torch.rand(numel, device="npu")
        o = torch.zeros(numel * 16, device="npu")
        expected = torch.zeros_like(o)
        expected[::16] = v
        kw4 = dict(kw); kw4["num_warps"] = 4
        return _mk(lambda: scatter_stride[(1,)](v, o, numel, STRIDE=16, BLOCK=numel, **kw4),
                   o, expected, "scatter_stride", {"grid": 1, "stride": 16, "W": 4})
    if case == "guard_simt_direct_4kb":
        x = torch.rand(1024, dtype=dt_f32, device="npu")
        o = torch.zeros(1024, dtype=dt_f32, device="npu")
        kws = dict(kw); kws["compile_mode"] = "simt_only"
        return _mk(lambda: direct_1l_1kb[(1,)](x, o, BLOCK=1024, **kws),
                   o, x + 1.0, "direct_1l_1kb", {"grid": 1, "route": "simt", "bytes": 4096})
    if case == "guard_simt_direct_1kb":
        x = torch.rand(256, dtype=dt_f32, device="npu")
        o = torch.zeros(256, dtype=dt_f32, device="npu")
        kws = dict(kw); kws["compile_mode"] = "simt_only"
        return _mk(lambda: direct_1l_1kb[(1,)](x, o, BLOCK=256, **kws),
                   o, x + 1.0, "direct_1l_1kb", {"grid": 1, "route": "simt", "bytes": 1024})
    if case == "guard_direct_3l_2kb_f16":
        x = torch.rand(512, dtype=dt_f16, device="npu")
        y = torch.rand(512, dtype=dt_f16, device="npu")
        z = torch.rand(512, dtype=dt_f16, device="npu")
        o = torch.zeros(512, dtype=dt_f16, device="npu")
        return _mk(lambda: direct_3l_4kb[(1,)](x, y, z, o, BLOCK=512, **kw),
                   o, x + y + z, "direct_3l_4kb", {"grid": 1, "bytes": 3072, "te": 16})
    raise AssertionError("unknown ext case %s" % case)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=(
        "guard_direct_1l_1kb", "guard_direct_2l_2kb", "guard_direct_3l_4kb",
        "guard_masked_store_tail", "guard_small_group_u4", "guard_small_group_u2",
        "guard_scatter_s8", "guard_scatter_s32", "guard_gather_tail_1kb",
        "guard_ser_f32_w1_4kb", "guard_ser_f16_w4_2kb",
        "guard_bw_f32_w1_4kb", "guard_bw_f32_w4_2kb", "guard_bw_f16_w8_4kb",
        "guard_direct_1l_512b_f32", "guard_direct_1l_256b_f16",
        "guard_direct_1l_8kb_f32", "guard_direct_1l_4kb_i64",
        "guard_direct_1l_2kb_f16", "guard_direct_1l_16kb_f16",
        "guard_direct_2l_1kb_f32", "guard_masked_2l_2kb_f16",
        "guard_masked_1l_1kb_f16", "guard_small_group_u3_f16",
        "guard_small_group_u8_f32", "guard_small_group_u2_i64",
        "guard_scatter_s16_w4", "guard_simt_direct_4kb",
        "guard_simt_direct_1kb", "guard_direct_3l_2kb_f16"))
    parser.add_argument("--route", choices=("auto", "simd", "simt_only"),
                        default="auto")
    parser.add_argument("--factor", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--profile-dir", type=Path)
    args = parser.parse_args()

    launch, actual, expected, kernel_name, metadata = (
        build_case(args) if args.case.startswith("guard_") and not any(
            args.case == c for c in _ext_cases()) else build_ext_case(args))
    launch()
    torch.npu.synchronize()
    max_abs = float((actual - expected).abs().max())
    tol = (2e-2, 2e-2) if actual.dtype == torch.float16 else (1e-3, 1e-3)
    torch.testing.assert_close(actual, expected, rtol=tol[0], atol=tol[1])
    if args.compile_only:
        print(json.dumps({"case": args.case, "source": SOURCE, "correct": True,
                          "max_abs": max_abs, "compile_only": True,
                          "report": str(args.report), **metadata},
                         indent=2, sort_keys=True))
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
    profiler = (profile_kernel(launch, args.profile_dir, kernel_name)
                if args.profile_dir else None)
    print(json.dumps({
        "case": args.case, "source": SOURCE, "correct": True, "max_abs": max_abs,
        "timing_batch": args.batch,
        "elapsed_us": {"median": statistics.median(samples),
                       "minimum": samples[0]},
        "profiler_kernel_duration_average_us":
            profiler.get("kernel_duration_average_us") if profiler else None,
        **metadata}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
