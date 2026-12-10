#!/usr/bin/env python3
"""Dump lowered IR (TTIR, ttadapter, HIVM, CCE) for non-32B-aligned load/store cases."""
import os
import shutil
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl

DUMP_ROOT = Path("/home/c00946898/cal_align_probe/ir_dumps")
CACHE_ROOT = Path("/home/c00946898/cal_align_probe/triton_cache")


# 1D kernels
@triton.jit
def k1d_copy_nomask(X, Y, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + offs, tl.load(X + offs))


@triton.jit
def k1d_copy_baseoff(X, Y, OFF: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK) + OFF
    tl.store(Y + offs, tl.load(X + offs))


@triton.jit
def k1d_copy_statmask(X, Y, N: tl.constexpr, BLOCK: tl.constexpr, USE_OTHER: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    offs = pid * BLOCK + lane
    m = lane < N
    if USE_OTHER:
        x = tl.load(X + offs, mask=m, other=0)
    else:
        x = tl.load(X + offs, mask=m)
    tl.store(Y + offs, x, mask=m)


@triton.jit
def k1d_copy_dynmask(X, Y, N, BLOCK: tl.constexpr, USE_OTHER: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    offs = pid * BLOCK + lane
    m = lane < N
    if USE_OTHER:
        x = tl.load(X + offs, mask=m, other=0)
    else:
        x = tl.load(X + offs, mask=m)
    tl.store(Y + offs, x, mask=m)


# 2D pointer-mask kernels (testing colleague's [32,127] vs [31,127] claim)
@triton.jit
def k2d_copy_stat(X, Y, M: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, USE_OTHER: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)[:, None]
    rn = tl.arange(0, BN)[None, :]
    offs = pid * (M * STRIDE) + rm * STRIDE + rn
    m = (rm < M) & (rn < N)
    if USE_OTHER:
        x = tl.load(X + offs, mask=m, other=0)
    else:
        x = tl.load(X + offs, mask=m)
    tl.store(Y + offs, x, mask=m)


@triton.jit
def k2d_copy_dyn(X, Y, M, N, STRIDE, BM: tl.constexpr, BN: tl.constexpr, USE_OTHER: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)[:, None]
    rn = tl.arange(0, BN)[None, :]
    offs = pid * (M * STRIDE) + rm * STRIDE + rn
    m = (rm < M) & (rn < N)
    if USE_OTHER:
        x = tl.load(X + offs, mask=m, other=0)
    else:
        x = tl.load(X + offs, mask=m)
    tl.store(Y + offs, x, mask=m)


# 2D make_block_ptr kernel
@triton.jit
def k2d_blockptr_copy(X, Y, M, N, STRIDE, BM: tl.constexpr, BN: tl.constexpr,
                      ZERO_PAD: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * (M * STRIDE)
    x_ptr = tl.make_block_ptr(
        base=X + base,
        shape=(M, N),
        strides=(STRIDE, 1),
        offsets=(0, 0),
        block_shape=(BM, BN),
        order=(1, 0),
    )
    y_ptr = tl.make_block_ptr(
        base=Y + base,
        shape=(M, N),
        strides=(STRIDE, 1),
        offsets=(0, 0),
        block_shape=(BM, BN),
        order=(1, 0),
    )
    if ZERO_PAD:
        x = tl.load(x_ptr, boundary_check=(0, 1), padding_option="zero")
    else:
        x = tl.load(x_ptr, boundary_check=(0, 1))
    tl.store(y_ptr, x, boundary_check=(0, 1))


# 2D make_block_ptr with constexpr M, N, STRIDE
@triton.jit
def k2d_blockptr_stat(X, Y, M: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr,
                      BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * (M * STRIDE)
    x_ptr = tl.make_block_ptr(
        base=X + base,
        shape=(M, N),
        strides=(STRIDE, 1),
        offsets=(0, 0),
        block_shape=(BM, BN),
        order=(1, 0),
    )
    y_ptr = tl.make_block_ptr(
        base=Y + base,
        shape=(M, N),
        strides=(STRIDE, 1),
        offsets=(0, 0),
        block_shape=(BM, BN),
        order=(1, 0),
    )
    x = tl.load(x_ptr, boundary_check=(0, 1), padding_option="zero")
    tl.store(y_ptr, x, boundary_check=(0, 1))


# Load-only (accumulated) and Store-only 2D
@triton.jit
def k2d_load_only_stat(X, OUT, M: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr,
                       BM: tl.constexpr, BN: tl.constexpr, USE_OTHER: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)[:, None]
    rn = tl.arange(0, BN)[None, :]
    offs = pid * (M * STRIDE) + rm * STRIDE + rn
    m = (rm < M) & (rn < N)
    if USE_OTHER:
        x = tl.load(X + offs, mask=m, other=0)
    else:
        x = tl.load(X + offs, mask=m)
    s = tl.sum(x.to(tl.int32))
    tl.store(OUT + pid, s)


@triton.jit
def k2d_store_only_stat(Y, M: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)[:, None]
    rn = tl.arange(0, BN)[None, :]
    offs = pid * (M * STRIDE) + rm * STRIDE + rn
    m = (rm < M) & (rn < N)
    v = tl.full((BM, BN), 7, dtype=tl.int8)
    tl.store(Y + offs, v, mask=m)


def compile_and_dump(name, fn):
    ddir = DUMP_ROOT / name
    cdir = CACHE_ROOT / name
    for d in (ddir, cdir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_KERNEL_DUMP"] = "1"
    os.environ["TRITON_DUMP_DIR"] = str(ddir)
    os.environ["TRITON_CACHE_DIR"] = str(cdir)
    try:
        fn()
        torch.npu.synchronize()
        files = sorted([str(p.relative_to(ddir)) for p in ddir.rglob("*") if p.is_file()])
        print(f"[OK] {name}: {len(files)} files -> {files[:8]}")
    except Exception as e:
        print(f"[ERR] {name}: {type(e).__name__}: {e}")


def main():
    torch.npu.set_device(0)
    x = torch.randint(-50, 50, (65536,), dtype=torch.int8, device="npu")
    y = torch.zeros_like(x)
    out = torch.zeros((64,), dtype=torch.int32, device="npu")

    simd_kw = dict(compile_mode="simd", auto_simt_scope_mode="off")
    simt_kw = dict(compile_mode="simt_only", auto_simt_scope_mode="off")

    cases = [
        ("simd_1d_nomask_4096", lambda: k1d_copy_nomask[(1,)](x, y, BLOCK=4096, **simd_kw)),
        ("simd_1d_off1_4096", lambda: k1d_copy_baseoff[(1,)](x, y, OFF=1, BLOCK=4096, **simd_kw)),
        ("simd_1d_stat_4064_other0", lambda: k1d_copy_statmask[(1,)](x, y, N=4064, BLOCK=4096, USE_OTHER=True, **simd_kw)),
        ("simd_1d_stat_4064_noother", lambda: k1d_copy_statmask[(1,)](x, y, N=4064, BLOCK=4096, USE_OTHER=False, **simd_kw)),
        ("simd_1d_stat_3937_other0", lambda: k1d_copy_statmask[(1,)](x, y, N=3937, BLOCK=4096, USE_OTHER=True, **simd_kw)),
        ("simd_1d_stat_3937_noother", lambda: k1d_copy_statmask[(1,)](x, y, N=3937, BLOCK=4096, USE_OTHER=False, **simd_kw)),
        ("simd_1d_dyn_3937_other0", lambda: k1d_copy_dynmask[(1,)](x, y, 3937, BLOCK=4096, USE_OTHER=True, **simd_kw)),
        ("simd_2d_stat_32x128_s128", lambda: k2d_copy_stat[(1,)](x, y, M=32, N=128, STRIDE=128, BM=32, BN=128, USE_OTHER=True, **simd_kw)),
        ("simd_2d_stat_32x127_s127_other0", lambda: k2d_copy_stat[(1,)](x, y, M=32, N=127, STRIDE=127, BM=32, BN=128, USE_OTHER=True, **simd_kw)),
        ("simd_2d_stat_32x127_s127_noother", lambda: k2d_copy_stat[(1,)](x, y, M=32, N=127, STRIDE=127, BM=32, BN=128, USE_OTHER=False, **simd_kw)),
        ("simd_2d_stat_31x127_s127_other0", lambda: k2d_copy_stat[(1,)](x, y, M=31, N=127, STRIDE=127, BM=32, BN=128, USE_OTHER=True, **simd_kw)),
        ("simd_2d_stat_31x128_s128_other0", lambda: k2d_copy_stat[(1,)](x, y, M=31, N=128, STRIDE=128, BM=32, BN=128, USE_OTHER=True, **simd_kw)),
        ("simd_2d_dyn_32x127_s127_other0", lambda: k2d_copy_dyn[(1,)](x, y, 32, 127, 127, BM=32, BN=128, USE_OTHER=True, **simd_kw)),
        ("simd_2d_blkptr_stat_32x127_s127", lambda: k2d_blockptr_stat[(1,)](x, y, M=32, N=127, STRIDE=127, BM=32, BN=128, **simd_kw)),
        ("simd_2d_blkptr_stat_31x127_s127", lambda: k2d_blockptr_stat[(1,)](x, y, M=31, N=127, STRIDE=127, BM=32, BN=128, **simd_kw)),
        ("simd_2d_blkptr_dyn_32x127_s127", lambda: k2d_blockptr_copy[(1,)](x, y, 32, 127, 127, BM=32, BN=128, ZERO_PAD=True, **simd_kw)),
        ("simd_2d_loadonly_32x127", lambda: k2d_load_only_stat[(1,)](x, out, M=32, N=127, STRIDE=127, BM=32, BN=128, USE_OTHER=True, **simd_kw)),
        ("simd_2d_loadonly_31x127", lambda: k2d_load_only_stat[(1,)](x, out, M=31, N=127, STRIDE=127, BM=32, BN=128, USE_OTHER=True, **simd_kw)),
        ("simd_2d_storeonly_32x127", lambda: k2d_store_only_stat[(1,)](y, M=32, N=127, STRIDE=127, BM=32, BN=128, **simd_kw)),
        ("simd_2d_storeonly_31x127", lambda: k2d_store_only_stat[(1,)](y, M=31, N=127, STRIDE=127, BM=32, BN=128, **simd_kw)),
        ("simt_1d_nomask_4096", lambda: k1d_copy_nomask[(1,)](x, y, BLOCK=4096, **simt_kw)),
        ("simt_1d_off1_4096", lambda: k1d_copy_baseoff[(1,)](x, y, OFF=1, BLOCK=4096, **simt_kw)),
        ("simt_1d_stat_3937_other0", lambda: k1d_copy_statmask[(1,)](x, y, N=3937, BLOCK=4096, USE_OTHER=True, **simt_kw)),
        ("simt_2d_stat_32x127_s127_other0", lambda: k2d_copy_stat[(1,)](x, y, M=32, N=127, STRIDE=127, BM=32, BN=128, USE_OTHER=True, **simt_kw)),
        ("simt_2d_stat_31x127_s127_other0", lambda: k2d_copy_stat[(1,)](x, y, M=31, N=127, STRIDE=127, BM=32, BN=128, USE_OTHER=True, **simt_kw)),
    ]
    for name, fn in cases:
        compile_and_dump(name, fn)


if __name__ == "__main__":
    main()
