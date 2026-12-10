#!/usr/bin/env python3
"""Compile-only IR verification of non-power-of-2 shapes in Triton-Ascend (simd / simd_simt / simt_only).
Tests:
  1. Direct non-pow2 tl.arange(0, 32) x tl.arange(0, 127) (packed stride=127 AND strided stride=128)
  2. Direct non-pow2 tl.arange(0, 31) x tl.arange(0, 127) (packed stride=127 AND strided stride=128)
  3. Direct non-pow2 make_block_ptr(block_shape=(32, 127)) and (31, 127), with & without boundary_check
  4. Direct non-pow2 + vector op (x + 1) to check MarkStrideAlign / EnableStrideAlign / HIVMAlignAllocSize
  5. Direct non-pow2 in simd_simt vs simt_only (verifying which modes accept/reject non-pow2)
  6. Power-of-2 BM=32, BN=128 with mask (rm < 32) & (rn < 127) for direct comparison!
"""
import glob
import os
import shutil
import subprocess
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl

DUMP_ROOT = Path("/home/c00946898/cal_align_probe/ir_nonpow2")
CACHE_ROOT = Path("/home/c00946898/cal_align_probe/cache_nonpow2")


@triton.jit
def k_direct_copy(X, Y, M: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, M)[:, None]
    rn = tl.arange(0, N)[None, :]
    offs = pid * (M * STRIDE) + rm * STRIDE + rn
    x = tl.load(X + offs)
    tl.store(Y + offs, x)


@triton.jit
def k_direct_add(X, Y, M: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, M)[:, None]
    rn = tl.arange(0, N)[None, :]
    offs = pid * (M * STRIDE) + rm * STRIDE + rn
    x = tl.load(X + offs)
    tl.store(Y + offs, x + 1)


@triton.jit
def k_direct_blkptr(X, Y, M: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr, USE_BC: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * (M * STRIDE)
    xp = tl.make_block_ptr(base=X + off, shape=(M, N), strides=(STRIDE, 1),
                           offsets=(0, 0), block_shape=(M, N), order=(1, 0))
    yp = tl.make_block_ptr(base=Y + off, shape=(M, N), strides=(STRIDE, 1),
                           offsets=(0, 0), block_shape=(M, N), order=(1, 0))
    if USE_BC:
        x = tl.load(xp, boundary_check=(0, 1), padding_option="zero")
        tl.store(yp, x, boundary_check=(0, 1))
    else:
        x = tl.load(xp)
        tl.store(yp, x)


def test_compile(name, fn, sig, constexprs, cm):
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
        fn.warmup(*sig, grid=(1,), compile_mode=cm, auto_simt_scope_mode="off", **constexprs)
        bc = glob.glob(str(ddir / "*" / "*.bcmlir"))
        tt = glob.glob(str(ddir / "*" / "*.ttir"))
        print(f"\n{'='*80}\n[OK] {name} (mode={cm})")
        if tt:
            print("--- TTIR load/store ---")
            for ln in Path(tt[0]).read_text().splitlines():
                if any(k in ln for k in ("make_range", "make_tensor_ptr", "tt.load", "tt.store")):
                    print("  " + ln.strip())
        if bc:
            r = subprocess.run([
                "bishengir-compile", bc[0],
                "--target=Ascend950PR_9579",
                "--enable-hfusion-compile=true",
                "--enable-hivm-compile=true",
                "--enable-triton-kernel-compile=true",
                "--bishengir-print-ir-after=hivm-flatten-ops,hivm-mark-stride-align,hivm-enable-stride-align,hivm-align-alloc-size,hivm-graph-sync-solver",
                "-o", f"/tmp/{name}.o",
            ], capture_output=True, text=True)
            t = r.stderr
            # Print each IR Dump After section concisely
            sections = t.split("// -----// IR Dump After ")
            for sec in sections[1:]:
                hdr = sec.splitlines()[0]
                print(f"--- IR Dump After {hdr} ---")
                for ln in sec.splitlines()[1:]:
                    s = ln.strip()
                    if any(k in s for k in (
                        "memref.alloc", "memref.reinterpret_cast", "memref.collapse_shape",
                        "memref.subview", "pointer_cast", "hivm.hir.load", "hivm.hir.store",
                        "hivm.hir.v", "outlined_vf", "annotation.mark", "stride_align",
                        "set_flag", "wait_flag", "scf.for", "scf.if"
                    )):
                        print("  " + s)
    except Exception as e:
        print(f"\n{'='*80}\n[REJECT/ERR] {name} (mode={cm}): {type(e).__name__}: {e}")


def main():
    torch.npu.set_device(0)
    x = torch.empty((8192,), dtype=torch.int8, device="npu")
    y = torch.empty((8192,), dtype=torch.int8, device="npu")
    sig = (x, y)
    cases = [
        ("direct_copy_32x127_s127_simd", k_direct_copy, {"M": 32, "N": 127, "STRIDE": 127}, "simd"),
        ("direct_copy_31x127_s127_simd", k_direct_copy, {"M": 31, "N": 127, "STRIDE": 127}, "simd"),
        ("direct_copy_32x127_s128_simd", k_direct_copy, {"M": 32, "N": 127, "STRIDE": 128}, "simd"),
        ("direct_copy_31x127_s128_simd", k_direct_copy, {"M": 31, "N": 127, "STRIDE": 128}, "simd"),
        ("direct_add_32x127_s127_simd",  k_direct_add,  {"M": 32, "N": 127, "STRIDE": 127}, "simd"),
        ("direct_add_31x127_s127_simd",  k_direct_add,  {"M": 31, "N": 127, "STRIDE": 127}, "simd"),
        ("direct_add_32x127_s128_simd",  k_direct_add,  {"M": 32, "N": 127, "STRIDE": 128}, "simd"),
        ("direct_blkptr_32x127_nobc",    k_direct_blkptr, {"M": 32, "N": 127, "STRIDE": 127, "USE_BC": False}, "simd"),
        ("direct_blkptr_31x127_nobc",    k_direct_blkptr, {"M": 31, "N": 127, "STRIDE": 127, "USE_BC": False}, "simd"),
        ("direct_blkptr_32x127_bc",      k_direct_blkptr, {"M": 32, "N": 127, "STRIDE": 127, "USE_BC": True}, "simd"),
        ("direct_blkptr_31x127_bc",      k_direct_blkptr, {"M": 31, "N": 127, "STRIDE": 127, "USE_BC": True}, "simd"),
        ("direct_copy_32x127_simt_only", k_direct_copy, {"M": 32, "N": 127, "STRIDE": 127}, "simt_only"),
        ("direct_copy_32x127_simd_simt", k_direct_copy, {"M": 32, "N": 127, "STRIDE": 127}, "simd_simt"),
    ]
    for name, fn, kw, cm in cases:
        test_compile(name, fn, sig, kw, cm)


if __name__ == "__main__":
    main()
