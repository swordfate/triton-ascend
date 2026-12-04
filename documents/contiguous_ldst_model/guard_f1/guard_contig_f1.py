"""F=1 连续访存模型全覆盖守护样例集（Guard Suite）。

目标：
  构建 29 个以连续 load/store 占主导的真实生产形态 Triton kernel（零 SYS_CNT 内联汇编，
  保持 AutoBlockify=True 与正常编译器行为），完整覆盖 F=1 四层模型能表达的所有配置域：
    - 直线单条/多条：copy_1d (4K/16K/64K, g=1/56/112)、add4 (4L+1S)、split2_diff vs split2_same、
      fill_1d (纯写)、indep_rw_loop (独立读写重叠)
    - Mask / Dtype / 2D-c2：dyn_mask_100、stat_mask_50、fp16、int8、2D runtime-stride (c2)
    - 循环域 (k=16/32，循环体占整核耗时 >85%)：carry (4K/16K/64K 含 SIMD 32KB/64KB 双缓冲断崖)、
      store_dep (16K/64K, g=56/112)、store_only (L2写缓冲 vs HBM)、red_max (打断双缓冲)、
      dyn_mask_100 vs dyn_mask_50、multi_ld4、loop_2d_c2、grid_stride、L2-hot 复用
    - 覆盖全部 warp 档位 W ∈ {1, 2, 4, 8, 16, 32, 64} 与多核波次 g ∈ {1, 56, 112}

三种运行模式：
  1. --mode predict : 纯编译（不占 NPU 算力），对每个样例分别产出：
       (a) 基线 costmodel（compile_mode="simd_simt", auto_simt_scope_mode="auto"）在 route.json 中
           给出的 SIMD / SIMT(F=1) 预测耗时及自动选路结果；
       (b) 新拟合 F=1 连续访存模型（fitted_f1_model.json）在 SIMD 与各 SIMT(F=1, W) 路线下的预测耗时。
  2. --mode measure : 在空闲健康卡上运行金丝雀检查，并用 torch_npu.profiler 实测整核真实耗时
       （手动设置 compile_mode="simd" 及 compile_mode="simt_only", superblock_factor=1, num_warps=W），
       冷态用例全程使用 1GB 轮转缓冲防止跨 repeat 误热 L2，热态用例使用热片确保驻留 L2。
  3. --mode compare : 合并 predict 与 measure 产物，生成完整误差与选路准确率对比报告（MD + CSV）。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import statistics
import sys
import tempfile
import time
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _cand in (
    _HERE.parent / "calibration_f1",
    _HERE.parent / "experiments" / "common",
    _HERE.parent / "common",
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from fit_f1_model import ContigF1CostModel  # noqa: E402

# ---------------------------------------------------------------------------
# 延迟导入 torch / triton（--mode compare 可纯 Python 离线执行）
# ---------------------------------------------------------------------------
torch = None
torch_npu = None
triton = None
tl = None
H = None
cal_common = None


def _ensure_npu_imports():
    global torch, torch_npu, triton, tl, H, cal_common
    if torch is not None:
        return
    import torch as _torch
    import torch_npu as _torch_npu  # noqa: F401
    import triton as _triton
    import triton.language as _tl
    import ldst_common as _H
    import cal_common as _cc

    torch = _torch
    torch_npu = _torch_npu
    triton = _triton
    tl = _tl
    H = _H
    cal_common = _cc
    _define_kernels()


# ---------------------------------------------------------------------------
# 生产形态 Triton Kernels（无 SYS_CNT 内联汇编，AutoBlockify=True 完整保留）
# ---------------------------------------------------------------------------
KERNELS = {}


def _define_kernels():
    if KERNELS:
        return

    @triton.jit
    def k_empty(OUT):
        pid = tl.program_id(0)
        # 每个核独占一条 128B cache line（32 个 fp32），避免 56 核写同一条 line 触发 false sharing
        tl.store(OUT + pid * 32, 1.0)

    @triton.jit
    def k_copy_1d(X, Y, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + offs)
        tl.store(Y + offs, x)

    @triton.jit
    def k_fill_1d(Y, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        v = tl.full((BLOCK,), 1.5, tl.float32)
        tl.store(Y + offs, v)

    @triton.jit
    def k_add4_1d(A, B, C, D, Y, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(A + offs) + tl.load(B + offs) + tl.load(C + offs) + tl.load(D + offs)
        tl.store(Y + offs, x)

    @triton.jit
    def k_split2_diff(X, Y0, Y1, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + offs)
        tl.store(Y0 + offs, x)
        tl.store(Y1 + offs, x)

    @triton.jit(do_not_specialize=["stride"])
    def k_split2_same(X, Y, stride, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + offs)
        tl.store(Y + offs, x)
        tl.store(Y + stride + offs, x)

    @triton.jit(do_not_specialize=["n_valid"])
    def k_copy_dyn_mask(X, Y, n_valid, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        ar = tl.arange(0, BLOCK)
        offs = pid * BLOCK + ar
        mask = ar < n_valid
        x = tl.load(X + offs, mask=mask, other=0.0)
        tl.store(Y + offs, x, mask=mask)

    @triton.jit
    def k_copy_stat_half(X, Y, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        ar = tl.arange(0, BLOCK)
        offs = pid * BLOCK + ar
        mask = ar < (BLOCK // 2)
        x = tl.load(X + offs, mask=mask, other=0.0)
        tl.store(Y + offs, x, mask=mask)

    @triton.jit(do_not_specialize=["stride_m"])
    def k_copy_2d_c2(X, Y, stride_m, BM: tl.constexpr, BN: tl.constexpr):
        pid = tl.program_id(0)
        rm = pid * BM + tl.arange(0, BM)
        rn = tl.arange(0, BN)
        offs = rm[:, None] * stride_m + rn[None, :]
        x = tl.load(X + offs)
        tl.store(Y + offs, x)

    @triton.jit(do_not_specialize=["k"])
    def k_loop_carry(X, OUT, k, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        ar = tl.arange(0, BLOCK)
        base = pid * k * BLOCK
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for i in range(k):
            acc += tl.load(X + base + i * BLOCK + ar)
        tl.store(OUT + pid * BLOCK + ar, acc)

    @triton.jit(do_not_specialize=["k"])
    def k_loop_copy(X, Y, k, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        ar = tl.arange(0, BLOCK)
        base = pid * k * BLOCK
        for i in range(k):
            off = base + i * BLOCK + ar
            x = tl.load(X + off)
            tl.store(Y + off, x)

    @triton.jit(do_not_specialize=["k"])
    def k_loop_indep_rw(X, Y, OUT, k, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        ar = tl.arange(0, BLOCK)
        base = pid * k * BLOCK
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        fill = tl.full((BLOCK,), 1.25, tl.float32)
        for i in range(k):
            off = base + i * BLOCK + ar
            acc += tl.load(X + off)
            tl.store(Y + off, fill)
        tl.store(OUT + pid * BLOCK + ar, acc)

    @triton.jit(do_not_specialize=["k"])
    def k_loop_fill(Y, k, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        ar = tl.arange(0, BLOCK)
        base = pid * k * BLOCK
        v = tl.full((BLOCK,), 1.5, tl.float32)
        for i in range(k):
            tl.store(Y + base + i * BLOCK + ar, v)

    @triton.jit(do_not_specialize=["k"])
    def k_loop_red_max(X, OUT, k, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        ar = tl.arange(0, BLOCK)
        base = pid * k * BLOCK
        m = tl.full((), -1e9, tl.float32)
        for i in range(k):
            x = tl.load(X + base + i * BLOCK + ar)
            m = tl.maximum(m, tl.max(x, axis=0))
        tl.store(OUT + pid, m)

    @triton.jit(do_not_specialize=["k", "n_valid"])
    def k_loop_dyn_mask(X, OUT, k, n_valid, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        ar = tl.arange(0, BLOCK)
        base = pid * k * BLOCK
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for i in range(k):
            mask = ar < n_valid
            acc += tl.load(X + base + i * BLOCK + ar, mask=mask, other=0.0)
        tl.store(OUT + pid * BLOCK + ar, acc)

    @triton.jit(do_not_specialize=["k"])
    def k_loop_multi_ld4(X0, X1, X2, X3, OUT, k, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        ar = tl.arange(0, BLOCK)
        base = pid * k * BLOCK
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for i in range(k):
            off = base + i * BLOCK + ar
            acc += tl.load(X0 + off) + tl.load(X1 + off) + tl.load(X2 + off) + tl.load(X3 + off)
        tl.store(OUT + pid * BLOCK + ar, acc)

    @triton.jit(do_not_specialize=["k", "stride_m"])
    def k_loop_2d_c2(X, OUT, k, stride_m, BM: tl.constexpr, BN: tl.constexpr):
        pid = tl.program_id(0)
        rm = tl.arange(0, BM)
        rn = tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for i in range(k):
            row = pid * k * BM + i * BM + rm
            offs = row[:, None] * stride_m + rn[None, :]
            acc += tl.load(X + offs)
        out_offs = (pid * BM + rm)[:, None] * BN + rn[None, :]
        tl.store(OUT + out_offs, acc)

    @triton.jit(do_not_specialize=["k", "grid_n"])
    def k_loop_grid_stride(X, Y, k, grid_n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        ar = tl.arange(0, BLOCK)
        for i in range(k):
            off = (pid + i * grid_n) * BLOCK + ar
            x = tl.load(X + off)
            tl.store(Y + off, x)

    KERNELS.update({
        "empty": k_empty,
        "copy_1d": k_copy_1d,
        "fill_1d": k_fill_1d,
        "add4_1d": k_add4_1d,
        "split2_diff": k_split2_diff,
        "split2_same": k_split2_same,
        "copy_dyn_mask": k_copy_dyn_mask,
        "copy_stat_half": k_copy_stat_half,
        "copy_2d_c2": k_copy_2d_c2,
        "loop_carry": k_loop_carry,
        "loop_copy": k_loop_copy,
        "loop_indep_rw": k_loop_indep_rw,
        "loop_fill": k_loop_fill,
        "loop_red_max": k_loop_red_max,
        "loop_dyn_mask": k_loop_dyn_mask,
        "loop_multi_ld4": k_loop_multi_ld4,
        "loop_2d_c2": k_loop_2d_c2,
        "loop_grid_stride": k_loop_grid_stride,
    })


# ---------------------------------------------------------------------------
# 29 个守护样例注册表（完整覆盖 F=1 四层模型的每一个分支与参数区间）
# ---------------------------------------------------------------------------
DTYPE_ES = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1}


def build_guard_cases():
    """返回所有守护样例的规格字典列表。"""
    cases = [
        # ---- 0. 固定启动/收尾开销标定探针（g=1 / g=56） ----
        dict(cid="g00_empty_g1", cat="overhead", kernel="empty", grid=1, bytes=4, dtype="fp32",
             warps=[1, 4, 16, 64], residency="cold", desc="Empty launch overhead (g=1)"),
        dict(cid="g00_empty_g56", cat="overhead", kernel="empty", grid=56, bytes=4, dtype="fp32",
             warps=[4, 16, 64], residency="cold", desc="Empty launch overhead (g=56)"),

        # ---- 1. 直线单条与多条组合 ----
        dict(cid="g01_copy_1d_4k_g1", cat="straight_1d", kernel="copy_1d", grid=1, bytes=4096, dtype="fp32",
             nl=1, ns=1, dep=True, warps=[1, 4, 8, 16, 32], residency="cold",
             desc="1D copy 4KB g=1 (W=1..32)"),
        dict(cid="g02_copy_1d_4k_g56", cat="straight_1d", kernel="copy_1d", grid=56, bytes=4096, dtype="fp32",
             nl=1, ns=1, dep=True, warps=[4, 16, 32], residency="cold",
             desc="1D copy 4KB g=56"),
        dict(cid="g03_copy_1d_16k_g56", cat="straight_1d", kernel="copy_1d", grid=56, bytes=16384, dtype="fp32",
             nl=1, ns=1, dep=True, warps=[8, 16, 32, 64], residency="cold",
             desc="1D copy 16KB g=56 (W=8..64)"),
        dict(cid="g04_copy_1d_64k_g56", cat="straight_1d", kernel="copy_1d", grid=56, bytes=65536, dtype="fp32",
             nl=1, ns=1, dep=True, warps=[16, 32, 64], residency="cold",
             desc="1D copy 64KB g=56 (HBM roofline)"),
        dict(cid="g05_copy_1d_16k_g112", cat="straight_1d", kernel="copy_1d", grid=112, bytes=16384, dtype="fp32",
             nl=1, ns=1, dep=True, warps=[16, 64], residency="cold",
             desc="1D copy 16KB g=112 (2-wave)"),
        dict(cid="g06_add4_1d_16k_g56", cat="straight_multi", kernel="add4_1d", grid=56, bytes=16384, dtype="fp32",
             nl=4, ns=1, dep=True, warps=[16, 32, 64], residency="cold",
             desc="4-load + 1-dep-store 16KB g=56"),
        dict(cid="g07_split2_diff_4k_g1", cat="straight_multi", kernel="split2_diff", grid=1, bytes=4096, dtype="fp32",
             nl=1, ns=2, dep=True, same_ptr_store=False, warps=[4, 16], residency="cold",
             desc="1L + 2 diff-ptr stores 4KB g=1"),
        dict(cid="g08_split2_same_4k_g1", cat="straight_multi", kernel="split2_same", grid=1, bytes=4096, dtype="fp32",
             nl=1, ns=2, dep=True, same_ptr_store=True, warps=[4, 16], residency="cold",
             desc="1L + 2 same-ptr stores 4KB g=1 (SIMD serialized)"),
        dict(cid="g09_fill_1d_64k_g56", cat="straight_multi", kernel="fill_1d", grid=56, bytes=65536, dtype="fp32",
             nl=0, ns=1, dep=False, warps=[16, 64], residency="cold",
             desc="Pure 1D store 64KB g=56 (L2 write-back 3.5MB)"),

        # ---- 2. Mask / Dtype / 2D-c2 直线 ----
        dict(cid="g10_mask_dyn_full_16k_g56", cat="straight_feat", kernel="copy_dyn_mask", grid=56, bytes=16384, dtype="fp32",
             nl=1, ns=1, dep=True, mask_kind="dyn_alltrue", simt_mask="dyn", mask_ratio=1.0,
             warps=[16, 32, 64], residency="cold",
             desc="Dynamic full-true mask copy 16KB g=56 (W=64 spill)"),
        dict(cid="g11_mask_stat_half_16k_g1", cat="straight_feat", kernel="copy_stat_half", grid=1, bytes=8192,
             block_bytes=16384, dtype="fp32", nl=1, ns=1, dep=True, mask_kind="stat_part", simt_mask="none",
             mask_ratio=0.5, warps=[16], residency="cold",
             desc="Static 50% mask copy 16KB block (8KB valid, SIMD fill)"),
        dict(cid="g12_dtype_fp16_16k_g56", cat="straight_feat", kernel="copy_1d", grid=56, bytes=16384, dtype="fp16",
             nl=1, ns=1, dep=True, warps=[16, 32, 64], residency="cold",
             desc="fp16 1D copy 16KB g=56"),
        dict(cid="g13_dtype_int8_16k_g56", cat="straight_feat", kernel="copy_1d", grid=56, bytes=16384, dtype="int8",
             nl=1, ns=1, dep=True, warps=[16, 64], residency="cold",
             desc="int8 1D copy 16KB g=56"),
        dict(cid="g14_copy_2d_c2_16k_g56", cat="straight_feat", kernel="copy_2d_c2", grid=56, bytes=16384, dtype="fp32",
             bm=64, bn=64, nl=1, ns=1, dep=True, stride_2d=True, warps=[16, 64], residency="cold",
             desc="2D runtime-stride (c2) copy 64x64 g=56"),

        # ---- 3. 循环域（k=16/32，连续访存体占比 >85%，核心守护场景） ----
        dict(cid="g15_loop_carry_4k_g56", cat="loop_core", kernel="loop_carry", grid=56, bytes=4096, k=32, dtype="fp32",
             variant="carry", nl=1, ns=0, epilogue_store=True, warps=[2, 4, 8, 16], residency="cold",
             desc="Loop carry 4KB k=32 g=56 (W=2..16, SIMD DB ON)"),
        dict(cid="g16_loop_carry_16k_g56", cat="loop_core", kernel="loop_carry", grid=56, bytes=16384, k=32, dtype="fp32",
             variant="carry", nl=1, ns=0, epilogue_store=True, warps=[8, 16, 32, 64], residency="cold",
             desc="Loop carry 16KB k=32 g=56 (W=8..64)"),
        dict(cid="g17_loop_carry_64k_g1", cat="loop_core", kernel="loop_carry", grid=1, bytes=65536, k=16, dtype="fp32",
             variant="carry", nl=1, ns=0, epilogue_store=True, warps=[16, 32, 64], residency="cold",
             desc="Loop carry 64KB k=16 g=1 (SIMD AutoBlockify DB OFF cliff!)"),
        dict(cid="g18_loop_copy_16k_g56", cat="loop_core", kernel="loop_copy", grid=56, bytes=16384, k=32, dtype="fp32",
             variant="store_dep", nl=1, ns=1, epilogue_store=False, warps=[16, 32, 64], residency="cold",
             desc="Loop copy (store_dep) 16KB k=32 g=56"),
        dict(cid="g19_loop_copy_64k_g56", cat="loop_core", kernel="loop_copy", grid=56, bytes=65536, k=16, dtype="fp32",
             variant="store_dep", nl=1, ns=1, epilogue_store=False, warps=[32, 64], residency="cold",
             desc="Loop copy (store_dep) 64KB k=16 g=56 (full HBM RW)"),
        dict(cid="g20_loop_copy_16k_g112", cat="loop_core", kernel="loop_copy", grid=112, bytes=16384, k=16, dtype="fp32",
             variant="store_dep", nl=1, ns=1, epilogue_store=False, warps=[16, 64], residency="cold",
             desc="Loop copy 16KB k=16 g=112 (2-wave)"),
        dict(cid="g21_loop_fill_16k_g56", cat="loop_store", kernel="loop_fill", grid=56, bytes=16384, k=32, dtype="fp32",
             variant="store_only", nl=0, ns=1, epilogue_store=False, warps=[16, 64], residency="cold",
             desc="Loop store_only 16KB k=32 g=56 (28MB HBM write)"),
        dict(cid="g22_loop_fill_64k_g56", cat="loop_store", kernel="loop_fill", grid=56, bytes=65536, k=16, dtype="fp32",
             variant="store_only", nl=0, ns=1, epilogue_store=False, warps=[16, 64], residency="cold",
             desc="Loop store_only 64KB k=16 g=56 (56MB HBM write)"),
        dict(cid="g23_loop_indep_rw_16k_g1", cat="loop_store", kernel="loop_indep_rw", grid=1, bytes=16384, k=16, dtype="fp32",
             variant="store_dep", nl=1, ns=1, epilogue_store=True, indep_loop=True, warps=[16, 64], residency="cold",
             desc="Loop independent load+store 16KB k=16 g=1"),
        dict(cid="g24_loop_red_max_16k_g56", cat="loop_feat", kernel="loop_red_max", grid=56, bytes=16384, k=32, dtype="fp32",
             variant="red_max", nl=1, ns=0, epilogue_store=False, warps=[16, 32, 64], residency="cold",
             desc="Loop red_max 16KB k=32 g=56 (SIMD DB broken)"),
        dict(cid="g25_loop_dyn_mask_100_16k_g56", cat="loop_feat", kernel="loop_dyn_mask", grid=56, bytes=16384, k=32, dtype="fp32",
             variant="dyn_mask_100", nl=1, ns=0, mask_ratio=1.0, epilogue_store=True, warps=[16, 64], residency="cold",
             desc="Loop dyn_mask 100% 16KB k=32 g=56"),
        dict(cid="g26_loop_dyn_mask_50_16k_g1", cat="loop_feat", kernel="loop_dyn_mask", grid=1, bytes=16384, k=32, dtype="fp32",
             variant="dyn_mask_50", nl=1, ns=0, mask_ratio=0.5, epilogue_store=True, warps=[16, 64], residency="cold",
             desc="Loop dyn_mask 50% 16KB k=32 g=1 (SIMD DB broken)"),
        dict(cid="g27_loop_multi_ld4_16k_g56", cat="loop_feat", kernel="loop_multi_ld4", grid=56, bytes=16384, k=16, dtype="fp32",
             variant="carry", nl=4, ns=0, epilogue_store=True, warps=[16, 64], residency="cold",
             desc="Loop 4-stream load 16KB k=16 g=56"),
        dict(cid="g28_loop_2d_c2_16k_g56", cat="loop_feat", kernel="loop_2d_c2", grid=56, bytes=16384, k=32, dtype="fp32",
             bm=64, bn=64, variant="carry", nl=1, ns=0, stride_2d=True, epilogue_store=True,
             warps=[16, 64], residency="cold",
             desc="Loop 2D runtime-stride (c2) 64x64 k=32 g=56 (SIMT 2x cliff)"),
        dict(cid="g29_loop_grid_stride_16k_g56", cat="loop_feat", kernel="loop_grid_stride", grid=56, bytes=16384, k=32, dtype="fp32",
             variant="store_dep", nl=1, ns=1, epilogue_store=False, warps=[16, 64], residency="cold",
             desc="Loop grid-stride copy 16KB k=32 g=56"),
        dict(cid="g30_loop_hot_reuse_4k_g56", cat="loop_hot", kernel="loop_carry", grid=56, bytes=4096, k=32, dtype="fp32",
             variant="carry", nl=1, ns=0, epilogue_store=True, warps=[4, 16], residency="hot",
             desc="L2-hot loop carry 4KB k=32 g=56 (7MB <= 128MB L2)"),
    ]
    return cases


# ---------------------------------------------------------------------------
# 用例参数构造（支持冷态 1GB Slicer 轮转与热态固定切片）
# ---------------------------------------------------------------------------
def _torch_dtype(name):
    return {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "int8": torch.int8,
    }[name]


def make_call_args(case, sl):
    """返回 (kernel_fn, positional_args_tuple, constexpr_dict)。"""
    kname = case["kernel"]
    fn = KERNELS[kname]
    g = case["grid"]
    dt = _torch_dtype(case["dtype"])
    es = DTYPE_ES[case["dtype"]]
    block_bytes = case.get("block_bytes", case["bytes"])
    BLOCK = max(1, block_bytes // es)

    if kname == "empty":
        out = sl.get(max(g, 16) * 32, torch.float32)
        return fn, (out,), {}

    if kname == "copy_1d":
        n = g * BLOCK
        return fn, (sl.get(n, dt), sl.get(n, dt)), {"BLOCK": BLOCK}

    if kname == "fill_1d":
        n = g * BLOCK
        return fn, (sl.get(n, dt),), {"BLOCK": BLOCK}

    if kname == "add4_1d":
        n = g * BLOCK
        return fn, (sl.get(n, dt), sl.get(n, dt), sl.get(n, dt), sl.get(n, dt), sl.get(n, dt)), {"BLOCK": BLOCK}

    if kname == "split2_diff":
        n = g * BLOCK
        return fn, (sl.get(n, dt), sl.get(n, dt), sl.get(n, dt)), {"BLOCK": BLOCK}

    if kname == "split2_same":
        n = g * BLOCK
        stride = max(n, 4096)
        return fn, (sl.get(n, dt), sl.get(stride + n, dt), stride), {"BLOCK": BLOCK}

    if kname == "copy_dyn_mask":
        n = g * BLOCK
        n_valid = int(round(BLOCK * case.get("mask_ratio", 1.0)))
        return fn, (sl.get(n, dt), sl.get(n, dt), n_valid), {"BLOCK": BLOCK}

    if kname == "copy_stat_half":
        n = g * BLOCK
        return fn, (sl.get(n, dt), sl.get(n, dt)), {"BLOCK": BLOCK}

    if kname == "copy_2d_c2":
        bm, bn = case["bm"], case["bn"]
        n = g * bm * bn
        return fn, (sl.get(n, dt), sl.get(n, dt), bn), {"BM": bm, "BN": bn}

    k_iter = case["k"]
    if kname == "loop_carry":
        n = g * k_iter * BLOCK
        return fn, (sl.get(n, dt), sl.get(g * BLOCK, dt), k_iter), {"BLOCK": BLOCK}

    if kname == "loop_copy":
        n = g * k_iter * BLOCK
        return fn, (sl.get(n, dt), sl.get(n, dt), k_iter), {"BLOCK": BLOCK}

    if kname == "loop_indep_rw":
        n = g * k_iter * BLOCK
        return fn, (sl.get(n, dt), sl.get(n, dt), sl.get(g * BLOCK, dt), k_iter), {"BLOCK": BLOCK}

    if kname == "loop_fill":
        n = g * k_iter * BLOCK
        return fn, (sl.get(n, dt), k_iter), {"BLOCK": BLOCK}

    if kname == "loop_red_max":
        n = g * k_iter * BLOCK
        return fn, (sl.get(n, dt), sl.get(max(g, 16), torch.float32), k_iter), {"BLOCK": BLOCK}

    if kname == "loop_dyn_mask":
        n = g * k_iter * BLOCK
        n_valid = int(round(BLOCK * case.get("mask_ratio", 1.0)))
        return fn, (sl.get(n, dt), sl.get(g * BLOCK, dt), k_iter, n_valid), {"BLOCK": BLOCK}

    if kname == "loop_multi_ld4":
        n = g * k_iter * BLOCK
        return fn, (sl.get(n, dt), sl.get(n, dt), sl.get(n, dt), sl.get(n, dt), sl.get(g * BLOCK, dt), k_iter), {"BLOCK": BLOCK}

    if kname == "loop_2d_c2":
        bm, bn = case["bm"], case["bn"]
        n = g * k_iter * bm * bn
        return fn, (sl.get(n, dt), sl.get(g * bm * bn, dt), k_iter, bn), {"BM": bm, "BN": bn}

    if kname == "loop_grid_stride":
        n = g * k_iter * BLOCK
        return fn, (sl.get(n, dt), sl.get(n, dt), k_iter, g), {"BLOCK": BLOCK}

    raise ValueError(f"Unknown kernel: {kname}")


# ---------------------------------------------------------------------------
# 新拟合 F=1 连续访存模型预测（返回纯 body 耗时 ns）
# ---------------------------------------------------------------------------
def predict_new_f1_body_ns(model: ContigF1CostModel, case: dict, mode: str, W: int = 4) -> float:
    """用新拟合的 F=1 四层模型预测该守护用例在 (mode, W) 下的纯访存体耗时 (ns)。"""
    if case["cat"] == "overhead":
        return 0.0

    g = case["grid"]
    res = case.get("residency", "cold")
    dt = case.get("dtype", "fp32")
    stride_2d = bool(case.get("stride_2d", False))

    # 循环域用例
    if "k" in case:
        k_iter = case["k"]
        nb = case["bytes"]
        var = case["variant"]
        nl = case.get("nl", 1)
        ns = case.get("ns", 0)
        # 独立读写循环：单核迭代近似为 load 与 store 并发重叠（仍受多核 RW 带宽限制）
        if case.get("indep_loop"):
            a_ld, b_ld = model.loop_ab_g1(mode, "carry", nb, W=W, residency=res, nl=1, ns=0,
                                          dtype=dt, stride_2d=stride_2d, production_autoblockify=True)
            a_st, b_st = model.loop_ab_g1(mode, "store_only", nb, W=W, residency=res, nl=0, ns=1,
                                          dtype=dt, stride_2d=stride_2d, production_autoblockify=True)
            if mode == "simt" and W >= 64:
                # W=64 独立保活触发溢出，失去重叠
                b1 = (b_ld + b_st) * 0.90
                a1 = a_ld + a_st * 0.5
            else:
                leak = 0.15 if mode == "simd" else 0.30
                b1 = max(b_ld, b_st) + leak * min(b_ld, b_st)
                a1 = max(a_ld, a_st) + 0.3 * min(a_ld, a_st)
            b_win, _ = model.apply_grid_roofline(b1, mode, g, nb, nb, is_loop=True, residency=res, W=W, op_bytes=nb)
            a_win, _ = model.apply_grid_roofline(a1, mode, g, nb, nb, is_loop=False, residency=res, W=W, op_bytes=nb)
            tot_ns = a_win + b_win * k_iter
        else:
            _, tot_ns = model.predict_loop_window(
                mode, var, nb, k_iter, grid=g, W=W, residency=res,
                nl=nl, ns=ns, dtype=dt, stride_2d=stride_2d,
                production_autoblockify=True,
            )
        # 循环外收尾 store（acc 写回 GM）
        if case.get("epilogue_store"):
            t_ep = model.straight_line_g1(mode, 0, 1, nb, W=W, residency=res, dtype=dt, stride_2d=stride_2d)
            _, ep_tot = model.apply_grid_roofline(t_ep, mode, g, 0, nb, is_loop=False, residency=res,
                                                  total_write_bytes_chip=g * nb, W=W, op_bytes=nb)
            tot_ns += ep_tot
        return tot_ns

    # 直线阶段用例
    nb = case["bytes"]
    nl = case.get("nl", 0)
    ns = case.get("ns", 0)
    dep = case.get("dep", True)
    same_ptr = case.get("same_ptr_store", False)
    mask = case.get("mask_kind", "none") if mode == "simd" else case.get("simt_mask", "none")
    block_bytes = case.get("block_bytes", nb)
    # 静态 50% mask 在 SIMT 上仍按 block_bytes 线程分配执行
    op_bytes = nb if mode == "simd" else block_bytes
    t1 = model.straight_line_g1(
        mode, nl, ns, op_bytes, W=W, residency=res, mask=mask,
        same_ptr_store=same_ptr, dep_store=dep, dtype=dt,
        stride_2d=stride_2d, block_bytes=block_bytes,
    )
    r_b = nl * nb
    w_b = ns * nb
    _, tot_ns = model.apply_grid_roofline(
        t1, mode, g, r_b, w_b, is_loop=False, residency=res,
        total_write_bytes_chip=g * w_b, W=W, op_bytes=op_bytes,
    )
    return tot_ns


# ---------------------------------------------------------------------------
# 基线 Costmodel route.json 解析工具
# ---------------------------------------------------------------------------
def parse_last_json_doc(path: Path):
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return None
    dec = json.JSONDecoder()
    idx = 0
    last = None
    while idx < len(text):
        while idx < len(text) and text[idx] in " \r\n\t":
            idx += 1
        if idx >= len(text):
            break
        obj, nxt = dec.raw_decode(text, idx)
        last = obj
        idx = nxt
    return last


def extract_baseline_from_route(doc: dict):
    """从 route.json 提取基线 costmodel 对 SIMD / SIMT(F=1) / 自动决策的预测耗时 (ns)。"""
    if not isinstance(doc, dict):
        return {}
    cand = doc.get("candidate_elapsed_costs") or {}
    cand_body = doc.get("candidate_costs") or {}
    eff_kind = doc.get("effective_decision_kind") or doc.get("decision_kind") or ""

    simd_ns = cand.get("all_simd") if "all_simd" in cand else cand.get("simd")
    simt_best_ns = cand.get("all_simt_only") if "all_simt_only" in cand else cand.get("simt")
    simd_body_ns = cand_body.get("all_simd")
    simt_best_body_ns = cand_body.get("all_simt_only")

    # 计算 F=1 口径下的基线 SIMT 整核耗时（即使基线在 all_simt_only 下选了 F>1，也精确还原 F=1 耗时）
    sm = doc.get("stage_model") or {}
    afr = sm.get("all_simt_factor_routes") or {}
    simt_f1_body_ns = None
    if "1" in afr and isinstance(afr["1"], dict) and afr["1"].get("total_system_cycles") is not None:
        simt_f1_body_ns = float(afr["1"]["total_system_cycles"])

    if simt_f1_body_ns is not None and simt_best_ns is not None and simt_best_body_ns is not None:
        simt_fixed_ns = float(simt_best_ns) - float(simt_best_body_ns)
        simt_f1_ns = simt_f1_body_ns + simt_fixed_ns
    else:
        simt_f1_ns = simt_best_ns

    out = {
        "decision": eff_kind,
        "selected_factor": doc.get("selected_superblock_factor", 1),
        "candidate_elapsed_costs": cand,
        "simd_ns": float(simd_ns) if simd_ns is not None else None,
        "simd_body_ns": float(simd_body_ns) if simd_body_ns is not None else None,
        "simt_ns": float(simt_f1_ns) if simt_f1_ns is not None else None,
        "simt_best_ns": float(simt_best_ns) if simt_best_ns is not None else None,
        "simt_f1_body_ns": simt_f1_body_ns,
        "decision_ns": float(cand[eff_kind]) if eff_kind in cand else None,
        "formula_evidences": [],
    }
    stages = sm.get("logical_stages") or []
    for st in stages:
        for impl in (st.get("implementations") or []):
            fe = impl.get("formula_evidence")
            if fe:
                out["formula_evidences"].append(str(fe))
    return out


# ---------------------------------------------------------------------------
# Mode 1: --mode predict（编译期基线 costmodel + 新 F=1 模型预测，不跑 NPU 执行）
# ---------------------------------------------------------------------------
def run_predict(args):
    _ensure_npu_imports()
    H.setup(device=0, dry_run=True)
    model_params = json.loads(Path(args.model_json).read_text(encoding="utf-8"))
    model = ContigF1CostModel(model_params)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    route_dir = out_dir / "routes"
    route_dir.mkdir(parents=True, exist_ok=True)

    cases = build_guard_cases()
    if args.cases:
        want = set(args.cases.split(","))
        cases = [c for c in cases if c["cid"] in want]

    out_path = out_dir / "guard_predictions.jsonl"

    rows = []
    for case in cases:
        cid = case["cid"]
        g = case["grid"]
        # dry_run=True 下 Slicer 返回 dtype 占位，零显存纯编译
        sl = H.Slicer("hot", align_bytes=4096)
        fn, pos_args, constexpr = make_call_args(case, sl)

        # 1) SIMD 路线（基线 costmodel 在 num_warps=4 下自动评估 SIMD vs SIMT，且对每个 W 单独评估）
        simd_new_ns = predict_new_f1_body_ns(model, case, "simd", W=4)

        # 对该样例的每个目标 W，分别用 compile-only (.warmup) 跑一次基线 costmodel dump
        for idx_w, w in enumerate(case["warps"]):
            dump_file = route_dir / f"{cid}__W{w}.route.json"
            if dump_file.exists():
                dump_file.unlink()
            base_info = {}
            err = None
            try:
                kw = dict(constexpr)
                kw.update({
                    "num_warps": w,
                    "compile_on_910_95": True,
                    "compile_mode": "simd_simt",
                    "superblock_factor": 1,
                    "logical_program_count_hint": g,
                    "physical_vector_core_count_hint": 56,
                    "auto_simt_scope_mode": "auto",
                    "auto_simt_scope_dump": str(dump_file),
                })
                fn.warmup(*pos_args, grid=(g,), **kw)
                if dump_file.is_file():
                    doc = parse_last_json_doc(dump_file)
                    base_info = extract_baseline_from_route(doc)
                else:
                    err = "route_dump_not_created"
            except Exception as e:
                err = H.err_text(e)

            # 记录 SIMD（每个 case 只在第一个 W 写一次 simd 行，同时保留基线对 simd 的预测）
            if idx_w == 0:
                row_simd = {
                    "cid": cid, "cat": case["cat"], "desc": case["desc"],
                    "mode": "simd", "W": 4, "grid": g, "bytes": case["bytes"],
                    "k": case.get("k", 1), "residency": case.get("residency", "cold"),
                    "new_body_ns": round(simd_new_ns, 2),
                    "baseline_ns": base_info.get("simd_ns"),
                    "baseline_decision": base_info.get("decision"),
                    "baseline_decision_ns": base_info.get("decision_ns"),
                    "baseline_all_cand": base_info.get("candidate_elapsed_costs"),
                    "baseline_formulas": list(set(base_info.get("formula_evidences") or [])),
                    "error": err,
                }
                rows.append(row_simd)

            simt_new_ns = predict_new_f1_body_ns(model, case, "simt", W=w)
            row_simt = {
                "cid": cid, "cat": case["cat"], "desc": case["desc"],
                "mode": "simt", "W": w, "grid": g, "bytes": case["bytes"],
                "k": case.get("k", 1), "residency": case.get("residency", "cold"),
                "new_body_ns": round(simt_new_ns, 2),
                "baseline_ns": base_info.get("simt_ns"),
                "baseline_simd_ns_at_w": base_info.get("simd_ns"),
                "baseline_decision": base_info.get("decision"),
                "baseline_decision_ns": base_info.get("decision_ns"),
                "baseline_all_cand": base_info.get("candidate_elapsed_costs"),
                "baseline_formulas": list(set(base_info.get("formula_evidences") or [])),
                "error": err,
            }
            rows.append(row_simt)
            b_str = f"base_simd={base_info.get('simd_ns')} base_simt={base_info.get('simt_ns')} dec={base_info.get('decision')}"
            if err:
                b_str += f" ERR={err[:80]}"
            print(f"[PRED] {cid:<30s} W={w:<2d}  new_simd={simd_new_ns/1e3:7.2f}us  new_simt={simt_new_ns/1e3:7.2f}us  | {b_str}",
                  flush=True)

    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(rows)} prediction rows to {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Mode 2: --mode measure（在空闲健康卡上实测整核真实耗时）
# ---------------------------------------------------------------------------
def measure_kernel_profiler_us(fn, args_fn, grid, kw, warmup=3, active=10):
    """用 torch_npu.profiler 采集单核真实 Duration(us)，返回 (median_us, min_us, max_us, n_samples)。"""
    # 先跑 warmup（同时完成编译）
    for _ in range(warmup):
        pos = args_fn()
        fn[(grid,)](*pos, **kw)
    torch.npu.synchronize()

    tmp_dir = Path(tempfile.mkdtemp(prefix="guard_prof_"))
    try:
        cfg = torch_npu.profiler._ExperimentalConfig(
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        )
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU],
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
            experimental_config=cfg,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(tmp_dir)),
        ) as prof:
            for _ in range(active):
                pos = args_fn()
                fn[(grid,)](*pos, **kw)
                prof.step()
        torch.npu.synchronize()

        durs = []
        kname_hint = fn.__name__
        for csv_path in tmp_dir.rglob("kernel_details.csv"):
            with csv_path.open("r", encoding="utf-8", errors="ignore") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    nm = row.get("Name", "")
                    if kname_hint in nm or row.get("Type", "") in ("Triton", "AI_VECTOR_CORE", "MIX_AIV"):
                        val = row.get("Duration(us)") or row.get("Task Duration(us)")
                        if val is not None:
                            try:
                                durs.append(float(val))
                            except ValueError:
                                pass
        if not durs:
            # 回退查 op_statistic.csv
            for csv_path in tmp_dir.rglob("op_statistic.csv"):
                with csv_path.open("r", encoding="utf-8", errors="ignore") as fh:
                    for row in csv.DictReader(fh):
                        if kname_hint in row.get("OP Type", ""):
                            avg = float(row["Avg Time(us)"])
                            return avg, float(row["Min Time(us)"]), float(row["Max Time(us)"]), int(row["Count"])
            raise RuntimeError(f"No kernel_details rows found for {kname_hint}")
        durs.sort()
        return statistics.median(durs), durs[0], durs[-1], len(durs)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_measure(args):
    _ensure_npu_imports()
    H.setup(device=0, dry_run=False)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "guard_measured.jsonl"

    # 前置健康金丝雀检查
    h_pre, _ = cal_common.canary_check(need_simt_rate=True, pass_idx=0, where="guard_pre")
    if not h_pre.get("ok") and not args.allow_unhealthy:
        raise RuntimeError(f"Card failed pre-canary health check: {h_pre}")

    cases = build_guard_cases()
    if args.cases:
        want = set(args.cases.split(","))
        cases = [c for c in cases if c["cid"] in want]

    rows = []
    for case in cases:
        cid = case["cid"]
        g = case["grid"]
        res = case.get("residency", "cold")

        # 构建该 case 需要测的所有路线：(mode, W)
        routes = [("simd", 4)] + [("simt", w) for w in case["warps"]]
        for mode, w in routes:
            try:
                fn, _, constexpr = make_call_args(case, H.Slicer("hot", align_bytes=4096))
                kw = dict(constexpr)
                kw.update({
                    "num_warps": w,
                    "compile_on_910_95": True,
                    "compile_mode": "simd" if mode == "simd" else "simt_only",
                    "superblock_factor": 1,
                    "auto_simt_scope_mode": "off",
                })

                def _next_args():
                    # cold 模式自动在全局 1GB 池中轮转；hot 模式每次从各自独立固定片取，保证热态且不互踩
                    _, pos_a, _ = make_call_args(case, H.Slicer(res, align_bytes=4096))
                    return pos_a

                med_us, min_us, max_us, n_s = measure_kernel_profiler_us(
                    fn, _next_args, g, kw, warmup=args.warmup, active=args.active
                )
                row = {
                    "cid": cid, "cat": case["cat"], "mode": mode, "W": w, "grid": g,
                    "bytes": case["bytes"], "k": case.get("k", 1), "residency": res,
                    "real_med_us": round(med_us, 3), "real_min_us": round(min_us, 3),
                    "real_max_us": round(max_us, 3), "n_samples": n_s, "status": "ok",
                }
                print(f"[MEAS] {cid:<30s} {mode:<4s} W={w:<2d}  med={med_us:8.2f}us  min={min_us:8.2f}us  max={max_us:8.2f}us (n={n_s})",
                      flush=True)
            except Exception as e:
                err = H.err_text(e)
                row = {
                    "cid": cid, "cat": case["cat"], "mode": mode, "W": w, "grid": g,
                    "bytes": case["bytes"], "k": case.get("k", 1), "residency": res,
                    "status": "error", "error": err,
                }
                print(f"[MEAS ERR] {cid:<30s} {mode:<4s} W={w:<2d}  {err[:100]}", flush=True)
            rows.append(row)
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 后置健康金丝雀检查
    h_post, _ = cal_common.canary_check(need_simt_rate=True, pass_idx=0, where="guard_post")
    meta = {"pre_canary": h_pre, "post_canary": h_post, "n_rows": len(rows), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_dir / "guard_measure_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFinished measuring {len(rows)} routes. Pre OK={h_pre.get('ok')}, Post OK={h_post.get('ok')}", flush=True)


# ---------------------------------------------------------------------------
# Mode 3: --mode compare（合并预测与实测，计算误差 + 选路准确率 + 报告生成）
# ---------------------------------------------------------------------------
def _load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def run_compare(args):
    out_dir = Path(args.out_dir)
    pred_rows = _load_jsonl(out_dir / "guard_predictions.jsonl")
    meas_rows = _load_jsonl(out_dir / "guard_measured.jsonl")

    # 若指定了 model_json，允许离线实时重算新模型预测，无需重跑基线编译
    model = None
    cases_by_id = {c["cid"]: c for c in build_guard_cases()}
    if args.model_json and Path(args.model_json).is_file():
        model = ContigF1CostModel(json.loads(Path(args.model_json).read_text(encoding="utf-8")))

    # 以 (cid, mode, W) 为键（取最新一条 ok 记录）
    pred_map = {(r["cid"], r["mode"], int(r["W"])): r for r in pred_rows}
    meas_map = {}
    for r in meas_rows:
        if r.get("status") == "ok":
            meas_map[(r["cid"], r["mode"], int(r["W"]))] = r

    # 1. 从 g00_empty 提取固定启动开销 T_launch(mode, grid)
    launch_us = {}
    for g in (1, 56):
        cid_e = f"g00_empty_g{g}"
        m_simd = meas_map.get((cid_e, "simd", 4))
        if m_simd:
            launch_us[("simd", g)] = m_simd["real_med_us"]
        simt_vals = [meas_map[(cid_e, "simt", w)]["real_med_us"]
                     for w in (1, 4, 16, 64) if (cid_e, "simt", w) in meas_map]
        if simt_vals:
            launch_us[("simt", g)] = statistics.median(simt_vals)

    def _get_launch_us(mode, g):
        if (mode, g) in launch_us:
            return launch_us[(mode, g)]
        if g > 56 and (mode, 56) in launch_us:
            return launch_us[(mode, 56)]
        return launch_us.get((mode, 56), launch_us.get((mode, 1), 1.8))

    # 2. 合并全量对照表
    merged = []
    for key, mr in sorted(meas_map.items()):
        cid, mode, w = key
        if mr["cat"] == "overhead":
            continue
        pr = pred_map.get(key, {})
        case = cases_by_id[cid]
        new_body_us = (predict_new_f1_body_ns(model, case, mode, W=w) / 1000.0) if model else (
            pr.get("new_body_ns", 0.0) / 1000.0
        )
        t_launch = _get_launch_us(mode, mr["grid"])
        new_tot_us = t_launch + new_body_us
        real_us = mr["real_med_us"]
        base_ns = pr.get("baseline_ns")
        base_us = (base_ns / 1000.0) if base_ns is not None else None

        err_new = (new_tot_us - real_us) / real_us * 100.0 if real_us > 0 else None
        err_new_body = (new_body_us - real_us) / real_us * 100.0 if real_us > 0 else None
        err_base = ((base_us - real_us) / real_us * 100.0) if (base_us is not None and real_us > 0) else None
        merged.append({
            "cid": cid, "cat": mr["cat"], "mode": mode, "W": w,
            "grid": mr["grid"], "bytes": mr["bytes"], "k": mr["k"], "residency": mr["residency"],
            "real_us": round(real_us, 2),
            "launch_us": round(t_launch, 2),
            "new_body_us": round(new_body_us, 2),
            "new_tot_us": round(new_tot_us, 2),
            "err_new_pct": round(err_new, 1) if err_new is not None else None,
            "err_new_body_pct": round(err_new_body, 1) if err_new_body is not None else None,
            "base_us": round(base_us, 2) if base_us is not None else None,
            "err_base_pct": round(err_base, 1) if err_base is not None else None,
            "base_decision": pr.get("baseline_decision"),
        })

    # 写 CSV
    csv_path = out_dir / "guard_comparison.csv"
    if merged:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            wtr = csv.DictWriter(fh, fieldnames=list(merged[0].keys()))
            wtr.writeheader()
            wtr.writerows(merged)

    # 3. 分维度误差统计 & 选路决策准确率统计
    def _stats(rows_sub, field):
        errs = [abs(r[field]) for r in rows_sub if r[field] is not None]
        if not errs:
            return None
        errs.sort()
        return {
            "n": len(errs),
            "mape": statistics.mean(errs),
            "medape": statistics.median(errs),
            "p90": errs[min(len(errs) - 1, int(0.9 * len(errs)))],
            "max": errs[-1],
            "within_15": sum(1 for e in errs if e <= 15.0) / len(errs) * 100.0,
            "within_25": sum(1 for e in errs if e <= 25.0) / len(errs) * 100.0,
        }

    # 按 case 评估 SIMD vs SIMT 选路（对每个 (case, W) 二元选路 + 每个 case 全路线最优）
    pair_decisions = []
    case_best_decisions = []
    by_cid = {}
    for r in merged:
        by_cid.setdefault(r["cid"], []).append(r)

    for cid, rs in sorted(by_cid.items()):
        r_simd = next((x for x in rs if x["mode"] == "simd"), None)
        simts = [x for x in rs if x["mode"] == "simt"]
        if not r_simd or not simts:
            continue

        # A) 全候选路线最优选择（SIMD vs 所有测过的 SIMT W）
        all_r = [r_simd] + simts
        best_real = min(all_r, key=lambda x: x["real_us"])
        pick_new = min(all_r, key=lambda x: x["new_tot_us"])
        regret_new = (pick_new["real_us"] - best_real["real_us"]) / best_real["real_us"] * 100.0
        case_best_decisions.append({
            "cid": cid, "best_real": f"{best_real['mode']}_W{best_real['W']}",
            "best_real_us": best_real["real_us"],
            "pick_new": f"{pick_new['mode']}_W{pick_new['W']}",
            "pick_new_real_us": pick_new["real_us"],
            "regret_new_pct": round(regret_new, 1),
        })

        # B) 逐 (cid, W) 二元选路：SIMD vs SIMT(W)（与基线 costmodel 同口径直接 PK！）
        for r_simt in simts:
            real_win = "simd" if r_simd["real_us"] <= r_simt["real_us"] else "simt"
            new_win = "simd" if r_simd["new_tot_us"] <= r_simt["new_tot_us"] else "simt"
            new_pick_us = r_simd["real_us"] if new_win == "simd" else r_simt["real_us"]
            opt_us = min(r_simd["real_us"], r_simt["real_us"])
            new_regret = (new_pick_us - opt_us) / opt_us * 100.0

            base_win = None
            base_regret = None
            if r_simd["base_us"] is not None and r_simt["base_us"] is not None:
                # 若同 W 的 route.json 给了该 W 的 simd_ns，优先使用同 W 口径
                pr_w = pred_map.get((cid, "simt", r_simt["W"]), {})
                b_simd = (pr_w.get("baseline_simd_ns_at_w") or (r_simd["base_us"] * 1000.0)) / 1000.0
                b_simt = r_simt["base_us"]
                base_win = "simd" if b_simd <= b_simt else "simt"
                base_pick_us = r_simd["real_us"] if base_win == "simd" else r_simt["real_us"]
                base_regret = (base_pick_us - opt_us) / opt_us * 100.0

            pair_decisions.append({
                "cid": cid, "W": r_simt["W"],
                "real_simd": r_simd["real_us"], "real_simt": r_simt["real_us"],
                "real_win": real_win, "new_win": new_win, "new_regret": round(new_regret, 1),
                "base_win": base_win, "base_regret": round(base_regret, 1) if base_regret is not None else None,
            })

    # 4. 生成 Markdown 报告
    lines = [
        "# F=1 连续访存模型守护样例整核验证报告",
        "",
        f"> 启动开销标定（`g00_empty`）：" + ", ".join(
            f"`{m} g={g}` = **{v:.2f} us**" for (m, g), v in sorted(launch_us.items())
        ),
        "",
        "## 1. 整体精度对比（新 F=1 模型 vs 基线 Costmodel vs 整核实测）",
        "",
        "| 子集 | 样本数 N | 新模型(含启动) MAPE / MedAPE / P90 | ≤15% / ≤25% 达标率 | 基线 Costmodel MAPE / MedAPE / P90 | 基线 ≤15% / ≤25% |",
        "|---|---:|---|---:|---|---:|",
    ]
    subsets = [
        ("全部守护路线（直线+循环）", merged),
        ("循环域全部（body 占主导 >85%）", [r for r in merged if r["cat"].startswith("loop")]),
        ("  - 循环域 SIMD", [r for r in merged if r["cat"].startswith("loop") and r["mode"] == "simd"]),
        ("  - 循环域 SIMT (F=1, W=2..64)", [r for r in merged if r["cat"].startswith("loop") and r["mode"] == "simt"]),
        ("直线阶段全部", [r for r in merged if r["cat"].startswith("straight")]),
        ("  - 直线 SIMD", [r for r in merged if r["cat"].startswith("straight") and r["mode"] == "simd"]),
        ("  - 直线 SIMT (F=1, W=1..64)", [r for r in merged if r["cat"].startswith("straight") and r["mode"] == "simt"]),
    ]
    for label, sub in subsets:
        sn = _stats(sub, "err_new_pct")
        sb = _stats(sub, "err_base_pct")
        if not sn:
            continue
        sn_s = f"**{sn['mape']:.1f}%** / {sn['medape']:.1f}% / {sn['p90']:.1f}%"
        sn_w = f"{sn['within_15']:.0f}% / {sn['within_25']:.0f}%"
        if sb:
            sb_s = f"{sb['mape']:.1f}% / {sb['medape']:.1f}% / {sb['p90']:.1f}%"
            sb_w = f"{sb['within_15']:.0f}% / {sb['within_25']:.0f}%"
        else:
            sb_s, sb_w = "N/A", "N/A"
        lines.append(f"| {label} | {sn['n']} | {sn_s} | {sn_w} | {sb_s} | {sb_w} |")

    # 选路准确率汇总
    if pair_decisions:
        n_p = len(pair_decisions)
        new_exact = sum(1 for d in pair_decisions if d["new_win"] == d["real_win"])
        new_good5 = sum(1 for d in pair_decisions if d["new_regret"] <= 5.0)
        new_mean_reg = statistics.mean(d["new_regret"] for d in pair_decisions)
        base_valid = [d for d in pair_decisions if d["base_win"] is not None]
        lines += [
            "",
            "## 2. SIMD vs SIMT 选路准确率（逐 `(case, W)` 对决）",
            "",
            f"- **新 F=1 模型**：精确选对 **{new_exact}/{n_p} ({new_exact/n_p*100:.1f}%)**，选路遗憾 ≤5% 占比 **{new_good5}/{n_p} ({new_good5/n_p*100:.1f}%)**，平均遗憾 **{new_mean_reg:.2f}%**。",
        ]
        if base_valid:
            nb_p = len(base_valid)
            b_exact = sum(1 for d in base_valid if d["base_win"] == d["real_win"])
            b_good5 = sum(1 for d in base_valid if d["base_regret"] <= 5.0)
            b_mean_reg = statistics.mean(d["base_regret"] for d in base_valid)
            lines.append(
                f"- **基线 Costmodel**：精确选对 **{b_exact}/{nb_p} ({b_exact/nb_p*100:.1f}%)**，选路遗憾 ≤5% 占比 **{b_good5}/{nb_p} ({b_good5/nb_p*100:.1f}%)**，平均遗憾 **{b_mean_reg:.2f}%**。"
            )

    if case_best_decisions:
        n_c = len(case_best_decisions)
        c_good10 = sum(1 for d in case_best_decisions if d["regret_new_pct"] <= 10.0)
        c_mean = statistics.mean(d["regret_new_pct"] for d in case_best_decisions)
        lines.append(
            f"- **全路线选优（SIMD + 全部 W 候选）**：新模型选出的最优路线遗憾 ≤10% 占比 **{c_good10}/{n_c} ({c_good10/n_c*100:.1f}%)**，平均遗憾 **{c_mean:.2f}%**。"
        )

    lines += [
        "",
        "## 3. 逐用例详细对照表",
        "",
        "| Case | Mode | W | Grid | Real (us) | New Body (us) | New Total (us) | New Err% | Base (us) | Base Err% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in merged:
        b_s = f"{r['base_us']:.2f}" if r["base_us"] is not None else "—"
        be_s = f"{r['err_base_pct']:+.1f}%" if r["err_base_pct"] is not None else "—"
        lines.append(
            f"| `{r['cid']}` | {r['mode']} | {r['W']} | {r['grid']} | {r['real_us']:.2f} | "
            f"{r['new_body_us']:.2f} | {r['new_tot_us']:.2f} | **{r['err_new_pct']:+.1f}%** | {b_s} | {be_s} |"
        )

    # 选路遗憾 Top 列出
    bad_pairs = sorted([d for d in pair_decisions if d["new_regret"] > 5.0 or (d["base_regret"] or 0) > 10.0],
                       key=lambda x: -max(x["new_regret"], x["base_regret"] or 0))
    if bad_pairs:
        lines += [
            "",
            "## 4. 关键选路分歧明细（New Regret > 5% 或 Base Regret > 10%）",
            "",
            "| Case | W | Real SIMD | Real SIMT | Real Winner | New Winner (Regret%) | Base Winner (Regret%) |",
            "|---|---:|---:|---:|---|---|---|",
        ]
        for d in bad_pairs[:30]:
            b_s = f"{d['base_win']} ({d['base_regret']:.1f}%)" if d["base_win"] else "—"
            lines.append(
                f"| `{d['cid']}` | {d['W']} | {d['real_simd']:.2f} | {d['real_simt']:.2f} | "
                f"**{d['real_win']}** | {d['new_win']} ({d['new_regret']:.1f}%) | {b_s} |"
            )

    md_path = out_dir / "GUARD_F1_REPORT.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:45]))
    print(f"\nFull report written to {md_path} and {csv_path}")


def main():
    ap = argparse.ArgumentParser(description="F=1 Contiguous Load/Store Guard Suite")
    ap.add_argument("--mode", choices=["predict", "measure", "compare"], required=True)
    ap.add_argument("--model-json", default=str(_HERE.parent / "calibration_f1" / "fitted_f1_model.json"))
    ap.add_argument("--out-dir", default=str(_HERE / "runs" / "latest"))
    ap.add_argument("--cases", default="", help="逗号分隔的 cid 子集，留空跑全部 31 个用例")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--active", type=int, default=10)
    ap.add_argument("--pool-mb", type=int, default=1536)
    ap.add_argument("--allow-unhealthy", action="store_true")
    args = ap.parse_args()

    if args.mode == "predict":
        run_predict(args)
    elif args.mode == "measure":
        run_measure(args)
    elif args.mode == "compare":
        run_compare(args)


if __name__ == "__main__":
    main()
