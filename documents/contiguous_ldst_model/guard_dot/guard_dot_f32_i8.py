#!/usr/bin/env python3
"""FP32 (ieee / tf32) & INT8 Dot Load/Store Guard Suite (16 kernels x 4 routes = 64 routes).

Covers D1/D2/D3 dot-adjacent contiguous memory scenarios on Ascend 950PR for:
  - f32 (input_precision="ieee" default & "tf32"->hf32): 8 cases x 4 routes = 32 routes
  - int8 (i8 x i8 -> i32, plus dequant+bias+relu epilogue): 8 cases x 4 routes = 32 routes

Every kernel is numerically verified against PyTorch before timing, then measured
with exact NPU Profiler (batched capture, reps=7, both hot & cold), and evaluated
against the current C++ costmodel (before/after calibration comparison).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import statistics
from pathlib import Path
from typing import Dict, List

import acl
_ = acl.get_soc_name()
import torch
import torch_npu
import triton
import triton.language as tl
from triton.runtime import driver


# ---------------------------------------------------------------------------
# FP32 Kernels (PREC: 0 = ieee/default, 1 = tf32/hf32)
# ---------------------------------------------------------------------------

@triton.jit
def k_dfi_f32_sl(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    if PREC == 1:
        c = tl.dot(a, b, input_precision="tf32")
    else:
        c = tl.dot(a, b, input_precision="ieee")
    tl.store(c_ptr + slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], c)


@triton.jit
def k_dfi_f32_dual_store(a_ptr, b_ptr, c0_ptr, c1_ptr, slot, sa, sb, sc,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    if PREC == 1:
        c = tl.dot(a, b, input_precision="tf32")
    else:
        c = tl.dot(a, b, input_precision="ieee")
    off = slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :]
    tl.store(c0_ptr + off, c)
    tl.store(c1_ptr + off, c)


@triton.jit
def k_dfi_f32_kloop_fresh(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
                          K_TILES: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                          PREC: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    base_a = slot * sa + pid * K_TILES * BM * BK
    base_b = slot * sb + pid * K_TILES * BK * BN
    for k in range(0, K_TILES):
        a = tl.load(a_ptr + base_a + k * BM * BK + rm[:, None] * BK + rk[None, :])
        b = tl.load(b_ptr + base_b + k * BK * BN + rk[:, None] * BN + rn[None, :])
        if PREC == 1:
            acc = tl.dot(a, b, acc, input_precision="tf32")
        else:
            acc = tl.dot(a, b, acc, input_precision="ieee")
    tl.store(c_ptr + slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], acc)


@triton.jit
def k_dfi_f32_kloop_hoistb(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
                           K_TILES: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                           PREC: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    b = tl.load(b_ptr + slot * sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    base_a = slot * sa + pid * K_TILES * BM * BK
    for k in range(0, K_TILES):
        a = tl.load(a_ptr + base_a + k * BM * BK + rm[:, None] * BK + rk[None, :])
        if PREC == 1:
            acc = tl.dot(a, b, acc, input_precision="tf32")
        else:
            acc = tl.dot(a, b, acc, input_precision="ieee")
    tl.store(c_ptr + slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], acc)


@triton.jit
def k_dfi_f32_epi_bias(a_ptr, b_ptr, bias_ptr, c_ptr, slot, sa, sb, sc,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    if PREC == 1:
        c = tl.dot(a, b, input_precision="tf32")
    else:
        c = tl.dot(a, b, input_precision="ieee")
    off = slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :]
    bias = tl.load(bias_ptr + off)
    y = tl.maximum(c * 0.5 + bias, 0.0)
    tl.store(c_ptr + off, y)


@triton.jit
def k_dfi_f32_kloop_epi_bias(a_ptr, b_ptr, bias_ptr, c_ptr, slot, sa, sb, sc,
                             K_TILES: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                             PREC: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    base_a = slot * sa + pid * K_TILES * BM * BK
    base_b = slot * sb + pid * K_TILES * BK * BN
    for k in range(0, K_TILES):
        a = tl.load(a_ptr + base_a + k * BM * BK + rm[:, None] * BK + rk[None, :])
        b = tl.load(b_ptr + base_b + k * BK * BN + rk[:, None] * BN + rn[None, :])
        if PREC == 1:
            acc = tl.dot(a, b, acc, input_precision="tf32")
        else:
            acc = tl.dot(a, b, acc, input_precision="ieee")
    off = slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :]
    bias = tl.load(bias_ptr + off)
    y = tl.maximum(acc * 0.5 + bias, 0.0)
    tl.store(c_ptr + off, y)


# ---------------------------------------------------------------------------
# INT8 Kernels (int8 x int8 -> int32; epilogue dequants i32 -> f32 + bias + relu)
# ---------------------------------------------------------------------------

@triton.jit
def k_dfi_i8_sl(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    c = tl.dot(a, b, out_dtype=tl.int32)
    tl.store(c_ptr + slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], c)


@triton.jit
def k_dfi_i8_dual_store(a_ptr, b_ptr, c0_ptr, c1_ptr, slot, sa, sb, sc,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    c = tl.dot(a, b, out_dtype=tl.int32)
    off = slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :]
    tl.store(c0_ptr + off, c)
    tl.store(c1_ptr + off, c)


@triton.jit
def k_dfi_i8_kloop_fresh(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
                         K_TILES: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    base_a = slot * sa + pid * K_TILES * BM * BK
    base_b = slot * sb + pid * K_TILES * BK * BN
    for k in range(0, K_TILES):
        a = tl.load(a_ptr + base_a + k * BM * BK + rm[:, None] * BK + rk[None, :])
        b = tl.load(b_ptr + base_b + k * BK * BN + rk[:, None] * BN + rn[None, :])
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
    tl.store(c_ptr + slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], acc)


@triton.jit
def k_dfi_i8_kloop_hoistb(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
                          K_TILES: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    b = tl.load(b_ptr + slot * sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    base_a = slot * sa + pid * K_TILES * BM * BK
    for k in range(0, K_TILES):
        a = tl.load(a_ptr + base_a + k * BM * BK + rm[:, None] * BK + rk[None, :])
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
    tl.store(c_ptr + slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], acc)


@triton.jit
def k_dfi_i8_epi_bias(a_ptr, b_ptr, bias_ptr, c_ptr, slot, sa, sb, sc,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    c = tl.dot(a, b, out_dtype=tl.int32).to(tl.float32)
    off = slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :]
    bias = tl.load(bias_ptr + off)
    y = tl.maximum(c * 0.25 + bias, 0.0)
    tl.store(c_ptr + off, y)


@triton.jit
def k_dfi_i8_kloop_epi_bias(a_ptr, b_ptr, bias_ptr, c_ptr, slot, sa, sb, sc,
                            K_TILES: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    base_a = slot * sa + pid * K_TILES * BM * BK
    base_b = slot * sb + pid * K_TILES * BK * BN
    for k in range(0, K_TILES):
        a = tl.load(a_ptr + base_a + k * BM * BK + rm[:, None] * BK + rk[None, :])
        b = tl.load(b_ptr + base_b + k * BK * BN + rk[:, None] * BN + rn[None, :])
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
    off = slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :]
    bias = tl.load(bias_ptr + off)
    y = tl.maximum(acc.to(tl.float32) * 0.25 + bias, 0.0)
    tl.store(c_ptr + off, y)


GUARD_CASES = [
    # (name, scenario, kind, BM, BN, BK, K, dtype, grid)
    # --- FP32 (ieee & tf32) ---
    ("df01_f32_sl_16x16x16_g224",          "D1+D2", "sl",             16, 16, 16, 1, "f32_ieee", 224),
    ("df02_f32_sl_32x32x32_g224",          "D1+D2", "sl",             32, 32, 32, 1, "f32_ieee", 224),
    ("df03_f32_tf32_sl_64x64x32_g224",     "D1+D2", "sl",             64, 64, 32, 1, "f32_tf32", 224),
    ("df04_f32_kloop6_32x32x32_g224",      "D1+D2", "kloop_fresh",    32, 32, 32, 6, "f32_ieee", 224),
    ("df05_f32_tf32_kloop8_hoistb_32x32",  "D1+D2", "kloop_hoistb",   32, 32, 32, 8, "f32_tf32", 224),
    ("df06_f32_epi_bias_32x32x32_g224",    "D3",    "epi_bias_relu",  32, 32, 32, 1, "f32_ieee", 224),
    ("df07_f32_dual_store_32x32x32_g224",  "D2",    "dual_store",     32, 32, 32, 1, "f32_ieee", 224),
    ("df08_f32_kloop4_epi_bias_32x32x32",  "D1+D3", "kloop_epi_bias", 32, 32, 32, 4, "f32_ieee", 224),
    # --- INT8 (i8 x i8 -> i32 / f32 epilogue) ---
    ("di01_i8_sl_16x16x32_g224",           "D1+D2", "sl",             16, 16, 32, 1, "i8",       224),
    ("di02_i8_sl_32x32x32_g224",           "D1+D2", "sl",             32, 32, 32, 1, "i8",       224),
    ("di03_i8_sl_64x64x32_g224",           "D1+D2", "sl",             64, 64, 32, 1, "i8",       224),
    ("di04_i8_kloop8_32x32x32_g224",       "D1+D2", "kloop_fresh",    32, 32, 32, 8, "i8",       224),
    ("di05_i8_kloop6_hoistb_32x32x32",     "D1+D2", "kloop_hoistb",   32, 32, 32, 6, "i8",       224),
    ("di06_i8_epi_bias_32x32x32_g224",     "D3",    "epi_bias_relu",  32, 32, 32, 1, "i8",       224),
    ("di07_i8_dual_store_32x32x32_g224",   "D2",    "dual_store",     32, 32, 32, 1, "i8",       224),
    ("di08_i8_kloop4_epi_bias_32x32x32",   "D1+D3", "kloop_epi_bias", 32, 32, 32, 4, "i8",       224),
]

ROUTES = [
    ("simd", 1),
    ("simt_only", 1),
    ("simt_only", 2),
    ("simt_only", 4),
]


def make_launcher(case_tuple, bufs, vec_cores, cm, fac, auto_dump: str = ""):
    name, scen, kind, BM, BN, BK, K, dtype_s, g = case_tuple
    is_i8 = (dtype_s == "i8")
    prec = 1 if dtype_s == "f32_tf32" else 0
    ba = bufs["a_i8"] if is_i8 else bufs["a_f32"]
    bb = bufs["b_i8"] if is_i8 else bufs["b_f32"]
    is_epi = kind in ("epi_bias_relu", "kloop_epi_bias")
    bc0 = bufs["c0_f32"] if (not is_i8 or is_epi) else bufs["c0_i32"]
    bc1 = bufs["c1_i32"] if is_i8 else bufs["c1_f32"]
    bbias = bufs["bias_f32"]

    sa = max(g * K * BM * BK, 4 * 1024 * 1024)
    sb = max(g * (1 if kind == "kloop_hoistb" else K) * BK * BN, 4 * 1024 * 1024)
    sc = max(g * BM * BN, 2 * 1024 * 1024)

    kw = dict(
        compile_mode="simd_simt" if auto_dump else cm,
        num_warps=4,
        superblock_factor=1 if auto_dump else fac,
        logical_program_count_hint=g,
        physical_vector_core_count_hint=vec_cores,
        auto_simt_scope_mode="auto" if auto_dump else "off",
    )
    if auto_dump:
        kw["auto_simt_scope_dump"] = auto_dump

    prefix = "k_dfi_i8_" if is_i8 else "k_dfi_f32_"
    kmap = {
        "sl": (k_dfi_i8_sl if is_i8 else k_dfi_f32_sl, prefix + "sl"),
        "dual_store": (k_dfi_i8_dual_store if is_i8 else k_dfi_f32_dual_store, prefix + "dual_store"),
        "kloop_fresh": (k_dfi_i8_kloop_fresh if is_i8 else k_dfi_f32_kloop_fresh, prefix + "kloop_fresh"),
        "kloop_hoistb": (k_dfi_i8_kloop_hoistb if is_i8 else k_dfi_f32_kloop_hoistb, prefix + "kloop_hoistb"),
        "epi_bias_relu": (k_dfi_i8_epi_bias if is_i8 else k_dfi_f32_epi_bias, prefix + "epi_bias"),
        "kloop_epi_bias": (k_dfi_i8_kloop_epi_bias if is_i8 else k_dfi_f32_kloop_epi_bias, prefix + "kloop_epi_bias"),
    }
    kfn, kname = kmap[kind]

    def launch(slot: int, compile_only: bool = False):
        if kind == "sl":
            args = (ba, bb, bc0, slot, sa, sb, sc, BM, BN, BK) if is_i8 else (ba, bb, bc0, slot, sa, sb, sc, BM, BN, BK, prec)
        elif kind == "dual_store":
            args = (ba, bb, bc0, bc1, slot, sa, sb, sc, BM, BN, BK) if is_i8 else (ba, bb, bc0, bc1, slot, sa, sb, sc, BM, BN, BK, prec)
        elif kind in ("kloop_fresh", "kloop_hoistb"):
            args = (ba, bb, bc0, slot, sa, sb, sc, K, BM, BN, BK) if is_i8 else (ba, bb, bc0, slot, sa, sb, sc, K, BM, BN, BK, prec)
        elif kind == "epi_bias_relu":
            args = (ba, bb, bbias, bc0, slot, sa, sb, sc, BM, BN, BK) if is_i8 else (ba, bb, bbias, bc0, slot, sa, sb, sc, BM, BN, BK, prec)
        elif kind == "kloop_epi_bias":
            args = (ba, bb, bbias, bc0, slot, sa, sb, sc, K, BM, BN, BK) if is_i8 else (ba, bb, bbias, bc0, slot, sa, sb, sc, K, BM, BN, BK, prec)
        else:
            raise ValueError(kind)
        if compile_only:
            kfn.warmup(*args, grid=(g,), **kw)
        else:
            kfn[(g,)](*args, **kw)

    return kname, launch


def verify_correctness(case_tuple, bufs, vec_cores):
    name, scen, kind, BM, BN, BK, K, dtype_s, g = case_tuple
    is_i8 = (dtype_s == "i8")
    ba = bufs["a_i8"] if is_i8 else bufs["a_f32"]
    bb = bufs["b_i8"] if is_i8 else bufs["b_f32"]
    is_epi = kind in ("epi_bias_relu", "kloop_epi_bias")
    bc0 = bufs["c0_f32"] if (not is_i8 or is_epi) else bufs["c0_i32"]
    bbias = bufs["bias_f32"]
    sa = max(g * K * BM * BK, 4 * 1024 * 1024)
    sb = max(g * (1 if kind == "kloop_hoistb" else K) * BK * BN, 4 * 1024 * 1024)
    sc = max(g * BM * BN, 2 * 1024 * 1024)
    slot = 3

    if kind in ("kloop_fresh", "kloop_epi_bias"):
        ref = torch.zeros((BM, BN), dtype=torch.float32, device="npu")
        for k in range(K):
            a = ba[slot * sa + k * BM * BK : slot * sa + (k + 1) * BM * BK].view(BM, BK).float()
            b = bb[slot * sb + k * BK * BN : slot * sb + (k + 1) * BK * BN].view(BK, BN).float()
            ref += a @ b
    elif kind == "kloop_hoistb":
        b = bb[slot * sb : slot * sb + BK * BN].view(BK, BN).float()
        ref = torch.zeros((BM, BN), dtype=torch.float32, device="npu")
        for k in range(K):
            a = ba[slot * sa + k * BM * BK : slot * sa + (k + 1) * BM * BK].view(BM, BK).float()
            ref += a @ b
    else:
        a = ba[slot * sa : slot * sa + BM * BK].view(BM, BK).float()
        b = bb[slot * sb : slot * sb + BK * BN].view(BK, BN).float()
        ref = a @ b

    if is_epi:
        bi = bbias[slot * sc : slot * sc + BM * BN].view(BM, BN).float()
        scale = 0.25 if is_i8 else 0.5
        ref = torch.clamp(ref * scale + bi, min=0.0)

    for cm, fac in [("simd", 1), ("simt_only", 1)]:
        _, fn = make_launcher(case_tuple, bufs, vec_cores, cm, fac)
        bc0[slot * sc : slot * sc + BM * BN].zero_()
        fn(slot)
        torch.npu.synchronize()
        got = bc0[slot * sc : slot * sc + BM * BN].view(BM, BN).float()
        max_diff = float((got - ref).abs().max())
        tol = 0.05 if dtype_s != "f32_tf32" else 0.20
        if max_diff > tol:
            raise AssertionError(f"{name} {cm} max_diff={max_diff:.4f} > {tol}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("measure", "eval_cpp", "both"), default="both")
    parser.add_argument("--residency", default="hot,cold")
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--meas-json", type=Path)
    args = parser.parse_args()

    vec_cores = int(driver.active.utils.get_device_properties(torch.npu.current_device())["num_vectorcore"])
    args.out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    bufs = {
        "a_f32": torch.randn((96 * 1024 * 1024,), dtype=torch.float32, device="npu") * 0.25,
        "b_f32": torch.randn((96 * 1024 * 1024,), dtype=torch.float32, device="npu") * 0.25,
        "a_i8": torch.randint(-4, 5, (96 * 1024 * 1024,), dtype=torch.int8, device="npu"),
        "b_i8": torch.randint(-4, 5, (96 * 1024 * 1024,), dtype=torch.int8, device="npu"),
        "c0_f32": torch.empty((48 * 1024 * 1024,), dtype=torch.float32, device="npu"),
        "c1_f32": torch.empty((48 * 1024 * 1024,), dtype=torch.float32, device="npu"),
        "c0_i32": torch.empty((48 * 1024 * 1024,), dtype=torch.int32, device="npu"),
        "c1_i32": torch.empty((48 * 1024 * 1024,), dtype=torch.int32, device="npu"),
        "bias_f32": torch.randn((48 * 1024 * 1024,), dtype=torch.float32, device="npu") * 0.25,
    }
    torch.npu.synchronize()

    meas_path = args.meas_json or (args.out_dir / "dot_f32_i8_guards_measured.json")
    residencies = [r.strip() for r in args.residency.split(",") if r.strip()]

    if args.mode in ("measure", "both"):
        print(f"Verifying numerical correctness for all {len(GUARD_CASES)} f32/int8 guard cases...", flush=True)
        for ct in GUARD_CASES:
            verify_correctness(ct, bufs, vec_cores)
            print(f"  [PASS] {ct[0]}", flush=True)

        results = []
        for res_mode in residencies:
            cold = (res_mode == "cold")
            jobs = []
            for ct in GUARD_CASES:
                for cm, fac in ROUTES:
                    kname, fn = make_launcher(ct, bufs, vec_cores, cm, fac)
                    fn(3)
                    torch.npu.synchronize()
                    if not cold:
                        for _ in range(2):
                            fn(3)
                        torch.npu.synchronize()
                    jobs.append((ct, cm, fac, kname, fn))

            if cold:
                scrub = torch.empty((48 * 1024 * 1024,), dtype=torch.float32, device="npu")
                scrub.fill_(1.0)
                torch.npu.synchronize()

            pdir = args.out_dir / f"prof_{res_mode}"
            if pdir.exists():
                shutil.rmtree(pdir)
            pdir.mkdir(parents=True, exist_ok=True)
            exp_cfg = torch_npu.profiler._ExperimentalConfig(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level0,
            )
            launch_plan = []
            n_slots = 12
            with torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.NPU],
                experimental_config=exp_cfg,
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(pdir)),
            ):
                slot_cursor = 3
                for idx, (ct, cm, fac, kname, fn) in enumerate(jobs):
                    for _ in range(args.reps):
                        if cold:
                            while (slot_cursor % n_slots) in (0, 1) or (slot_cursor % n_slots) % 16 == 0:
                                slot_cursor += 1
                            s = slot_cursor % n_slots
                            slot_cursor += 1
                        else:
                            s = 3
                        fn(s)
                        launch_plan.append((idx, kname))
                torch.npu.synchronize()

            csvs = list(pdir.rglob("kernel_details.csv"))
            rows = []
            with open(csvs[0]) as f:
                for row in csv.DictReader(f):
                    nm = row.get("Name", "")
                    if nm.startswith("k_dfi_"):
                        for col in ("Duration(us)", "Task Duration(us)", "Duration"):
                            if col in row and row[col]:
                                rows.append((nm, float(row[col])))
                                break
            assert len(rows) == len(launch_plan), f"Mismatch {len(rows)} vs {len(launch_plan)}"
            per_job: Dict[int, List[float]] = {i: [] for i in range(len(jobs))}
            for (nm, dur), (idx, kname) in zip(rows, launch_plan):
                assert nm.startswith(kname), f"Order mismatch {nm} vs {kname}"
                per_job[idx].append(dur)

            for idx, (ct, cm, fac, kname, _) in enumerate(jobs):
                durs = sorted(per_job[idx])
                name, scen, kind, BM, BN, BK, K, dtype_s, g = ct
                results.append({
                    "case": name, "scenario": scen, "kind": kind,
                    "BM": BM, "BN": BN, "BK": BK, "K": K, "dtype": dtype_s, "grid": g,
                    "residency": res_mode,
                    "route": "simd" if cm == "simd" else f"simt_f{fac}",
                    "mode": "simd" if cm == "simd" else "simt",
                    "factor": fac,
                    "median_us": round(statistics.median(durs), 4),
                    "min_us": round(durs[0], 4),
                    "max_us": round(durs[-1], 4),
                    "samples_us": [round(x, 4) for x in durs],
                })
            print(f"[MEAS {res_mode}] {len(jobs)}/{len(GUARD_CASES)*len(ROUTES)} routes captured cleanly!", flush=True)

        meas_path.write_text(json.dumps(results, indent=2))
        print(f"Saved {meas_path} ({len(results)} records)", flush=True)

    if args.mode in ("eval_cpp", "both"):
        meas = json.loads(meas_path.read_text())
        meas_map = {(r["case"], r["residency"], r["route"]): r["median_us"] for r in meas}

        for res_mode in residencies:
            os.environ["ASCEND_COSTMODEL_CONTIGUOUS_RESIDENCY"] = res_mode
            print(f"\n================ C++ F32/INT8 DOT GUARD EVAL ({res_mode.upper()}) ================")
            print(f"{'Case':36s} | {'Dtype':8s} | {'Route':7s} | {'Meas(us)':>8s} | {'Pred(us)':>8s} | {'Err':>7s} | {'<10%':>4s}")
            print("-" * 96)
            rows_out = []
            for ct in GUARD_CASES:
                name, scen, _, _, _, _, _, dtype_s, _ = ct
                rep = args.out_dir / f"{name}_{res_mode}.route.json"
                if rep.exists():
                    rep.unlink()
                _, fn = make_launcher(ct, bufs, vec_cores, "simd_simt", 1, auto_dump=str(rep))
                fn(3, compile_only=True)
                r = json.loads(rep.read_text())
                sm = r.get("stage_model", {})
                cands = r.get("candidate_elapsed_costs") or {}
                fr = sm.get("all_simt_factor_routes", {})
                brf_scores = (r.get("backend_resource_feedback") or {}).get("base_stage_model_scores") or {}
                min_fr = min((fv.get("total_system_cycles", 1e18) for fv in fr.values() if isinstance(fv, dict) and fv.get("legal")), default=0.0)
                b_simt = (cands.get("all_simt_only", 0.0) - min_fr) if min_fr < 1e17 else 0.0
                for route_name, fac in [("simd", 1), ("simt_f1", 1), ("simt_f2", 2), ("simt_f4", 4)]:
                    m = meas_map.get((name, res_mode, route_name))
                    if m is None:
                        continue
                    if route_name == "simd":
                        p = cands.get("all_simd", 0.0) / 1000.0
                        legal = True
                    else:
                        fv = fr.get(str(fac), {})
                        if isinstance(fv, dict) and fv.get("total_system_cycles") is not None:
                            p = (fv.get("total_system_cycles", 0.0) + b_simt) / 1000.0
                            legal = True
                        elif str(fac) in brf_scores:
                            p = (float(brf_scores[str(fac)]) + b_simt) / 1000.0
                            legal = True
                        else:
                            p = None
                            legal = False
                    if not legal:
                        print(f"{name:36s} | {dtype_s:8s} | {route_name:7s} | {m:8.3f} | {'PRUNED':>8s} | {'  N/A  ':>7s} | SKIP")
                        continue
                    err = 100.0 * (p - m) / m
                    ok = abs(err) < 10.0
                    print(f"{name:36s} | {dtype_s:8s} | {route_name:7s} | {m:8.3f} | {p:8.3f} | {err:+6.2f}% | {'PASS' if ok else 'FAIL'}")
                    rows_out.append({
                        "case": name, "scenario": scen, "dtype": dtype_s, "residency": res_mode,
                        "route": route_name, "meas_us": m, "pred_us": round(p, 4),
                        "err_pct": round(err, 2), "pass_10": ok,
                    })
            print("-" * 96)
            for grp_name, pred in [(f"ALL ({len(rows_out)})", lambda x: True),
                                   ("FP32", lambda x: x["dtype"].startswith("f32")),
                                   ("INT8", lambda x: x["dtype"] == "i8")]:
                sub = [x for x in rows_out if pred(x)]
                es = sorted(abs(x["err_pct"]) for x in sub)
                pc = sum(1 for x in sub if x["pass_10"])
                print(f"[{res_mode.upper()} {grp_name:9s}] PASS(<10%): {pc}/{len(sub)} ({100*pc/max(1,len(sub)):.1f}%) | "
                      f"MAPE={sum(es)/max(1,len(es)):.2f}% | MedAPE={es[len(es)//2]:.2f}% | Max={es[-1]:.2f}%")
            # Route selection Regret across all 16 cases
            by_case = {}
            for x in rows_out:
                by_case.setdefault(x["case"], []).append(x)
            regs = []
            for cname, rs in by_case.items():
                best_m = min(r["meas_us"] for r in rs)
                pick = min(rs, key=lambda r: r["pred_us"])
                regs.append(100.0 * (pick["meas_us"] - best_m) / best_m)
            exact = sum(1 for r in regs if r < 1e-6)
            print(f"[{res_mode.upper()} REGRET   ] mean={sum(regs)/len(regs):.2f}% | max={max(regs):.2f}% | exact={exact}/{len(regs)}")
            (args.out_dir / f"cpp_dot_f32_i8_guard_{res_mode}.json").write_text(json.dumps(rows_out, indent=2))


if __name__ == "__main__":
    main()
