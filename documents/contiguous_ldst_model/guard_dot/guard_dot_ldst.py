#!/usr/bin/env python3
"""Dot Load/Store Guard Suite (12 diverse kernels x 4 routes = 48 routes).

Covers all 3 dot-adjacent contiguous memory scenarios on Ascend 950PR:
  - D1: GM -> L2 -> L1 -> L0 -> dot (straight-line & K-loop, fresh_ab & hoist_b, fp16 & bf16)
  - D2: dot -> GM direct store (single f32, dual f32, f16 cast, and SIMT F=4 spill)
  - D3: dot -> UB -> vector compute -> GM epilogue (scale+add+relu, bias_load+relu, K-loop+bias+relu)

Every kernel is numerically verified against PyTorch torch.matmul before timing,
then measured with exact NPU Profiler (batched capture, reps=7, both hot & cold).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import statistics
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import acl
_ = acl.get_soc_name()
import torch
import torch_npu
import triton
import triton.language as tl
from triton.runtime import driver


@triton.jit
def k_dg_sl(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    c = tl.dot(a, b)
    tl.store(c_ptr + slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], c)


@triton.jit
def k_dg_sl_f16out(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    c = tl.dot(a, b).to(tl.float16)
    tl.store(c_ptr + slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], c)


@triton.jit
def k_dg_dual_store(a_ptr, b_ptr, c0_ptr, c1_ptr, slot, sa, sb, sc,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    c = tl.dot(a, b)
    off = slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :]
    tl.store(c0_ptr + off, c)
    tl.store(c1_ptr + off, c)


@triton.jit
def k_dg_kloop_fresh(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
                     K_TILES: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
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
        acc = tl.dot(a, b, acc)
    tl.store(c_ptr + slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], acc)


@triton.jit
def k_dg_kloop_hoistb(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
                      K_TILES: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    b = tl.load(b_ptr + slot * sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    base_a = slot * sa + pid * K_TILES * BM * BK
    for k in range(0, K_TILES):
        a = tl.load(a_ptr + base_a + k * BM * BK + rm[:, None] * BK + rk[None, :])
        acc = tl.dot(a, b, acc)
    tl.store(c_ptr + slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], acc)


@triton.jit
def k_dg_epi_relu(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    c = tl.dot(a, b)
    y = tl.maximum(c * 0.5 + 1.0, 0.0)
    tl.store(c_ptr + slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], y)


@triton.jit
def k_dg_epi_bias_relu(a_ptr, b_ptr, bias_ptr, c_ptr, slot, sa, sb, sc,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    c = tl.dot(a, b)
    off = slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :]
    bias = tl.load(bias_ptr + off)
    y = tl.maximum(c * 0.5 + bias, 0.0)
    tl.store(c_ptr + off, y)


@triton.jit
def k_dg_kloop_epi_bias(a_ptr, b_ptr, bias_ptr, c_ptr, slot, sa, sb, sc,
                        K_TILES: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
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
        acc = tl.dot(a, b, acc)
    off = slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :]
    bias = tl.load(bias_ptr + off)
    y = tl.maximum(acc * 0.5 + bias, 0.0)
    tl.store(c_ptr + off, y)


GUARD_CASES = [
    # (name, scenario, kind, BM, BN, BK, K, dtype, grid)
    ("dg01_sl_16x16x16_g224",               "D1+D2", "sl",              16, 16, 16, 1, "fp16", 224),
    ("dg02_sl_32x32x32_g224",               "D1+D2", "sl",              32, 32, 32, 1, "fp16", 224),
    ("dg03_sl_64x32x32_g224",               "D1+D2", "sl",              64, 32, 32, 1, "fp16", 224),
    ("dg04_sl_64x64x32_f16out_g224",        "D1+D2", "sl_f16out",       64, 64, 32, 1, "fp16", 224),
    ("dg05_kloop8_16x16x16_g224",           "D1+D2", "kloop_fresh",     16, 16, 16, 8, "fp16", 224),
    ("dg06_kloop6_32x32x32_hoistb_g224",    "D1+D2", "kloop_hoistb",    32, 32, 32, 6, "fp16", 224),
    ("dg07_kloop8_bf16_32x32x32_g112",      "D1+D2", "kloop_fresh",     32, 32, 32, 8, "bf16", 112),
    ("dg08_d2_dual_store_32x32x32_g224",    "D2",    "dual_store",      32, 32, 32, 1, "fp16", 224),
    ("dg09_d3_epi_relu_32x32x32_g224",      "D3",    "epi_relu",        32, 32, 32, 1, "fp16", 224),
    ("dg10_d3_kloop4_bias_relu_32x32x32",   "D1+D3", "kloop_epi_bias",  32, 32, 32, 4, "fp16", 224),
    ("dg11_d3_epi_bias_16x16x16_g224",      "D3",    "epi_bias_relu",   16, 16, 16, 1, "fp16", 224),
    ("dg12_sl_64x64x32_f32out_g224",        "D1+D2", "sl",              64, 64, 32, 1, "fp16", 224),
]

ROUTES = [
    ("simd", 1),
    ("simt_only", 1),
    ("simt_only", 2),
    ("simt_only", 4),
]


def make_launcher(case_tuple, bufs, vec_cores, cm, fac, auto_dump: str = ""):
    name, scen, kind, BM, BN, BK, K, dtype_s, g = case_tuple
    ba = bufs["a_bf16"] if dtype_s == "bf16" else bufs["a_f16"]
    bb = bufs["b_bf16"] if dtype_s == "bf16" else bufs["b_f16"]
    bc0 = bufs["c0_f16"] if kind == "sl_f16out" else bufs["c0_f32"]
    bc1 = bufs["c1_f32"]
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

    kname_map = {
        "sl": "k_dg_sl",
        "sl_f16out": "k_dg_sl_f16out",
        "dual_store": "k_dg_dual_store",
        "kloop_fresh": "k_dg_kloop_fresh",
        "kloop_hoistb": "k_dg_kloop_hoistb",
        "epi_relu": "k_dg_epi_relu",
        "epi_bias_relu": "k_dg_epi_bias_relu",
        "kloop_epi_bias": "k_dg_kloop_epi_bias",
    }

    def launch(slot: int, compile_only: bool = False):
        if compile_only:
            if kind == "sl":
                k_dg_sl.warmup(ba, bb, bc0, slot, sa, sb, sc, BM, BN, BK, grid=(g,), **kw)
            elif kind == "sl_f16out":
                k_dg_sl_f16out.warmup(ba, bb, bc0, slot, sa, sb, sc, BM, BN, BK, grid=(g,), **kw)
            elif kind == "dual_store":
                k_dg_dual_store.warmup(ba, bb, bc0, bc1, slot, sa, sb, sc, BM, BN, BK, grid=(g,), **kw)
            elif kind == "kloop_fresh":
                k_dg_kloop_fresh.warmup(ba, bb, bc0, slot, sa, sb, sc, K, BM, BN, BK, grid=(g,), **kw)
            elif kind == "kloop_hoistb":
                k_dg_kloop_hoistb.warmup(ba, bb, bc0, slot, sa, sb, sc, K, BM, BN, BK, grid=(g,), **kw)
            elif kind == "epi_relu":
                k_dg_epi_relu.warmup(ba, bb, bc0, slot, sa, sb, sc, BM, BN, BK, grid=(g,), **kw)
            elif kind == "epi_bias_relu":
                k_dg_epi_bias_relu.warmup(ba, bb, bbias, bc0, slot, sa, sb, sc, BM, BN, BK, grid=(g,), **kw)
            elif kind == "kloop_epi_bias":
                k_dg_kloop_epi_bias.warmup(ba, bb, bbias, bc0, slot, sa, sb, sc, K, BM, BN, BK, grid=(g,), **kw)
            else:
                raise ValueError(kind)
            return
        if kind == "sl":
            k_dg_sl[(g,)](ba, bb, bc0, slot, sa, sb, sc, BM, BN, BK, **kw)
        elif kind == "sl_f16out":
            k_dg_sl_f16out[(g,)](ba, bb, bc0, slot, sa, sb, sc, BM, BN, BK, **kw)
        elif kind == "dual_store":
            k_dg_dual_store[(g,)](ba, bb, bc0, bc1, slot, sa, sb, sc, BM, BN, BK, **kw)
        elif kind == "kloop_fresh":
            k_dg_kloop_fresh[(g,)](ba, bb, bc0, slot, sa, sb, sc, K, BM, BN, BK, **kw)
        elif kind == "kloop_hoistb":
            k_dg_kloop_hoistb[(g,)](ba, bb, bc0, slot, sa, sb, sc, K, BM, BN, BK, **kw)
        elif kind == "epi_relu":
            k_dg_epi_relu[(g,)](ba, bb, bc0, slot, sa, sb, sc, BM, BN, BK, **kw)
        elif kind == "epi_bias_relu":
            k_dg_epi_bias_relu[(g,)](ba, bb, bbias, bc0, slot, sa, sb, sc, BM, BN, BK, **kw)
        elif kind == "kloop_epi_bias":
            k_dg_kloop_epi_bias[(g,)](ba, bb, bbias, bc0, slot, sa, sb, sc, K, BM, BN, BK, **kw)
        else:
            raise ValueError(kind)

    return kname_map[kind], launch


def verify_correctness(case_tuple, bufs, vec_cores):
    name, scen, kind, BM, BN, BK, K, dtype_s, g = case_tuple
    ba = bufs["a_bf16"] if dtype_s == "bf16" else bufs["a_f16"]
    bb = bufs["b_bf16"] if dtype_s == "bf16" else bufs["b_f16"]
    bc0 = bufs["c0_f16"] if kind == "sl_f16out" else bufs["c0_f32"]
    bbias = bufs["bias_f32"]
    sa = max(g * K * BM * BK, 4 * 1024 * 1024)
    sb = max(g * (1 if kind == "kloop_hoistb" else K) * BK * BN, 4 * 1024 * 1024)
    sc = max(g * BM * BN, 2 * 1024 * 1024)
    slot = 3
    # Compute PyTorch reference on pid=0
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

    if kind == "epi_relu":
        ref = torch.clamp(ref * 0.5 + 1.0, min=0.0)
    elif kind in ("epi_bias_relu", "kloop_epi_bias"):
        bi = bbias[slot * sc : slot * sc + BM * BN].view(BM, BN).float()
        ref = torch.clamp(ref * 0.5 + bi, min=0.0)
    elif kind == "sl_f16out":
        ref = ref.to(torch.float16).float()

    # Check both simd and simt_only F=1
    for cm, fac in [("simd", 1), ("simt_only", 1)]:
        _, fn = make_launcher(case_tuple, bufs, vec_cores, cm, fac)
        bc0[slot * sc : slot * sc + BM * BN].zero_()
        fn(slot)
        torch.npu.synchronize()
        got = bc0[slot * sc : slot * sc + BM * BN].view(BM, BN).float()
        max_diff = float((got - ref).abs().max())
        tol = 0.25 if dtype_s == "bf16" else 0.10
        if max_diff > tol:
            raise AssertionError(f"{name} {cm} max_diff={max_diff:.4f} > {tol}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("measure", "eval_cpp"), default="measure")
    parser.add_argument("--residency", default="hot,cold")
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--meas-json", type=Path)
    args = parser.parse_args()

    vec_cores = int(driver.active.utils.get_device_properties(torch.npu.current_device())["num_vectorcore"])
    args.out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    a_f16 = torch.randn((96 * 1024 * 1024,), dtype=torch.float16, device="npu") * 0.25
    b_f16 = torch.randn((96 * 1024 * 1024,), dtype=torch.float16, device="npu") * 0.25
    bufs = {
        "a_f16": a_f16,
        "b_f16": b_f16,
        "a_bf16": a_f16.to(torch.bfloat16),
        "b_bf16": b_f16.to(torch.bfloat16),
        "c0_f32": torch.empty((48 * 1024 * 1024,), dtype=torch.float32, device="npu"),
        "c1_f32": torch.empty((48 * 1024 * 1024,), dtype=torch.float32, device="npu"),
        "bias_f32": torch.randn((48 * 1024 * 1024,), dtype=torch.float32, device="npu") * 0.25,
        "c0_f16": torch.empty((48 * 1024 * 1024,), dtype=torch.float16, device="npu"),
    }
    torch.npu.synchronize()

    if args.mode == "measure":
        print("Verifying numerical correctness for all 12 guard cases...", flush=True)
        for ct in GUARD_CASES:
            verify_correctness(ct, bufs, vec_cores)
            print(f"  [PASS] {ct[0]}", flush=True)

        residencies = [r.strip() for r in args.residency.split(",") if r.strip()]
        results = []
        for res_mode in residencies:
            cold = (res_mode == "cold")
            # Warmup all 48 routes with slot=3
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
                    if nm.startswith("k_dg_"):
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
            print(f"[MEAS {res_mode}] {len(jobs)}/48 routes captured cleanly!", flush=True)

        out_p = args.out_dir / "dot_guards_measured.json"
        out_p.write_text(json.dumps(results, indent=2))
        print(f"Saved {out_p} ({len(results)} records)", flush=True)

    else:
        # eval_cpp mode: dump route.json for each guard case in both hot & cold env modes and compare vs measured!
        meas = json.loads(args.meas_json.read_text())
        meas_map = {(r["case"], r["residency"], r["route"]): r["median_us"] for r in meas}
        residencies = [r.strip() for r in args.residency.split(",") if r.strip()]

        for res_mode in residencies:
            os.environ["ASCEND_COSTMODEL_CONTIGUOUS_RESIDENCY"] = res_mode
            errs = []
            pass_cnt = 0
            tot_cnt = 0
            print(f"\n================ C++ DOT GUARD EVAL ({res_mode.upper()}) ================")
            print(f"{'Case':34s} | {'Scen':5s} | {'Route':7s} | {'Meas(us)':>8s} | {'Pred(us)':>8s} | {'Err':>7s} | {'<10%':>4s}")
            print("-" * 92)
            rows_out = []
            for ct in GUARD_CASES:
                name, scen = ct[0], ct[1]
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
                    else:
                        fv = fr.get(str(fac), {})
                        if isinstance(fv, dict) and fv.get("total_system_cycles") is not None:
                            p = (fv.get("total_system_cycles", 0.0) + b_simt) / 1000.0
                        elif str(fac) in brf_scores:
                            p = (float(brf_scores[str(fac)]) + b_simt) / 1000.0
                        else:
                            p = 0.0
                    err = 100.0 * (p - m) / m
                    ok = abs(err) < 10.0
                    errs.append(abs(err))
                    tot_cnt += 1
                    if ok:
                        pass_cnt += 1
                    print(f"{name:34s} | {scen:5s} | {route_name:7s} | {m:8.3f} | {p:8.3f} | {err:+6.2f}% | {'PASS' if ok else 'FAIL'}")
                    rows_out.append({
                        "case": name, "scenario": scen, "residency": res_mode,
                        "route": route_name, "meas_us": m, "pred_us": round(p, 4),
                        "err_pct": round(err, 2), "pass_10": ok,
                    })
            errs.sort()
            print("-" * 92)
            print(f"[{res_mode.upper()}] PASS(<10%): {pass_cnt}/{tot_cnt} ({100*pass_cnt/max(1,tot_cnt):.1f}%) | "
                  f"MAPE={sum(errs)/max(1,len(errs)):.2f}% | MedAPE={errs[len(errs)//2]:.2f}% | Max={errs[-1]:.2f}%")
            (args.out_dir / f"cpp_dot_guard_{res_mode}.json").write_text(json.dumps(rows_out, indent=2))


if __name__ == "__main__":
    main()
