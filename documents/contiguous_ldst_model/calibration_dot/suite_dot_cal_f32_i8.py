#!/usr/bin/env python3
"""FP32 (ieee & tf32/hf32) + INT8 Dot-adjacent contiguous load/store calibration suite.

Measures exact NPU Profiler whole-kernel durations (us) via paired-difference
microbenchmarks for both SIMD (Cube AIC + Vector AIV) and SIMT (F=1, 2, 4, W=4/8/16):
  - D1: GM -> L2 -> L1 -> L0 -> dot (straight-line & K-loop; hoist_ab / hoist_b / fresh_ab)
  - D2: dot -> GM direct store (st1 / st2)
  - D3: dot -> UB -> vector compute -> GM epilogue (epi_relu / epi_bias_relu / kloop8_epi_bias)
  - D4: grid scaling (1, 28, 56, 112, 224, 448) and warp scaling (W=4, 8, 16)
"""

from __future__ import annotations

import argparse
import csv
import json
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


# ---------------------------------------------------------------------------
# FP32 Kernels (PREC: 0 = ieee, 1 = tf32/hf32)
# ---------------------------------------------------------------------------

@triton.jit
def k_cf32_hoist_ab(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
                    K_TILES: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                    PREC: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K_TILES):
        if PREC == 1:
            acc = tl.dot(a, b, acc, input_precision="tf32")
        else:
            acc = tl.dot(a, b, acc, input_precision="ieee")
    tl.store(c_ptr + slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], acc)


@triton.jit
def k_cf32_hoist_b(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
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
def k_cf32_fresh_ab(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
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
def k_cf32_st1(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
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
def k_cf32_st2(a_ptr, b_ptr, c0_ptr, c1_ptr, slot, sa, sb, sc,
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
def k_cf32_epi_relu(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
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
    y = tl.maximum(c * 0.5 + 1.0, 0.0)
    tl.store(c_ptr + slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], y)


@triton.jit
def k_cf32_epi_bias(a_ptr, b_ptr, bias_ptr, c_ptr, slot, sa, sb, sc,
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
def k_cf32_kloop_epi_bias(a_ptr, b_ptr, bias_ptr, c_ptr, slot, sa, sb, sc,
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
# INT8 Kernels (i8 x i8 -> i32, epilogue dequants to f32 + bias + relu)
# ---------------------------------------------------------------------------

@triton.jit
def k_ci8_hoist_ab(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
                   K_TILES: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for _ in range(0, K_TILES):
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
    tl.store(c_ptr + slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], acc)


@triton.jit
def k_ci8_hoist_b(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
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
def k_ci8_fresh_ab(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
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
def k_ci8_st1(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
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
def k_ci8_st2(a_ptr, b_ptr, c0_ptr, c1_ptr, slot, sa, sb, sc,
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
def k_ci8_epi_relu(a_ptr, b_ptr, c_ptr, slot, sa, sb, sc,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    c = tl.dot(a, b, out_dtype=tl.int32).to(tl.float32)
    y = tl.maximum(c * 0.25 + 1.0, 0.0)
    tl.store(c_ptr + slot * sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], y)


@triton.jit
def k_ci8_epi_bias(a_ptr, b_ptr, bias_ptr, c_ptr, slot, sa, sb, sc,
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
def k_ci8_kloop_epi_bias(a_ptr, b_ptr, bias_ptr, c_ptr, slot, sa, sb, sc,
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


def batched_profile_jobs(
    jobs: List[Tuple[dict, Callable[[int], None]]],
    reps: int,
    cold: bool,
    n_slots: int,
    prof_dir: Path,
) -> List[dict]:
    valid_jobs: List[Tuple[dict, Callable[[int], None] | None]] = []
    for meta, fn in jobs:
        try:
            fn(3)
            torch.npu.synchronize()
            if not cold:
                for _ in range(2):
                    fn(3)
                torch.npu.synchronize()
            valid_jobs.append((meta, fn))
        except Exception as e:
            meta["status"] = f"ERR: {str(e).splitlines()[0][:140]}"
            valid_jobs.append((meta, None))

    run_jobs = [(m, fn) for m, fn in valid_jobs if fn is not None]
    n_err = len(valid_jobs) - len(run_jobs)
    if n_err > 0:
        print(f"  [WARN] {n_err}/{len(valid_jobs)} jobs failed warmup in {prof_dir.name}", flush=True)
    if not run_jobs:
        return [m for m, _ in valid_jobs]

    per_job: Dict[int, List[float]] = {i: [] for i in range(len(run_jobs))}
    chunk_size = 36
    exp_cfg = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level0,
    )
    for c_start in range(0, len(run_jobs), chunk_size):
        chunk = run_jobs[c_start : c_start + chunk_size]
        if cold:
            scrub = torch.empty((48 * 1024 * 1024,), dtype=torch.float32, device="npu")
            scrub.fill_(1.0)
            torch.npu.synchronize()

        cdir = prof_dir / f"chunk_{c_start}"
        csvs = []
        for attempt in range(3):
            if cdir.exists():
                shutil.rmtree(cdir)
            cdir.mkdir(parents=True, exist_ok=True)
            launch_plan = []
            with torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.NPU],
                experimental_config=exp_cfg,
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(cdir)),
            ):
                slot_cursor = 3
                for offset, (meta, fn) in enumerate(chunk):
                    idx = c_start + offset
                    kprefix = meta["kernel"]
                    for _ in range(reps):
                        if cold:
                            while (slot_cursor % n_slots) in (0, 1) or (slot_cursor % n_slots) % 16 == 0:
                                slot_cursor += 1
                            s = slot_cursor % n_slots
                            slot_cursor += 1
                        else:
                            s = 3
                        fn(s)
                        launch_plan.append((idx, kprefix))
                torch.npu.synchronize()

            csvs = list(cdir.rglob("kernel_details.csv"))
            if csvs:
                break
            print(f"  [RETRY {attempt+1}/3] No kernel_details.csv in {cdir}, retrying chunk...", flush=True)
            time.sleep(2.0)
        if not csvs:
            raise RuntimeError(f"No kernel_details.csv under {cdir} after 3 attempts")
        rows = []
        with open(csvs[0]) as f:
            for row in csv.DictReader(f):
                name = row.get("Name", "")
                if name.startswith("k_cf32_") or name.startswith("k_ci8_"):
                    for col in ("Duration(us)", "Task Duration(us)", "Duration"):
                        if col in row and row[col]:
                            rows.append((name, float(row[col])))
                            break
        shutil.rmtree(cdir, ignore_errors=True)
        if len(rows) != len(launch_plan):
            raise RuntimeError(f"Profiler mismatch in {cdir}: {len(rows)} vs {len(launch_plan)}")

        for (name, dur), (idx, kprefix) in zip(rows, launch_plan):
            if not name.startswith(kprefix):
                raise RuntimeError(f"Order mismatch: {name} vs {kprefix}")
            per_job[idx].append(dur)

    results = []
    run_idx = 0
    for meta, fn in valid_jobs:
        if fn is None:
            results.append(meta)
        else:
            durs = sorted(per_job[run_idx])
            run_idx += 1
            meta["status"] = "OK"
            meta["samples_us"] = [round(x, 4) for x in durs]
            meta["median_us"] = round(statistics.median(durs), 4)
            meta["min_us"] = round(durs[0], 4)
            meta["max_us"] = round(durs[-1], 4)
            results.append(meta)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtypes", default="f32_ieee,f32_tf32,i8")
    parser.add_argument("--residency", default="hot,cold")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--prof-root", type=Path, default=Path("/tmp/dot_cal_f32_i8_prof"))
    args = parser.parse_args()

    dtypes = [d.strip() for d in args.dtypes.split(",") if d.strip()]
    residencies = [r.strip() for r in args.residency.split(",") if r.strip()]
    vec_cores = int(driver.active.utils.get_device_properties(torch.npu.current_device())["num_vectorcore"])
    print(f"Device vec_cores={vec_cores} dtypes={dtypes} residencies={residencies}", flush=True)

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

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    if args.out_jsonl.exists():
        with open(args.out_jsonl) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("status") == "OK":
                    seen.add((r["dtype"], r["suite"], r["residency"], r["variant"],
                              r["BM"], r["BN"], r["BK"], r["K"], r["grid"],
                              r["mode"], r["factor"], r["num_warps"]))
    print(f"Resume mode: {len(seen)} OK records already in {args.out_jsonl}", flush=True)
    total_ok = len(seen)

    def run_batch(batch_name: str, jobs: List[Tuple[dict, Callable[[int], None]]], cold: bool, n_slots: int = 12):
        nonlocal total_ok
        todo = []
        for meta, fn in jobs:
            key = (meta["dtype"], meta["suite"], meta["residency"], meta["variant"],
                   meta["BM"], meta["BN"], meta["BK"], meta["K"], meta["grid"],
                   meta["mode"], meta["factor"], meta["num_warps"])
            if key not in seen:
                todo.append((meta, fn))
        if not todo:
            print(f"[BATCH {batch_name}] skipped (all {len(jobs)} already done)", flush=True)
            return
        t0 = time.time()
        res = batched_profile_jobs(todo, args.reps, cold, n_slots, args.prof_root / batch_name)
        dt = time.time() - t0
        ok = sum(1 for r in res if r.get("status") == "OK")
        total_ok += ok
        print(f"[BATCH {batch_name}] {ok}/{len(res)} OK in {dt:.1f}s (total={total_ok})", flush=True)
        with open(args.out_jsonl, "a") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")

    def make_launch(dtype_s: str, variant: str, BM: int, BN: int, BK: int, K: int, g: int, cm: str, fac: int, nw: int):
        is_i8 = (dtype_s == "i8")
        prec = 1 if dtype_s == "f32_tf32" else 0
        ba = bufs["a_i8"] if is_i8 else bufs["a_f32"]
        bb = bufs["b_i8"] if is_i8 else bufs["b_f32"]
        is_epi = variant in ("epi_relu", "epi_bias_relu", "kloop8_epi_bias")
        bc0 = bufs["c0_f32"] if (not is_i8 or is_epi) else bufs["c0_i32"]
        bc1 = bufs["c1_i32"] if is_i8 else bufs["c1_f32"]
        bbias = bufs["bias_f32"]
        sa = max(g * K * BM * BK, 4 * 1024 * 1024)
        sb = max(g * (1 if variant == "hoist_b" else K) * BK * BN, 4 * 1024 * 1024)
        sc = max(g * BM * BN, 2 * 1024 * 1024)
        kw = dict(compile_mode=cm, num_warps=nw, superblock_factor=fac,
                  logical_program_count_hint=g, physical_vector_core_count_hint=vec_cores,
                  auto_simt_scope_mode="off")

        if is_i8:
            if variant == "hoist_ab":
                kfn, kn = k_ci8_hoist_ab, "k_ci8_hoist_ab"
                fn = lambda s: kfn[(g,)](ba, bb, bc0, s, sa, sb, sc, K, BM, BN, BK, **kw)
            elif variant == "hoist_b":
                kfn, kn = k_ci8_hoist_b, "k_ci8_hoist_b"
                fn = lambda s: kfn[(g,)](ba, bb, bc0, s, sa, sb, sc, K, BM, BN, BK, **kw)
            elif variant == "fresh_ab":
                kfn, kn = k_ci8_fresh_ab, "k_ci8_fresh_ab"
                fn = lambda s: kfn[(g,)](ba, bb, bc0, s, sa, sb, sc, K, BM, BN, BK, **kw)
            elif variant == "st1":
                kfn, kn = k_ci8_st1, "k_ci8_st1"
                fn = lambda s: kfn[(g,)](ba, bb, bc0, s, sa, sb, sc, BM, BN, BK, **kw)
            elif variant == "st2":
                kfn, kn = k_ci8_st2, "k_ci8_st2"
                fn = lambda s: kfn[(g,)](ba, bb, bc0, bc1, s, sa, sb, sc, BM, BN, BK, **kw)
            elif variant == "epi_relu":
                kfn, kn = k_ci8_epi_relu, "k_ci8_epi_relu"
                fn = lambda s: kfn[(g,)](ba, bb, bc0, s, sa, sb, sc, BM, BN, BK, **kw)
            elif variant == "epi_bias_relu":
                kfn, kn = k_ci8_epi_bias, "k_ci8_epi_bias"
                fn = lambda s: kfn[(g,)](ba, bb, bbias, bc0, s, sa, sb, sc, BM, BN, BK, **kw)
            elif variant == "kloop8_epi_bias":
                kfn, kn = k_ci8_kloop_epi_bias, "k_ci8_kloop_epi_bias"
                fn = lambda s: kfn[(g,)](ba, bb, bbias, bc0, s, sa, sb, sc, K, BM, BN, BK, **kw)
            else:
                raise ValueError(variant)
        else:
            if variant == "hoist_ab":
                kfn, kn = k_cf32_hoist_ab, "k_cf32_hoist_ab"
                fn = lambda s: kfn[(g,)](ba, bb, bc0, s, sa, sb, sc, K, BM, BN, BK, prec, **kw)
            elif variant == "hoist_b":
                kfn, kn = k_cf32_hoist_b, "k_cf32_hoist_b"
                fn = lambda s: kfn[(g,)](ba, bb, bc0, s, sa, sb, sc, K, BM, BN, BK, prec, **kw)
            elif variant == "fresh_ab":
                kfn, kn = k_cf32_fresh_ab, "k_cf32_fresh_ab"
                fn = lambda s: kfn[(g,)](ba, bb, bc0, s, sa, sb, sc, K, BM, BN, BK, prec, **kw)
            elif variant == "st1":
                kfn, kn = k_cf32_st1, "k_cf32_st1"
                fn = lambda s: kfn[(g,)](ba, bb, bc0, s, sa, sb, sc, BM, BN, BK, prec, **kw)
            elif variant == "st2":
                kfn, kn = k_cf32_st2, "k_cf32_st2"
                fn = lambda s: kfn[(g,)](ba, bb, bc0, bc1, s, sa, sb, sc, BM, BN, BK, prec, **kw)
            elif variant == "epi_relu":
                kfn, kn = k_cf32_epi_relu, "k_cf32_epi_relu"
                fn = lambda s: kfn[(g,)](ba, bb, bc0, s, sa, sb, sc, BM, BN, BK, prec, **kw)
            elif variant == "epi_bias_relu":
                kfn, kn = k_cf32_epi_bias, "k_cf32_epi_bias"
                fn = lambda s: kfn[(g,)](ba, bb, bbias, bc0, s, sa, sb, sc, BM, BN, BK, prec, **kw)
            elif variant == "kloop8_epi_bias":
                kfn, kn = k_cf32_kloop_epi_bias, "k_cf32_kloop_epi_bias"
                fn = lambda s: kfn[(g,)](ba, bb, bbias, bc0, s, sa, sb, sc, K, BM, BN, BK, prec, **kw)
            else:
                raise ValueError(variant)
        return kn, fn

    routes4 = [("simd", 1, 4), ("simt_only", 1, 4), ("simt_only", 2, 4), ("simt_only", 4, 4)]

    for dtype_s in dtypes:
        is_i8 = (dtype_s == "i8")
        # Compact, high-leverage shape matrix
        d1_shapes = [
            (16, 16, 32 if is_i8 else 16, (1, 56, 224), (1, 8)),
            (16, 32, 16, (224,), (1, 8)),
            (32, 32, 32, (1, 56, 224), (1, 4, 16)),
            (64, 32, 32, (224,), (1, 4)),
            (64, 64, 32, (1, 56, 224), (1,)),
        ]
        if is_i8:
            d1_shapes.append((16, 16, 16, (56, 224), (1, 8)))

        for res_mode in residencies:
            cold = (res_mode == "cold")
            # --- D1 ---
            jobs = []
            for BM, BN, BK, grids, ks in d1_shapes:
                for g in grids:
                    for K in ks:
                        variants = ("fresh_ab",) if K == 1 else ("hoist_ab", "hoist_b", "fresh_ab")
                        for var in variants:
                            for cm, fac, nw in routes4:
                                kn, fn = make_launch(dtype_s, var, BM, BN, BK, K, g, cm, fac, nw)
                                meta = {
                                    "suite": "d1", "variant": var, "kernel": kn,
                                    "residency": res_mode, "dtype": dtype_s,
                                    "BM": BM, "BN": BN, "BK": BK, "K": K,
                                    "grid": g, "mode": "simd" if cm == "simd" else "simt",
                                    "factor": fac, "num_warps": nw,
                                }
                                jobs.append((meta, fn))
            run_batch(f"{dtype_s}_d1_{res_mode}", jobs, cold, n_slots=12)

            # --- D2 & D3 ---
            jobs = []
            d23_shapes = [(16, 16, 32 if is_i8 else 16), (32, 32, 32), (64, 64, 32)]
            for BM, BN, BK in d23_shapes:
                for g in (1, 56, 224):
                    for var in ("st1", "st2", "epi_relu", "epi_bias_relu"):
                        for cm, fac, nw in routes4:
                            kn, fn = make_launch(dtype_s, var, BM, BN, BK, 1, g, cm, fac, nw)
                            meta = {
                                "suite": "d2" if var.startswith("st") else "d3",
                                "variant": var, "kernel": kn,
                                "residency": res_mode, "dtype": dtype_s,
                                "BM": BM, "BN": BN, "BK": BK, "K": 1,
                                "grid": g, "mode": "simd" if cm == "simd" else "simt",
                                "factor": fac, "num_warps": nw,
                            }
                            jobs.append((meta, fn))
            # K-loop + epilogue
            for BM, BN, BK in [(16, 16, 32 if is_i8 else 16), (32, 32, 32)]:
                for g in (56, 224):
                    for cm, fac, nw in routes4:
                        kn, fn = make_launch(dtype_s, "kloop8_epi_bias", BM, BN, BK, 8, g, cm, fac, nw)
                        meta = {
                            "suite": "d3", "variant": "kloop8_epi_bias", "kernel": kn,
                            "residency": res_mode, "dtype": dtype_s,
                            "BM": BM, "BN": BN, "BK": BK, "K": 8,
                            "grid": g, "mode": "simd" if cm == "simd" else "simt",
                            "factor": fac, "num_warps": nw,
                        }
                        jobs.append((meta, fn))
            # Grid + Warp scaling
            for g in (28, 112, 448):
                for BM, BN, BK, K in [(16, 16, 32 if is_i8 else 16, 1), (32, 32, 32, 8)]:
                    for cm, fac, nw in routes4:
                        kn, fn = make_launch(dtype_s, "fresh_ab", BM, BN, BK, K, g, cm, fac, nw)
                        meta = {
                            "suite": "d4_grid", "variant": "fresh_ab", "kernel": kn,
                            "residency": res_mode, "dtype": dtype_s,
                            "BM": BM, "BN": BN, "BK": BK, "K": K,
                            "grid": g, "mode": "simd" if cm == "simd" else "simt",
                            "factor": fac, "num_warps": nw,
                        }
                        jobs.append((meta, fn))
            for nw in (8, 16):
                for BM, BN, BK, K in [(32, 32, 32, 1), (32, 32, 32, 8)]:
                    kn, fn = make_launch(dtype_s, "fresh_ab", BM, BN, BK, K, 224, "simt_only", 1, nw)
                    meta = {
                        "suite": "d4_warps", "variant": "fresh_ab", "kernel": kn,
                        "residency": res_mode, "dtype": dtype_s,
                        "BM": BM, "BN": BN, "BK": BK, "K": K,
                        "grid": 224, "mode": "simt", "factor": 1, "num_warps": nw,
                    }
                    jobs.append((meta, fn))
            run_batch(f"{dtype_s}_d234_{res_mode}", jobs, cold, n_slots=12)

    print(f"ALL DONE: {total_ok} OK records -> {args.out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
