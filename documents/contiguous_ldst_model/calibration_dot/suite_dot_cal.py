#!/usr/bin/env python3
"""Dot-adjacent contiguous load/store calibration suite on Ascend 950PR.

Measures exact NPU Profiler whole-kernel durations (us) via paired-difference
microbenchmarks for both SIMD (Cube AIC + Vector AIV) and SIMT (F=1, 2, 4):
  - D1: GM -> L2 -> L1 -> L0 -> dot (straight-line & K-loop; hoist_ab vs hoist_b vs fresh_ab)
  - D2: dot -> GM direct store (st1_f32 vs st2_f32 vs st1_f16)
  - D3: dot -> UB -> vector compute -> GM epilogue (direct vs muladd vs relu vs bias_relu)
  - D4: dtype (fp16/bf16), grid scaling (1..448), and warp count (W=4/8/16)

Uses batched torch_npu.profiler capture with pre-warmed kernels and exact
launch-order verification so 200+ configs profile in <2 minutes with <1% jitter.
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


# ---------------------------------------------------------------------------
# D1 Kernels: Paired-difference GM->L1->L0->dot (hoist_ab / hoist_b / fresh_ab)
# ---------------------------------------------------------------------------

@triton.jit
def k_d1_hoist_ab(
    a_ptr, b_ptr, c_ptr,
    slot, stride_sa, stride_sb, stride_sc,
    K_TILES: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * stride_sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * stride_sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K_TILES):
        acc = tl.dot(a, b, acc)
    tl.store(c_ptr + slot * stride_sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], acc)


@triton.jit
def k_d1_hoist_b(
    a_ptr, b_ptr, c_ptr,
    slot, stride_sa, stride_sb, stride_sc,
    K_TILES: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    b = tl.load(b_ptr + slot * stride_sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    base_a = slot * stride_sa + pid * K_TILES * BM * BK
    for k in range(0, K_TILES):
        a = tl.load(a_ptr + base_a + k * BM * BK + rm[:, None] * BK + rk[None, :])
        acc = tl.dot(a, b, acc)
    tl.store(c_ptr + slot * stride_sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], acc)


@triton.jit
def k_d1_fresh_ab(
    a_ptr, b_ptr, c_ptr,
    slot, stride_sa, stride_sb, stride_sc,
    K_TILES: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    base_a = slot * stride_sa + pid * K_TILES * BM * BK
    base_b = slot * stride_sb + pid * K_TILES * BK * BN
    for k in range(0, K_TILES):
        a = tl.load(a_ptr + base_a + k * BM * BK + rm[:, None] * BK + rk[None, :])
        b = tl.load(b_ptr + base_b + k * BK * BN + rk[:, None] * BN + rn[None, :])
        acc = tl.dot(a, b, acc)
    tl.store(c_ptr + slot * stride_sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], acc)


# ---------------------------------------------------------------------------
# D2 Kernels: Paired-difference dot -> GM direct store (st1_f32 / st2_f32 / st1_f16)
# ---------------------------------------------------------------------------

@triton.jit
def k_d2_st1_f32(
    a_ptr, b_ptr, c0_ptr,
    slot, stride_sa, stride_sb, stride_sc,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * stride_sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * stride_sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    c = tl.dot(a, b)
    tl.store(c0_ptr + slot * stride_sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], c)


@triton.jit
def k_d2_st2_f32(
    a_ptr, b_ptr, c0_ptr, c1_ptr,
    slot, stride_sa, stride_sb, stride_sc,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * stride_sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * stride_sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    c = tl.dot(a, b)
    off = slot * stride_sc + pid * BM * BN + rm[:, None] * BN + rn[None, :]
    tl.store(c0_ptr + off, c)
    tl.store(c1_ptr + off, c)


@triton.jit
def k_d2_st1_f16(
    a_ptr, b_ptr, c0_ptr,
    slot, stride_sa, stride_sb, stride_sc,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * stride_sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * stride_sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    c = tl.dot(a, b).to(tl.float16)
    tl.store(c0_ptr + slot * stride_sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], c)


# ---------------------------------------------------------------------------
# D3 Kernels: Paired-difference dot -> UB -> vector compute -> GM epilogue
# ---------------------------------------------------------------------------

@triton.jit
def k_d3_epi_muladd(
    a_ptr, b_ptr, c_ptr,
    slot, stride_sa, stride_sb, stride_sc,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * stride_sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * stride_sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    c = tl.dot(a, b)
    y = c * 0.5 + 1.0
    tl.store(c_ptr + slot * stride_sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], y)


@triton.jit
def k_d3_epi_relu(
    a_ptr, b_ptr, c_ptr,
    slot, stride_sa, stride_sb, stride_sc,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * stride_sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * stride_sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    c = tl.dot(a, b)
    y = tl.maximum(c * 0.5 + 1.0, 0.0)
    tl.store(c_ptr + slot * stride_sc + pid * BM * BN + rm[:, None] * BN + rn[None, :], y)


@triton.jit
def k_d3_epi_bias_relu(
    a_ptr, b_ptr, bias_ptr, c_ptr,
    slot, stride_sa, stride_sb, stride_sc,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + slot * stride_sa + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + slot * stride_sb + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    c = tl.dot(a, b)
    off = slot * stride_sc + pid * BM * BN + rm[:, None] * BN + rn[None, :]
    bias = tl.load(bias_ptr + off)
    y = tl.maximum(c * 0.5 + bias, 0.0)
    tl.store(c_ptr + off, y)


@triton.jit
def k_d3_kloop_epi_bias(
    a_ptr, b_ptr, bias_ptr, c_ptr,
    slot, stride_sa, stride_sb, stride_sc,
    K_TILES: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    base_a = slot * stride_sa + pid * K_TILES * BM * BK
    base_b = slot * stride_sb + pid * K_TILES * BK * BN
    for k in range(0, K_TILES):
        a = tl.load(a_ptr + base_a + k * BM * BK + rm[:, None] * BK + rk[None, :])
        b = tl.load(b_ptr + base_b + k * BK * BN + rk[:, None] * BN + rn[None, :])
        acc = tl.dot(a, b, acc)
    off = slot * stride_sc + pid * BM * BN + rm[:, None] * BN + rn[None, :]
    bias = tl.load(bias_ptr + off)
    y = tl.maximum(acc * 0.5 + bias, 0.0)
    tl.store(c_ptr + off, y)


# ---------------------------------------------------------------------------
# Batched NPU Profiler Helper
# ---------------------------------------------------------------------------

def batched_profile_jobs(
    jobs: List[Tuple[dict, Callable[[int], None]]],
    reps: int,
    cold: bool,
    n_slots: int,
    prof_dir: Path,
) -> List[dict]:
    """Warm up all jobs, then capture all launches in ONE NPU Profiler session."""
    if not jobs:
        return []
    # 1. Warmup & compile outside profiler using slot=3 (not 0, not 1, not div16)
    #    for BOTH cold and hot so there is ZERO specialization recompile inside profiler.
    valid_jobs = []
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
            meta["status"] = f"ERR:{type(e).__name__}:{str(e)[:120]}"
            valid_jobs.append((meta, None))

    run_jobs = [(m, f) for m, f in valid_jobs if f is not None]
    if not run_jobs:
        return [m for m, _ in valid_jobs]

    # For cold mode, touch a 192 MiB scrub tensor before profiling to flush L2
    scrub = None
    if cold:
        scrub = torch.empty((48 * 1024 * 1024,), dtype=torch.float32, device="npu")
        scrub.fill_(1.0)
        torch.npu.synchronize()

    if prof_dir.exists():
        shutil.rmtree(prof_dir)
    prof_dir.mkdir(parents=True, exist_ok=True)

    exp_cfg = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level0,
    )
    launch_plan: List[Tuple[int, str]] = []
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        experimental_config=exp_cfg,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(prof_dir)),
    ):
        slot_cursor = 3
        for idx, (meta, fn) in enumerate(run_jobs):
            kprefix = meta["kernel"]
            for r in range(reps):
                if cold:
                    # Avoid slot==0, slot==1, and slot%16==0 to prevent Triton specialization recompile
                    while (slot_cursor % n_slots) in (0, 1) or (slot_cursor % n_slots) % 16 == 0:
                        slot_cursor += 1
                    s = slot_cursor % n_slots
                    slot_cursor += 1
                else:
                    s = 3
                fn(s)
                launch_plan.append((idx, kprefix))
        torch.npu.synchronize()

    # Parse kernel_details.csv
    csvs = list(prof_dir.rglob("kernel_details.csv"))
    if not csvs:
        raise RuntimeError(f"No kernel_details.csv under {prof_dir}")
    rows = []
    with open(csvs[0]) as f:
        for row in csv.DictReader(f):
            name = row.get("Name", "")
            if any(name.startswith(p) for p in ("k_d1_", "k_d2_", "k_d3_")):
                dur = None
                for col in ("Duration(us)", "Task Duration(us)", "Duration"):
                    if col in row and row[col]:
                        dur = float(row[col])
                        break
                if dur is not None:
                    rows.append((name, dur))

    if len(rows) != len(launch_plan):
        raise RuntimeError(
            f"Profiler row mismatch: got {len(rows)} rows vs {len(launch_plan)} launches"
        )

    per_job: Dict[int, List[float]] = {i: [] for i in range(len(run_jobs))}
    for (name, dur), (idx, kprefix) in zip(rows, launch_plan):
        if not name.startswith(kprefix):
            raise RuntimeError(f"Kernel order mismatch: got {name}, expected {kprefix}")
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
    parser.add_argument("--suites", default="d1,d2,d3,d4")
    parser.add_argument("--residency", default="cold,hot")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--prof-root", type=Path, default=Path("/tmp/dot_cal_prof"))
    args = parser.parse_args()

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    residencies = [r.strip() for r in args.residency.split(",") if r.strip()]
    vec_cores = int(driver.active.utils.get_device_properties(torch.npu.current_device())["num_vectorcore"])
    print(f"Device vec_cores={vec_cores} suites={suites} residencies={residencies}", flush=True)

    # Pre-allocate reusable big ring buffers (~384 MiB total on 128 GiB HBM)
    # 96M fp16 = 192 MiB; 48M fp32 = 192 MiB
    buf_a_f16 = torch.randn((96 * 1024 * 1024,), dtype=torch.float16, device="npu")
    buf_b_f16 = torch.randn((96 * 1024 * 1024,), dtype=torch.float16, device="npu")
    buf_a_bf16 = buf_a_f16.to(torch.bfloat16)
    buf_b_bf16 = buf_b_f16.to(torch.bfloat16)
    buf_c0_f32 = torch.empty((48 * 1024 * 1024,), dtype=torch.float32, device="npu")
    buf_c1_f32 = torch.empty((48 * 1024 * 1024,), dtype=torch.float32, device="npu")
    buf_bias_f32 = torch.randn((48 * 1024 * 1024,), dtype=torch.float32, device="npu")
    buf_c0_f16 = torch.empty((48 * 1024 * 1024,), dtype=torch.float16, device="npu")
    torch.npu.synchronize()

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    all_records: List[dict] = []

    def run_batch(batch_name: str, jobs: List[Tuple[dict, Callable[[int], None]]], cold: bool, n_slots: int):
        t0 = time.time()
        res = batched_profile_jobs(jobs, args.reps, cold, n_slots, args.prof_root / batch_name)
        dt = time.time() - t0
        ok = sum(1 for r in res if r.get("status") == "OK")
        print(f"[BATCH {batch_name}] {ok}/{len(res)} OK in {dt:.1f}s", flush=True)
        with open(args.out_jsonl, "a") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
        all_records.extend(res)

    def make_routes(BM: int, BN: int, BK: int, K_TILES: int):
        # Skip F=4 on 64x64x32 K>=4 only if compile is super heavy; 16..32 & 64x64x32 sl run all 4 routes!
        routes = [("simd", 1, 4), ("simt_only", 1, 4), ("simt_only", 2, 4), ("simt_only", 4, 4)]
        if BM * BN >= 4096 and K_TILES >= 4:
            routes = [("simd", 1, 4), ("simt_only", 1, 4), ("simt_only", 2, 4)]
        return routes

    for res_mode in residencies:
        cold = (res_mode == "cold")

        # ---------------- D1: GM->L1->L0->dot (straight-line + K-loop) ----------------
        if "d1" in suites:
            d1_shapes = [
                (16, 16, 16, (1, 56, 224)),
                (16, 32, 16, (224,)),
                (32, 32, 32, (1, 56, 224)),
                (64, 32, 32, (224,)),
                (64, 64, 32, (1, 56, 224)),
            ]
            for BM, BN, BK, grids in d1_shapes:
                jobs = []
                for g in grids:
                    for K_TILES in (1, 4, 16):
                        if BM == 64 and BN == 64 and K_TILES == 16 and g == 224:
                            # Fits easily in 96M fp16: 224*16*64*32 = 7.34M elements -> 12 slots = 88M < 96M!
                            pass
                        elems_a_k = g * K_TILES * BM * BK
                        elems_b_k = g * K_TILES * BK * BN
                        elems_c = g * BM * BN
                        # Ensure disjoint slots >= 2M elems (4MB+) so 32 slots >= 128MB
                        sa_k = max(elems_a_k, 4 * 1024 * 1024)
                        sb_k = max(elems_b_k, 4 * 1024 * 1024)
                        sc = max(elems_c, 2 * 1024 * 1024)
                        n_slots = min(buf_a_f16.numel() // sa_k, buf_b_f16.numel() // sb_k, buf_c0_f32.numel() // sc)
                        if n_slots < 4:
                            sa_k = elems_a_k
                            sb_k = elems_b_k
                            sc = elems_c
                            n_slots = min(buf_a_f16.numel() // sa_k, buf_b_f16.numel() // sb_k, buf_c0_f32.numel() // sc)
                        routes = make_routes(BM, BN, BK, K_TILES)
                        for variant, kfn, kname in [
                            ("hoist_ab", k_d1_hoist_ab, "k_d1_hoist_ab"),
                            ("hoist_b", k_d1_hoist_b, "k_d1_hoist_b"),
                            ("fresh_ab", k_d1_fresh_ab, "k_d1_fresh_ab"),
                        ]:
                            for cm, fac, nw in routes:
                                meta = {
                                    "suite": "d1", "variant": variant, "kernel": kname,
                                    "residency": res_mode, "dtype": "fp16",
                                    "BM": BM, "BN": BN, "BK": BK, "K": K_TILES,
                                    "grid": g, "mode": "simd" if cm == "simd" else "simt",
                                    "factor": fac, "num_warps": nw,
                                }
                                def _launch(s, kfn=kfn, g=g, sa=sa_k, sb=sb_k, sc=sc,
                                            K_TILES=K_TILES, BM=BM, BN=BN, BK=BK, cm=cm, fac=fac, nw=nw):
                                    kfn[(g,)](
                                        buf_a_f16, buf_b_f16, buf_c0_f32,
                                        s, sa, sb, sc, K_TILES, BM, BN, BK,
                                        compile_mode=cm, num_warps=nw, superblock_factor=fac,
                                        logical_program_count_hint=g, physical_vector_core_count_hint=vec_cores,
                                        auto_simt_scope_mode="off",
                                    )
                                jobs.append((meta, _launch))
                run_batch(f"d1_{res_mode}_{BM}x{BN}x{BK}", jobs, cold, n_slots=12)

        # ---------------- D2: dot -> GM direct store ----------------
        if "d2" in suites:
            jobs = []
            d2_shapes = [(16, 16, 16), (16, 32, 16), (32, 32, 32), (64, 32, 32), (64, 64, 32)]
            for BM, BN, BK in d2_shapes:
                for g in (1, 56, 224):
                    sa = max(g * BM * BK, 4 * 1024 * 1024)
                    sb = max(g * BK * BN, 4 * 1024 * 1024)
                    sc = max(g * BM * BN, 2 * 1024 * 1024)
                    for cm, fac, nw in [("simd", 1, 4), ("simt_only", 1, 4), ("simt_only", 2, 4), ("simt_only", 4, 4)]:
                        # st1_f32
                        for variant, kfn, kname in [
                            ("st1_f32", k_d2_st1_f32, "k_d2_st1_f32"),
                            ("st2_f32", k_d2_st2_f32, "k_d2_st2_f32"),
                            ("st1_f16", k_d2_st1_f16, "k_d2_st1_f16"),
                        ]:
                            meta = {
                                "suite": "d2", "variant": variant, "kernel": kname,
                                "residency": res_mode, "dtype": "fp16",
                                "BM": BM, "BN": BN, "BK": BK, "K": 1,
                                "grid": g, "mode": "simd" if cm == "simd" else "simt",
                                "factor": fac, "num_warps": nw,
                            }
                            if variant == "st2_f32":
                                def _launch(s, kfn=kfn, g=g, sa=sa, sb=sb, sc=sc,
                                            BM=BM, BN=BN, BK=BK, cm=cm, fac=fac, nw=nw):
                                    kfn[(g,)](
                                        buf_a_f16, buf_b_f16, buf_c0_f32, buf_c1_f32,
                                        s, sa, sb, sc, BM, BN, BK,
                                        compile_mode=cm, num_warps=nw, superblock_factor=fac,
                                        logical_program_count_hint=g, physical_vector_core_count_hint=vec_cores,
                                        auto_simt_scope_mode="off",
                                    )
                            elif variant == "st1_f16":
                                def _launch(s, kfn=kfn, g=g, sa=sa, sb=sb, sc=sc,
                                            BM=BM, BN=BN, BK=BK, cm=cm, fac=fac, nw=nw):
                                    kfn[(g,)](
                                        buf_a_f16, buf_b_f16, buf_c0_f16,
                                        s, sa, sb, sc, BM, BN, BK,
                                        compile_mode=cm, num_warps=nw, superblock_factor=fac,
                                        logical_program_count_hint=g, physical_vector_core_count_hint=vec_cores,
                                        auto_simt_scope_mode="off",
                                    )
                            else:
                                def _launch(s, kfn=kfn, g=g, sa=sa, sb=sb, sc=sc,
                                            BM=BM, BN=BN, BK=BK, cm=cm, fac=fac, nw=nw):
                                    kfn[(g,)](
                                        buf_a_f16, buf_b_f16, buf_c0_f32,
                                        s, sa, sb, sc, BM, BN, BK,
                                        compile_mode=cm, num_warps=nw, superblock_factor=fac,
                                        logical_program_count_hint=g, physical_vector_core_count_hint=vec_cores,
                                        auto_simt_scope_mode="off",
                                    )
                            jobs.append((meta, _launch))
            run_batch(f"d2_{res_mode}", jobs, cold, n_slots=16)

        # ---------------- D3: dot -> UB -> vector compute -> GM epilogue ----------------
        if "d3" in suites:
            jobs = []
            d3_shapes = [(16, 16, 16), (32, 32, 32), (64, 32, 32), (64, 64, 32)]
            for BM, BN, BK in d3_shapes:
                for g in (1, 56, 224):
                    sa = max(g * BM * BK, 4 * 1024 * 1024)
                    sb = max(g * BK * BN, 4 * 1024 * 1024)
                    sc = max(g * BM * BN, 2 * 1024 * 1024)
                    for cm, fac, nw in [("simd", 1, 4), ("simt_only", 1, 4), ("simt_only", 2, 4), ("simt_only", 4, 4)]:
                        for variant, kfn, kname in [
                            ("direct", k_d2_st1_f32, "k_d2_st1_f32"),
                            ("epi_muladd", k_d3_epi_muladd, "k_d3_epi_muladd"),
                            ("epi_relu", k_d3_epi_relu, "k_d3_epi_relu"),
                            ("epi_bias_relu", k_d3_epi_bias_relu, "k_d3_epi_bias_relu"),
                        ]:
                            meta = {
                                "suite": "d3", "variant": variant, "kernel": kname,
                                "residency": res_mode, "dtype": "fp16",
                                "BM": BM, "BN": BN, "BK": BK, "K": 1,
                                "grid": g, "mode": "simd" if cm == "simd" else "simt",
                                "factor": fac, "num_warps": nw,
                            }
                            if variant == "epi_bias_relu":
                                def _launch(s, kfn=kfn, g=g, sa=sa, sb=sb, sc=sc,
                                            BM=BM, BN=BN, BK=BK, cm=cm, fac=fac, nw=nw):
                                    kfn[(g,)](
                                        buf_a_f16, buf_b_f16, buf_bias_f32, buf_c0_f32,
                                        s, sa, sb, sc, BM, BN, BK,
                                        compile_mode=cm, num_warps=nw, superblock_factor=fac,
                                        logical_program_count_hint=g, physical_vector_core_count_hint=vec_cores,
                                        auto_simt_scope_mode="off",
                                    )
                            else:
                                def _launch(s, kfn=kfn, g=g, sa=sa, sb=sb, sc=sc,
                                            BM=BM, BN=BN, BK=BK, cm=cm, fac=fac, nw=nw):
                                    kfn[(g,)](
                                        buf_a_f16, buf_b_f16, buf_c0_f32,
                                        s, sa, sb, sc, BM, BN, BK,
                                        compile_mode=cm, num_warps=nw, superblock_factor=fac,
                                        logical_program_count_hint=g, physical_vector_core_count_hint=vec_cores,
                                        auto_simt_scope_mode="off",
                                    )
                            jobs.append((meta, _launch))
                # Also K=8 loop + bias_relu epilogue on 16x16x16 and 32x32x32
                if BM <= 32:
                    K_TILES = 8
                    for g in (56, 224):
                        sa = max(g * K_TILES * BM * BK, 4 * 1024 * 1024)
                        sb = max(g * K_TILES * BK * BN, 4 * 1024 * 1024)
                        sc = max(g * BM * BN, 2 * 1024 * 1024)
                        for cm, fac, nw in [("simd", 1, 4), ("simt_only", 1, 4), ("simt_only", 2, 4), ("simt_only", 4, 4)]:
                            meta = {
                                "suite": "d3", "variant": "kloop8_epi_bias", "kernel": "k_d3_kloop_epi_bias",
                                "residency": res_mode, "dtype": "fp16",
                                "BM": BM, "BN": BN, "BK": BK, "K": K_TILES,
                                "grid": g, "mode": "simd" if cm == "simd" else "simt",
                                "factor": fac, "num_warps": nw,
                            }
                            def _launch(s, g=g, sa=sa, sb=sb, sc=sc,
                                        K_TILES=K_TILES, BM=BM, BN=BN, BK=BK, cm=cm, fac=fac, nw=nw):
                                k_d3_kloop_epi_bias[(g,)](
                                    buf_a_f16, buf_b_f16, buf_bias_f32, buf_c0_f32,
                                    s, sa, sb, sc, K_TILES, BM, BN, BK,
                                    compile_mode=cm, num_warps=nw, superblock_factor=fac,
                                    logical_program_count_hint=g, physical_vector_core_count_hint=vec_cores,
                                    auto_simt_scope_mode="off",
                                )
                            jobs.append((meta, _launch))
            run_batch(f"d3_{res_mode}", jobs, cold, n_slots=16)

        # ---------------- D4: bf16, grid scaling (1..448), warp scaling (W=4/8/16) ----------------
        if "d4" in suites:
            jobs = []
            # 4a: bf16 vs fp16
            for dtype_name, ba, bb in [("bf16", buf_a_bf16, buf_b_bf16)]:
                for BM, BN, BK in [(16, 16, 16), (16, 32, 16), (32, 32, 32), (64, 64, 32)]:
                    for K_TILES in (1, 8):
                        if BM == 64 and K_TILES == 8:
                            continue
                        g = 224
                        sa = max(g * K_TILES * BM * BK, 4 * 1024 * 1024)
                        sb = max(g * K_TILES * BK * BN, 4 * 1024 * 1024)
                        sc = max(g * BM * BN, 2 * 1024 * 1024)
                        for cm, fac, nw in [("simd", 1, 4), ("simt_only", 1, 4), ("simt_only", 2, 4), ("simt_only", 4, 4)]:
                            meta = {
                                "suite": "d4_bf16", "variant": "fresh_ab", "kernel": "k_d1_fresh_ab",
                                "residency": res_mode, "dtype": dtype_name,
                                "BM": BM, "BN": BN, "BK": BK, "K": K_TILES,
                                "grid": g, "mode": "simd" if cm == "simd" else "simt",
                                "factor": fac, "num_warps": nw,
                            }
                            def _launch(s, ba=ba, bb=bb, g=g, sa=sa, sb=sb, sc=sc,
                                        K_TILES=K_TILES, BM=BM, BN=BN, BK=BK, cm=cm, fac=fac, nw=nw):
                                k_d1_fresh_ab[(g,)](
                                    ba, bb, buf_c0_f32,
                                    s, sa, sb, sc, K_TILES, BM, BN, BK,
                                    compile_mode=cm, num_warps=nw, superblock_factor=fac,
                                    logical_program_count_hint=g, physical_vector_core_count_hint=vec_cores,
                                    auto_simt_scope_mode="off",
                                )
                            jobs.append((meta, _launch))
            # 4b: grid scaling (1, 28, 56, 112, 224, 448) for 16x16x16 and 32x32x32
            for BM, BN, BK, K_TILES in [(16, 16, 16, 1), (16, 16, 16, 8), (32, 32, 32, 1), (32, 32, 32, 8)]:
                for g in (1, 28, 56, 112, 224, 448):
                    sa = max(g * K_TILES * BM * BK, 4 * 1024 * 1024)
                    sb = max(g * K_TILES * BK * BN, 4 * 1024 * 1024)
                    sc = max(g * BM * BN, 2 * 1024 * 1024)
                    for cm, fac, nw in [("simd", 1, 4), ("simt_only", 1, 4), ("simt_only", 2, 4), ("simt_only", 4, 4)]:
                        meta = {
                            "suite": "d4_grid", "variant": "fresh_ab", "kernel": "k_d1_fresh_ab",
                            "residency": res_mode, "dtype": "fp16",
                            "BM": BM, "BN": BN, "BK": BK, "K": K_TILES,
                            "grid": g, "mode": "simd" if cm == "simd" else "simt",
                            "factor": fac, "num_warps": nw,
                        }
                        def _launch(s, g=g, sa=sa, sb=sb, sc=sc,
                                    K_TILES=K_TILES, BM=BM, BN=BN, BK=BK, cm=cm, fac=fac, nw=nw):
                            k_d1_fresh_ab[(g,)](
                                buf_a_f16, buf_b_f16, buf_c0_f32,
                                s, sa, sb, sc, K_TILES, BM, BN, BK,
                                compile_mode=cm, num_warps=nw, superblock_factor=fac,
                                logical_program_count_hint=g, physical_vector_core_count_hint=vec_cores,
                                auto_simt_scope_mode="off",
                            )
                        jobs.append((meta, _launch))
            # 4c: SIMT num_warps scaling (W=4, 8, 16) at F=1
            for BM, BN, BK, K_TILES in [(16, 16, 16, 1), (32, 32, 32, 1), (32, 32, 32, 8)]:
                g = 224
                sa = max(g * K_TILES * BM * BK, 4 * 1024 * 1024)
                sb = max(g * K_TILES * BK * BN, 4 * 1024 * 1024)
                sc = max(g * BM * BN, 2 * 1024 * 1024)
                for nw in (4, 8, 16):
                    meta = {
                        "suite": "d4_warps", "variant": "fresh_ab", "kernel": "k_d1_fresh_ab",
                        "residency": res_mode, "dtype": "fp16",
                        "BM": BM, "BN": BN, "BK": BK, "K": K_TILES,
                        "grid": g, "mode": "simt", "factor": 1, "num_warps": nw,
                    }
                    def _launch(s, g=g, sa=sa, sb=sb, sc=sc,
                                K_TILES=K_TILES, BM=BM, BN=BN, BK=BK, nw=nw):
                        k_d1_fresh_ab[(g,)](
                            buf_a_f16, buf_b_f16, buf_c0_f32,
                            s, sa, sb, sc, K_TILES, BM, BN, BK,
                            compile_mode="simt_only", num_warps=nw, superblock_factor=1,
                            logical_program_count_hint=g, physical_vector_core_count_hint=vec_cores,
                            auto_simt_scope_mode="off",
                        )
                    jobs.append((meta, _launch))
            run_batch(f"d4_{res_mode}", jobs, cold, n_slots=12)

    print(f"ALL DONE: {len(all_records)} records written to {args.out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
