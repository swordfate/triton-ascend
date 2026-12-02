#!/usr/bin/env python3
"""Fit Dot Load/Store cost model for FP32 (ieee & tf32/hf32) and INT8
using the exact same compact physical equations as fp16/bf16 (generalized by in_elem_bytes),
and evaluate immediately against the held-out 64-route f32/int8 guard suite.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Dict, List

import numpy as np

# Reuse the exact physical equations & LM fitter from fit_dot_ldst_model.py
from fit_dot_ldst_model import eval_simd_ns, eval_simt_ns, lm_fit


SIMD_NAMES = [
    "launch_1_hot", "launch_1_cold", "mc_sync_hot", "mc_sync_cold",
    "mac_g1", "mac_mc", "mac_sqrt_flop",
    "l1_lat_g1_hot", "l1_lat_g1_cold", "l1_lat_mc_hot", "l1_lat_mc_cold",
    "l1_bw_hot_per_wave", "l1_bw_cold_per_wave",
    "fix_lat", "fix_bw", "cast_f16_cv", "epi_cv_lat", "epi_cv_bw",
    "epi_bias_cold_mult", "sl_cold_wave_lat", "k1_wave_scale",
]

SIMT_NAMES = [
    "launch_hot", "launch_cold", "mc_sync",
    "fma_c0", "fma_per_flop_16", "fma_per_flop_big",
    "fma_f2_mult", "fma_f4_mult", "fma_w_gain",
    "lda_hot_0", "lda_hot_bw", "lda_cold_add",
    "ldb_krow_16", "ldb_krow_32", "ldb_krow_64",
    "ldb_f2_mult", "ldb_f4_mult", "ldb_cold_56_mult",
    "st_lat", "st_bw", "spill_g1_slope", "spill_mc_slope",
    "epi_bias_hot_bw", "epi_bias_cold_bw",
    "sl_a_lat", "sl_b_cold_mult", "fma_n32_extra",
    "fma_size_f2_slope", "fma_size_f4_slope", "epi_sl_cold_discount", "epi_hot_credit", "launch_f_step",
    "epi_kloop_f2_mult", "epi_kloop_f14_mult",
]


def in_elem_bytes_of(dtype_s: str) -> float:
    if dtype_s == "i8":
        return 1.0
    if dtype_s.startswith("f32"):
        return 4.0
    return 2.0


def extract_features_generic(r: dict, is_guard: bool = False) -> dict:
    BM, BN, BK = r["BM"], r["BN"], r["BK"]
    K = r["K"]
    g = r["grid"]
    mode = r["mode"]
    F = r["factor"]
    W = r.get("num_warps", 4)
    cold = 1.0 if r["residency"] == "cold" else 0.0
    dtype_s = r["dtype"]
    in_eb = in_elem_bytes_of(dtype_s)

    b_a = BM * BK * in_eb
    b_b = BK * BN * in_eb
    b_out = BM * BN * 4.0  # f32 or i32 output

    if is_guard:
        kind = r["kind"]
        n_k_a = 1
        n_k_b = 0 if kind == "kloop_hoistb" else 1
        n_stores = 2 if kind == "dual_store" else 1
        is_epilogue = 1.0 if kind in ("epi_bias_relu", "kloop_epi_bias") else 0.0
        has_bias_load = is_epilogue
    else:
        var = r["variant"]
        n_k_a = 0 if var == "hoist_ab" else 1
        n_k_b = 0 if var in ("hoist_ab", "hoist_b") else 1
        n_stores = 2 if var == "st2" else 1
        is_epilogue = 1.0 if var in ("epi_relu", "epi_bias_relu", "kloop8_epi_bias") else 0.0
        has_bias_load = 1.0 if var in ("epi_bias_relu", "kloop8_epi_bias") else 0.0

    if K == 1:
        n_hoist_a, n_hoist_b = 1, 1
        n_loop_a, n_loop_b = 0, 0
    else:
        n_hoist_a = 1 if n_k_a == 0 else 0
        n_hoist_b = 1 if n_k_b == 0 else 0
        n_loop_a = n_k_a
        n_loop_b = n_k_b

    b_bias = BM * BN * 4.0 if has_bias_load else 0.0

    return {
        "BM": float(BM), "BN": float(BN), "BK": float(BK),
        "K": float(K), "grid": float(g), "mode": mode, "F": float(F), "W": float(W),
        "cold": cold, "flops": 2.0 * BM * BN * BK,
        "b_a": b_a, "b_b": b_b, "b_out": b_out, "b_out_f32": b_out, "b_bias": b_bias,
        "n_hoist_a": float(n_hoist_a), "n_hoist_b": float(n_hoist_b),
        "n_loop_a": float(n_loop_a), "n_loop_b": float(n_loop_b),
        "n_stores": float(n_stores), "is_cast_f16": 0.0,
        "is_epilogue": is_epilogue, "has_bias_load": has_bias_load,
        "suite": r.get("suite", r.get("scenario", "")),
        "variant": r.get("variant", r.get("kind", "")),
        "dtype": dtype_s,
    }


def load_cal_records(jsonl_path: Path) -> List[dict]:
    recs = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("status") != "OK":
                continue
            s = sorted(r["samples_us"])
            med = statistics.median(s)
            if len(s) >= 5 and med > 1.8 * s[0] and (med - s[0]) > 5.0:
                r["clean_us"] = s[1]
                r["spiked"] = True
            else:
                r["clean_us"] = med
                r["spiked"] = False
            recs.append(r)
    return recs


def fit_one_mode(records: List[dict], mode: str, label: str, init_dict: Dict[str, float] | None = None):
    sub = [r for r in records if r["mode"] == mode and not r["spiked"]]
    feats = [extract_features_generic(r, is_guard=False) for r in sub]
    y_ns = np.array([r["clean_us"] * 1000.0 for r in sub], dtype=np.float64)

    if mode == "simd":
        names = SIMD_NAMES
        if init_dict:
            p0 = np.array([init_dict[k] for k in names], dtype=np.float64)
        else:
            p0 = np.array([
                800.0, 800.0, 3300.0, 3400.0,
                60.0, 140.0, 0.5,
                50.0, 150.0, 150.0, 310.0,
                118.0, 30.0, 127.0, 350.0, 197.0, 120.0, 400.0, 0.7, 120.0, 0.15,
            ])
        lb = np.array([300, 300, 1000, 1000, 5, 20, 0.0, 5, 10, 10, 50, 10, 5, 10, 10, 0, 10, 5, 0.3, 0, 0.05])
        ub = np.array([2500, 2500, 5000, 5500, 1500, 2500, 25.0, 500, 800, 600, 1200, 600, 250, 800, 600, 1500, 1500, 800, 10.0, 1500, 2.0])
        eval_fn = eval_simd_ns
    else:
        names = SIMT_NAMES
        if init_dict:
            p0 = np.array([init_dict[k] for k in names], dtype=np.float64)
        else:
            p0 = np.array([
                720.0, 700.0, 920.0,
                80.0, 0.005, 0.024, 1.12, 1.97, 0.10,
                80.0, 3.6, 80.0,
                14.0, 34.0, 41.0, 0.71, 0.85, 3.38,
                0.0, 21.0, 83.0, 480.0,
                11.0, 18.0,
                320.0, 2.7, 0.15, 0.06, 0.09, 0.54, 105.0, 164.0, 1.13, 0.94,
            ])
        lb = np.array([
            300, 300, 0,
            0, 0.001, 0.005, 1.0, 1.3, 0.0,
            0, 0.5, 0.0,
            2.0, 5.0, 5.0, 0.5, 0.5, 1.0,
            0, 1.0, 0.0, 0.0,
            1.0, 0.5,
            0, 0.8, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.85, 0.70,
        ])
        ub = np.array([
            2500, 2500, 2000,
            800, 0.15, 0.15, 2.5, 4.0, 1.5,
            1500, 300, 3000,
            150.0, 250.0, 250.0, 2.5, 3.0, 6.0,
            1000, 300, 2000.0, 4000.0,
            300, 300,
            1500, 6.0, 2.0, 0.45, 0.90, 1.5, 1000.0, 800.0, 1.45, 1.25,
        ])
        eval_fn = eval_simt_ns

    def resid(p):
        preds = np.array([eval_fn(f, p) for f in feats], dtype=np.float64)
        return (preds - y_ns) / np.maximum(y_ns, 500.0)

    p_opt = lm_fit(resid, p0, lb, ub, f_scale=0.06, max_iter=100)
    preds = np.array([eval_fn(f, p_opt) for f in feats], dtype=np.float64)
    rel_err = np.abs(preds - y_ns) / y_ns * 100.0
    print(f"\n=== FIT {label} {mode.upper()} (N={len(sub)}) ===")
    print(f"  ALL: MAPE={rel_err.mean():.2f}%  MedAPE={np.median(rel_err):.2f}%  <=10%={(rel_err<=10).mean()*100:.1f}%  <=15%={(rel_err<=15).mean()*100:.1f}%")
    for res in ("hot", "cold"):
        idxs = [i for i, r in enumerate(sub) if r["residency"] == res]
        if idxs:
            e = rel_err[idxs]
            print(f"  {res:4s} (n={len(idxs):3d}): MAPE={e.mean():.2f}%  MedAPE={np.median(e):.2f}%  <=10%={(e<=10).mean()*100:.1f}%")
    worst = np.argsort(-rel_err)[:8]
    for i in worst:
        r = sub[i]
        signed = (preds[i] - y_ns[i]) / y_ns[i] * 100.0
        print(f"    OUTLIER {r['residency']:4s} {r['variant']:15s} {r['BM']}x{r['BN']}x{r['BK']} K={r['K']:2d} g={r['grid']:3d} F={r['factor']} W={r['num_warps']}: meas={y_ns[i]/1000:.2f} pred={preds[i]/1000:.2f} ({signed:+.1f}%)")
    return dict(zip(names, [round(float(x), 6) for x in p_opt])), p_opt


def eval_guards(guard_json: Path, fitted_arrays: Dict[str, Dict[str, np.ndarray]]):
    recs = json.loads(guard_json.read_text())
    for res in ("hot", "cold"):
        print(f"\n================ OFFLINE GUARD EVAL ({res.upper()}) ================")
        rows = []
        for r in recs:
            if r["residency"] != res:
                continue
            dt = r["dtype"]
            if dt not in fitted_arrays:
                continue
            f = extract_features_generic(r, is_guard=True)
            p_arr = fitted_arrays[dt][r["mode"]]
            pred_ns = eval_simd_ns(f, p_arr) if r["mode"] == "simd" else eval_simt_ns(f, p_arr)
            pred_us = pred_ns / 1000.0
            m = r["median_us"]
            err = 100.0 * (pred_us - m) / m
            rows.append((r["case"], dt, r["route"], m, pred_us, err))
            print(f"  {r['case']:36s} {dt:8s} {r['route']:7s} meas={m:7.3f} pred={pred_us:7.3f} ({err:+6.2f}%) {'PASS' if abs(err)<10 else 'FAIL'}")
        for name, fn in [("ALL", lambda x: True), ("FP32", lambda x: x[1].startswith("f32")), ("INT8", lambda x: x[1] == "i8")]:
            sub = [x for x in rows if fn(x)]
            if not sub:
                continue
            es = sorted(abs(x[5]) for x in sub)
            pc = sum(1 for x in sub if abs(x[5]) < 10.0)
            print(f"  [{res.upper()} {name:4s}] PASS(<10%): {pc}/{len(sub)} ({100*pc/len(sub):.1f}%) | MAPE={sum(es)/len(es):.2f}% | MedAPE={es[len(es)//2]:.2f}% | Max={es[-1]:.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal-jsonl", type=Path, required=True)
    ap.add_argument("--guard-json", type=Path, required=True)
    ap.add_argument("--base-profile", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    base_dl = json.loads(args.base_profile.read_text())["dot_ldst"]
    recs = load_cal_records(args.cal_jsonl)
    print(f"Loaded {len(recs)} OK cal records from {args.cal_jsonl}")

    # Quick diagnostic: compare f32_ieee vs f32_tf32 ratios directly
    by_key = {}
    for r in recs:
        if r["dtype"] in ("f32_ieee", "f32_tf32"):
            k = (r["residency"], r["variant"], r["BM"], r["BN"], r["BK"], r["K"], r["grid"], r["mode"], r["factor"], r["num_warps"])
            by_key.setdefault(k, {})[r["dtype"]] = r["clean_us"]
    for mode in ("simd", "simt"):
        ratios = [v["f32_tf32"] / v["f32_ieee"] for k, v in by_key.items() if k[7] == mode and "f32_ieee" in v and "f32_tf32" in v]
        if ratios:
            print(f"Ratio f32_tf32 / f32_ieee [{mode}] (n={len(ratios)}): min={min(ratios):.3f} med={statistics.median(ratios):.3f} max={max(ratios):.3f}")

    out = {}
    fitted_arrays: Dict[str, Dict[str, np.ndarray]] = {}
    for dt in ("f32_ieee", "f32_tf32", "i8"):
        sub = [r for r in recs if r["dtype"] == dt]
        if not sub:
            continue
        simd_d, simd_a = fit_one_mode(sub, "simd", dt, base_dl["simd"])
        simt_d, simt_a = fit_one_mode(sub, "simt", dt, base_dl["simt"])
        out[dt] = {"simd": simd_d, "simt": simt_d}
        fitted_arrays[dt] = {"simd": simd_a, "simt": simt_a}

    args.out_json.write_text(json.dumps(out, indent=2))
    print(f"\nSaved fitted params -> {args.out_json}")
    eval_guards(args.guard_json, fitted_arrays)


if __name__ == "__main__":
    main()
