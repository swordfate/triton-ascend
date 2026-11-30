#!/usr/bin/env python3
"""Fit compact, physically-grounded Dot Load/Store cost model (SIMD + SIMT F=1/2/4)
from D1 + D2 + D3 + D4 NPU Profiler calibration datasets (~1,798 hardware records).

Covers all 3 dot-adjacent contiguous memory scenarios:
  D1: GM -> L2 -> L1 -> L0 -> dot (SIMD) / GM -> reg/smem -> FMA dot (SIMT), straight-line & K-loop
  D2: dot -> GM direct store (SIMD Fixpipe L0C->GM / SIMT fma_to_row_major->GM), f32 & f16 cast
  D3: dot -> UB -> vector compute -> GM epilogue (SIMD CV handoff + UB vector + MTE3 / SIMT register epilogue + bias load)
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def lm_fit(resid_fn, p0: np.ndarray, lb: np.ndarray, ub: np.ndarray, f_scale: float = 0.08, max_iter: int = 80):
    """Damped Gauss-Newton (Levenberg-Marquardt) with Huber/soft_l1 IRLS weights, pure numpy."""
    p = np.clip(p0.astype(np.float64).copy(), lb, ub)
    n = len(p)
    lam = 1e-2

    def loss_of(r):
        z = (r / f_scale) ** 2
        return float(np.sum(f_scale * f_scale * (np.sqrt(1.0 + z) - 1.0)))

    r = resid_fn(p)
    best_loss = loss_of(r)
    for _ in range(max_iter):
        # Numerical Jacobian
        J = np.empty((len(r), n), dtype=np.float64)
        for j in range(n):
            h = max(abs(p[j]) * 1e-4, 1e-5)
            pj = p[j]
            p_plus = p.copy()
            p_plus[j] = min(ub[j], pj + h)
            dh = p_plus[j] - pj
            if dh < 1e-12:
                p_plus[j] = max(lb[j], pj - h)
                dh = p_plus[j] - pj
            J[:, j] = (resid_fn(p_plus) - r) / dh
        # IRLS weights for soft_l1: w = 1 / sqrt(1 + (r/f_scale)^2)
        w = 1.0 / np.sqrt(1.0 + (r / f_scale) ** 2)
        Jw = J * w[:, None]
        H = J.T @ Jw
        g = Jw.T @ r
        diag = np.maximum(np.diag(H), 1e-8)
        accepted = False
        for _ in range(8):
            try:
                step = np.linalg.solve(H + lam * np.diag(diag), -g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            p_new = np.clip(p + step, lb, ub)
            r_new = resid_fn(p_new)
            l_new = loss_of(r_new)
            if l_new < best_loss:
                p, r, best_loss = p_new, r_new, l_new
                lam = max(lam * 0.5, 1e-6)
                accepted = True
                break
            lam *= 4.0
        if not accepted or np.max(np.abs(step)) < 1e-7:
            break
    return p


def load_records(run_dir: Path) -> List[dict]:
    recs = []
    for name in ("cal_dot_d1.jsonl", "cal_dot_d23.jsonl", "cal_dot_d4.jsonl"):
        p = run_dir / name
        if not p.exists():
            continue
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                if r.get("status") != "OK":
                    continue
                # Use robust trimmed-low median (2nd smallest of 5 or 3rd smallest of 7)
                # to reject rare transient host/background contention spikes (e.g. 120 us spikes).
                s = sorted(r["samples_us"])
                # Check if median itself is an obvious external contention spike (>2x min_us and >5us)
                med = statistics.median(s)
                if len(s) >= 5 and med > 1.8 * s[0] and (med - s[0]) > 5.0:
                    r["clean_us"] = s[1]
                    r["spiked"] = True
                else:
                    r["clean_us"] = med
                    r["spiked"] = False
                recs.append(r)
    return recs


def extract_features(r: dict) -> dict:
    BM, BN, BK = r["BM"], r["BN"], r["BK"]
    K = r["K"]
    g = r["grid"]
    mode = r["mode"]
    F = r["factor"]
    W = r["num_warps"]
    cold = 1.0 if r["residency"] == "cold" else 0.0
    var = r["variant"]

    # Bytes per operand (fp16/bf16 = 2 bytes)
    b_a = BM * BK * 2.0
    b_b = BK * BN * 2.0
    b_out_f32 = BM * BN * 4.0

    # Variant semantics
    n_k_a = 0 if var == "hoist_ab" else 1
    n_k_b = 1 if var in ("fresh_ab", "st1_f32", "st2_f32", "st1_f16", "direct", "epi_muladd", "epi_relu", "epi_bias_relu", "kloop8_epi_bias") else 0
    # Note: for K=1 (straight-line), hoist_ab/hoist_b/fresh_ab all load A once & B once!
    if K == 1:
        n_hoist_a, n_hoist_b = 1, 1
        n_loop_a, n_loop_b = 0, 0
    else:
        n_hoist_a = 1 if n_k_a == 0 else 0
        n_hoist_b = 1 if n_k_b == 0 else 0
        n_loop_a = n_k_a
        n_loop_b = n_k_b

    n_stores = 2 if var == "st2_f32" else 1
    out_elem_bytes = 2.0 if var == "st1_f16" else 4.0
    b_out = BM * BN * out_elem_bytes
    is_cast_f16 = 1.0 if var == "st1_f16" else 0.0
    is_epilogue = 1.0 if var in ("epi_muladd", "epi_relu", "epi_bias_relu", "kloop8_epi_bias") else 0.0
    has_bias_load = 1.0 if var in ("epi_bias_relu", "kloop8_epi_bias") else 0.0
    b_bias = BM * BN * 4.0 if has_bias_load else 0.0

    return {
        "BM": float(BM), "BN": float(BN), "BK": float(BK),
        "K": float(K), "grid": float(g), "mode": mode, "F": float(F), "W": float(W),
        "cold": cold, "flops": 2.0 * BM * BN * BK,
        "b_a": b_a, "b_b": b_b, "b_out": b_out, "b_out_f32": b_out_f32, "b_bias": b_bias,
        "n_hoist_a": float(n_hoist_a), "n_hoist_b": float(n_hoist_b),
        "n_loop_a": float(n_loop_a), "n_loop_b": float(n_loop_b),
        "n_stores": float(n_stores), "is_cast_f16": is_cast_f16,
        "is_epilogue": is_epilogue, "has_bias_load": has_bias_load,
        "suite": r["suite"], "variant": var, "dtype": r["dtype"],
    }


# ---------------------------------------------------------------------------
# Compact Physical Model: SIMD (19 parameters)
# ---------------------------------------------------------------------------

def eval_simd_ns(f: dict, p: np.ndarray) -> float:
    """Predict whole-kernel elapsed time (ns) for SIMD dot kernel."""
    (
        launch_1_hot, launch_1_cold,          # 0, 1: single-core launch (ns)
        mc_sync_hot, mc_sync_cold,            # 2, 3: multi-core AIC sync envelope (g>=28)
        mac_g1, mac_mc, mac_sqrt_flop,        # 4, 5, 6: pure Cube L1->L0->MAC per dot
        l1_lat_g1_hot, l1_lat_g1_cold,        # 7, 8: g=1 GM->L1 latency
        l1_lat_mc_hot, l1_lat_mc_cold,        # 9, 10: multi-core GM->L1 latency per wave
        l1_bw_hot_per_wave, l1_bw_cold_per_wave,  # 11, 12: GM->L1 effective BW (B/ns per 56-wave)
        fix_lat, fix_bw,                      # 13, 14: Fixpipe L0C->GM store (per wave)
        cast_f16_cv,                          # 15: f32->f16 cast CV overhead
        epi_cv_lat, epi_cv_bw,                # 16, 17: D3 dot->UB->vec->GM CV handoff
        epi_bias_cold_mult,                   # 18: extra cold multiplier for epilogue bias load
        sl_cold_wave_lat,                     # 19: straight-line cold wave fill delta
        k1_wave_scale,                        # 20: wave amortization for K=1 vs K>1
    ) = p

    g = f["grid"]
    K = f["K"]
    cold = f["cold"]
    flops = f["flops"]
    b_a, b_b, b_out, b_bias = f["b_a"], f["b_b"], f["b_out"], f["b_bias"]

    # Multi-core AIC ramp: 0 at g=1, 1 at g>=28
    mc_frac = 0.0 if g <= 1.0 else min(1.0, (g - 1.0) / 27.0)
    waves_56 = max(1.0, math.ceil(g / 56.0))
    core_load_scale = 0.0 if g <= 1.0 else min(1.0, g / 56.0)

    # Physical cold HBM fill ramp: even 0.2 MB multi-core read has partial cold DRAM fill
    # (only g=1 tiny tiles < 16 KB stay completely L2-warm).
    b_loop_ld = f["n_loop_a"] * b_a + f["n_loop_b"] * b_b
    b_hoist_ld = f["n_hoist_a"] * b_a + f["n_hoist_b"] * b_b
    tot_read_mb = g * (b_hoist_ld + (K * b_loop_ld if K > 1.0 else 0.0) + b_bias) / (1024.0 * 1024.0)
    cold_hbm = cold * min(1.0, max(0.0, (tot_read_mb - 0.08) / 0.80))
    cold_g1 = cold
    cold_eff = cold_g1 * (1.0 - mc_frac) + cold_hbm * mc_frac

    # 1. Launch + multi-core AIC sync
    t_launch = (launch_1_hot + cold * (launch_1_cold - launch_1_hot)) + \
               mc_frac * (mc_sync_hot + cold_hbm * (mc_sync_cold - mc_sync_hot))

    # 2. Pure Cube MAC per dot
    t_mac_base = mac_g1 + mc_frac * (mac_mc - mac_g1)
    t_mac = t_mac_base + mac_sqrt_flop * max(0.0, math.sqrt(flops) - math.sqrt(8192.0))

    # 3. D1: GM->L1 load + Cube MAC per K-iter
    def gm_to_l1_cost(nbytes: float) -> float:
        if nbytes <= 0.0:
            return 0.0
        lat_g1 = l1_lat_g1_hot + cold_g1 * (l1_lat_g1_cold - l1_lat_g1_hot)
        lat_mc = l1_lat_mc_hot + cold_hbm * (l1_lat_mc_cold - l1_lat_mc_hot)
        lat = lat_g1 * (1.0 - mc_frac) + lat_mc * mc_frac
        bw_mc = l1_bw_hot_per_wave + cold_hbm * (l1_bw_cold_per_wave - l1_bw_hot_per_wave)
        bw = 190.0 * (1.0 - core_load_scale) + bw_mc * core_load_scale
        return lat + nbytes / max(bw, 1.0)

    if K > 1.0:
        t_k_ld = gm_to_l1_cost(b_loop_ld)
        t_iter = max(t_mac, t_k_ld) if b_loop_ld > 0.0 else t_mac
        t_hoist = 0.25 * gm_to_l1_cost(b_hoist_ld)
        t_d1_wave = t_hoist + K * t_iter
    else:
        t_sl_ld = gm_to_l1_cost(b_hoist_ld)
        sl_scale = 1.0 - mc_frac * (1.0 - k1_wave_scale)
        t_d1_wave = sl_scale * max(t_mac, t_sl_ld) + (cold_eff * sl_cold_wave_lat * mc_frac)

    # 4. D2: dot -> GM direct Fixpipe store (or D3 epilogue)
    t_store_one = fix_lat + b_out / max(fix_bw, 1.0)
    if f["is_epilogue"] > 0.5:
        # D3: L0C -> CV handoff -> UB vector -> MTE3 GM store (scales smoothly with output tile bytes;
        # tiny 1KB tile CV handoff overlaps with AIC wave; larger 4-16KB tiles pay full CV transfer)
        cv_scale = min(1.0, b_out / 4096.0)
        t_d23_wave = (t_store_one + cv_scale * epi_cv_lat + b_out / max(epi_cv_bw, 1.0)) * (1.0 + 0.15 * cold_eff)
        if f["has_bias_load"] > 0.5:
            # Pure byte-proportional bias load (no artificial 120ns intercept on tiny 1KB bias!)
            bw_bias = (26.0 if cold_hbm > 0.5 else 95.0) if mc_frac > 0.5 else 160.0
            t_d23_wave += (b_bias / bw_bias) * (1.0 + cold_eff * (epi_bias_cold_mult - 1.0))
    else:
        # D2 direct Fixpipe store (1x or 2x) + optional f16 cast (paid once, not per wave!)
        t_d23_wave = f["n_stores"] * t_store_one * (1.0 + 0.25 * cold_eff)

    wave_eff = 0.55 if (1.0 < g <= 28.0) else waves_56
    if g <= 1.0:
        wave_eff = 1.0

    t_body = wave_eff * (t_d1_wave + t_d23_wave) + f["is_cast_f16"] * cast_f16_cv
    if mc_frac > 0.5 and K > 1.0:
        return t_launch + max(0.0, t_body - 0.35 * (mc_sync_hot + cold_hbm * (mc_sync_cold - mc_sync_hot)))
    return t_launch + t_body


# ---------------------------------------------------------------------------
# Compact Physical Model: SIMT (22 parameters)
# ---------------------------------------------------------------------------

def eval_simt_ns(f: dict, p: np.ndarray) -> float:
    """Predict whole-kernel elapsed time (ns) for SIMT dot kernel (F=1/2/4, W=4/8/16)."""
    (
        launch_hot, launch_cold,              # 0, 1: SIMT launch envelope (ns)
        mc_sync,                              # 2: small multi-core sync (g>=28)
        # Pure SIMT FMA dot (hoist_ab): base throughput + shape factor + F scaling
        fma_c0, fma_per_flop_16, fma_per_flop_big,  # 3, 4, 5
        fma_f2_mult, fma_f4_mult,             # 6, 7: wave-time ratio for F=2 and F=4 vs F=1
        fma_w_gain,                           # 8: extra warp gain when W>4 at F=1
        # D1 Operand-A ([M, K]) load delta
        lda_hot_0, lda_hot_bw, lda_cold_add,  # 9, 10, 11
        # D1 Operand-B ([K, N]) K-row strided load + layout transpose delta
        ldb_krow_16, ldb_krow_32, ldb_krow_64, # 12, 13, 14: ns per BK row for BN<=16 / BN=32 / BN>=64
        ldb_f2_mult, ldb_f4_mult,             # 15, 16: F scaling of B-load per wave
        ldb_cold_56_mult,                     # 17: cold multi-core HBM contention multiplier on B-load
        # D2 Direct store (fma_to_row_major -> GM) + shared-memory spill
        st_lat, st_bw,                        # 18, 19
        spill_g1_slope, spill_mc_slope,       # 20, 21: shared/UB spill when F * ws > 56 KB
        # D3 Epilogue bias load
        epi_bias_hot_bw, epi_bias_cold_bw,    # 22, 23
        # Straight-line (K=1) setup & epilogue schedule fusion
        sl_a_lat, sl_b_cold_mult,             # 24, 25
        fma_n32_extra,                        # 26: narrow-M wide-N (16x32) extra FMA factor
        fma_size_f2_slope, fma_size_f4_slope, # 27, 28: independent F=2 and F=4 tile-size slopes
        epi_sl_cold_discount,                 # 29: epilogue register-fusion discount on K=1 cold B-load
        epi_hot_credit,                       # 30: SIMT epilogue register-fusion credit vs bare dot store
        launch_f_step,                        # 31: extra launch warp-group sync per log2(F)
        epi_kloop_f2_mult,                    # 32: K-loop+epilogue register-step factor at F=2 (32x32+ tiles)
        epi_kloop_f14_mult,                   # 33: K-loop+epilogue fused-accum factor at F=1/4 (32x32+ tiles)
    ) = p

    g = f["grid"]
    K = f["K"]
    F = f["F"]
    W = f["W"]
    cold = f["cold"]
    BM, BN, BK = f["BM"], f["BN"], f["BK"]
    flops = f["flops"]
    b_a, b_b, b_out, b_bias = f["b_a"], f["b_b"], f["b_out"], f["b_bias"]

    # Physical SIMT wave scheduling on 56 AIV cores
    n_phys_progs = math.ceil(g / F)
    waves = max(1.0, math.ceil(n_phys_progs / 56.0))
    c_act = min(56.0, float(n_phys_progs))
    b_loop_ld = f["n_loop_a"] * b_a + f["n_loop_b"] * b_b
    b_hoist_ld = f["n_hoist_a"] * b_a + f["n_hoist_b"] * b_b
    tot_read_mb = g * (b_hoist_ld + (K * b_loop_ld if K > 1.0 else 0.0) + b_bias) / (1024.0 * 1024.0)
    hbm_size_ramp = min(1.0, max(0.0, (tot_read_mb - 0.10) / 0.70))
    cold_mc_ramp = 0.0 if g <= 1.0 else math.sqrt(c_act / 56.0) * hbm_size_ramp
    w_cold_hide = 1.0 / math.sqrt(max(1.0, W / 4.0))
    mc_frac = 0.0 if g <= 1.0 else min(1.0, c_act / 28.0)

    # 1. Launch
    t_launch = (launch_hot + cold * (launch_cold - launch_hot)) + mc_frac * mc_sync + launch_f_step * math.log2(F)

    # 2. Pure SIMT FMA dot per iter per wave
    if flops <= 8192.0:
        t_fma_f1 = fma_c0 + flops * fma_per_flop_16
    else:
        aspect = max(0.0, BN / BM - 1.0)
        t_fma_f1 = fma_c0 + flops * fma_per_flop_big * (1.0 + fma_n32_extra * aspect)
        if flops >= 200000.0:
            t_fma_f1 *= 0.80

    # Tile-size-aware F scaling: when g < F (e.g. g=1 with F=2/4), only g programs are active
    # and the remaining (F-g) warp groups are predicated off (lower active FMA/memory load).
    active_frac = min(1.0, g / max(1.0, F))
    pred_blend = 0.45 + 0.55 * active_frac  # 0.45 at g=1 (predicated tail), 1.0 when g >= F (full group)
    tile_log = max(0.0, math.log2(max(256.0, BM * BN) / 256.0))
    over_f4 = max(1.0, F / 4.0)
    if F <= 1.0:
        f_fma_scale = 1.0
    elif F <= 2.0:
        f_fma_scale = 1.0 + pred_blend * ((fma_f2_mult - 1.0) + fma_size_f2_slope * tile_log)
    else:
        f_fma_scale = (1.0 + pred_blend * ((fma_f4_mult - 1.0) + fma_size_f4_slope * tile_log)) * over_f4

    w_scale = 1.0 / (1.0 + fma_w_gain * max(0.0, math.log2(W / 4.0)))
    t_fma = t_fma_f1 * f_fma_scale * w_scale

    # 3. D1 Operand-A & Operand-B load deltas per wave
    def ld_a_cost() -> float:
        base_hot = lda_hot_0 + b_a / max(lda_hot_bw, 0.5)
        # On 32x32+ tiles, contiguous A-load hides heavily under FMA (D1 hoist_b - hoist_ab = +38..240ns!)
        hide = 0.15 if (flops >= 65536.0 and BM <= 32.0) else (0.35 if flops >= 65536.0 else 1.0)
        f_sc = (1.0 + 0.25 * math.log2(F)) * over_f4
        return (base_hot * hide + cold * cold_mc_ramp * w_cold_hide * lda_cold_add) * f_sc

    def ld_b_cost(is_sl: bool) -> float:
        # Physical B ([BK, BN]) K-row strided load + shared transpose cost:
        # Interpolate per-K-row rate across BN=16 (32B row), BN=32 (64B half-line), BN=64 (128B full-line coalesced),
        # with mild K-depth register-unroll scaling when BK >= 32.
        if BN <= 16.0:
            per_krow = ldb_krow_16
        elif BN <= 32.0:
            t_interp = (BN - 16.0) / 16.0
            per_krow = ldb_krow_16 * (1.0 - t_interp) + ldb_krow_32 * t_interp
        else:
            t_interp = min(1.0, (BN - 32.0) / 32.0)
            per_krow = ldb_krow_32 * (1.0 - t_interp) + ldb_krow_64 * t_interp
        bk_unroll = 1.0 + 0.22 * max(0.0, min(1.0, (BK - 16.0) / 16.0))
        base_hot = BK * per_krow * bk_unroll
        if F <= 1.0:
            f_sc = 1.0
        elif F <= 2.0:
            f_sc = ldb_f2_mult + 0.12 * tile_log
        else:
            f_sc = (ldb_f4_mult + 0.12 * tile_log) * over_f4
        c_mult = sl_b_cold_mult if is_sl else ldb_cold_56_mult
        if is_sl and f["is_epilogue"] > 0.5:
            c_mult = 1.0 + (c_mult - 1.0) * epi_sl_cold_discount
        cold_mult = 1.0 + cold * cold_mc_ramp * w_cold_hide * (c_mult - 1.0)
        return base_hot * f_sc * cold_mult

    if K > 1.0:
        t_iter = t_fma
        if f["n_loop_a"] > 0.5:
            t_iter += ld_a_cost()
        if f["n_loop_b"] > 0.5:
            t_iter += ld_b_cost(is_sl=False)
        # Fused vector epilogue after a large-tile K-loop shifts register allocation inside the loop
        # (proven on d3 kloop8_epi_bias 32x32x32: F=2 crosses 8-warp register step ~+12%, F=1/4 save ~-8%).
        if f["is_epilogue"] > 0.5 and BM * BN >= 1024.0:
            if 1.5 < F < 2.5:
                t_iter *= epi_kloop_f2_mult
            else:
                t_iter *= epi_kloop_f14_mult
        t_hoist = 0.0
        if f["n_hoist_a"] > 0.5:
            t_hoist += ld_a_cost()
        if f["n_hoist_b"] > 0.5:
            t_hoist += ld_b_cost(is_sl=True)
        t_d1_wave = t_hoist + K * t_iter
    else:
        # Match ld_a_cost() hiding physics: 32x32 tiles hide A-load better behind FMA than 64x32/64x64
        sl_a_hide = 0.65 if (flops >= 65536.0 and BM <= 32.0) else 1.0
        t_d1_wave = t_fma + sl_a_hide * sl_a_lat * w_cold_hide * (1.0 + 0.15 * math.log2(F)) * over_f4 * (1.0 + 0.65 * cold * cold_mc_ramp) + ld_b_cost(is_sl=True)

    # 4. D2 Store (fma_to_row_major -> GM) + shared/UB spill on total working set F * (b_a + b_b + b_out) > 56 KB
    t_st_one = (st_lat + b_out / max(st_bw, 0.5)) * (1.0 + 0.18 * math.log2(F)) * over_f4 * (1.0 + 0.20 * cold * cold_mc_ramp)
    ws_kb = F * (b_a + b_b + b_out) / 1024.0
    spill_excess = max(0.0, ws_kb - 56.0)
    spill_mc_frac = min(1.0, max(0.0, (c_act - 14.0) / 42.0))
    spill_rate = spill_g1_slope * (1.0 - spill_mc_frac) + spill_mc_slope * spill_mc_frac
    t_spill = spill_rate * spill_excess * (1.0 + 0.55 * (f["n_stores"] - 1.0)) * (1.0 + 0.12 * cold)
    if f["is_epilogue"] > 0.5 and f["has_bias_load"] < 0.5:
        t_spill *= 0.25
    elif f["is_epilogue"] > 0.5 and f["has_bias_load"] > 0.5:
        t_spill *= 0.50

    # 2nd store from same dot accumulator shares fma_to_row_major conversion, adding only GM write
    store_mult = 1.0 + 0.15 * max(0.0, f["n_stores"] - 1.0)
    t_d23_wave = store_mult * t_st_one + t_spill
    if f["is_epilogue"] > 0.5 and K <= 1.0:
        t_d23_wave = max(0.0, t_d23_wave - epi_hot_credit * (1.0 + 0.3 * tile_log) * (1.0 + 0.65 * math.log2(F)))

    # D3 Epilogue bias load: pure byte-proportional (contiguous row-major load overlaps cleanly across F warp groups)
    if f["has_bias_load"] > 0.5:
        bw_bi = epi_bias_cold_bw if (cold and cold_mc_ramp > 0.3) else epi_bias_hot_bw
        t_d23_wave += (b_bias / max(bw_bi, 0.5)) * (1.0 + 0.05 * math.log2(F))

    return t_launch + waves * (t_d1_wave + t_d23_wave)


def fit_mode(records: List[dict], mode: str):
    sub = [r for r in records if r["mode"] == mode and not r["spiked"]]
    feats = [extract_features(r) for r in sub]
    y_ns = np.array([r["clean_us"] * 1000.0 for r in sub], dtype=np.float64)

    if mode == "simd":
        p0 = np.array([
            800.0, 1050.0,          # launch_1_hot, cold
            2650.0, 2900.0,         # mc_sync_hot, cold
            45.0, 115.0, 0.10,      # mac_g1, mac_mc, mac_sqrt_flop
            60.0, 160.0,            # l1_lat_g1_hot, cold
            120.0, 325.0,           # l1_lat_mc_hot, cold
            105.0, 28.5,            # l1_bw_hot, cold (B/ns per 56-wave)
            110.0, 120.0,           # fix_lat, fix_bw
            350.0,                  # cast_f16_cv
            220.0, 60.0,            # epi_cv_lat, epi_cv_bw
            2.0,                    # epi_bias_cold_mult
            120.0,                  # sl_cold_wave_lat
            0.55,                   # k1_wave_scale
        ])
        lb = np.array([300, 300, 1000, 1000, 5, 30, 0.0, 10, 20, 20, 80, 10, 5, 10, 10, 0, 10, 5, 0.5, 0, 0.1])
        ub = np.array([2000, 2500, 4500, 5000, 200, 300, 5.0, 400, 600, 400, 700, 500, 200, 600, 500, 1500, 1500, 500, 10.0, 1000, 2.0])
        eval_fn = eval_simd_ns
        names = [
            "launch_1_hot", "launch_1_cold", "mc_sync_hot", "mc_sync_cold",
            "mac_g1", "mac_mc", "mac_sqrt_flop",
            "l1_lat_g1_hot", "l1_lat_g1_cold", "l1_lat_mc_hot", "l1_lat_mc_cold",
            "l1_bw_hot_per_wave", "l1_bw_cold_per_wave",
            "fix_lat", "fix_bw", "cast_f16_cv", "epi_cv_lat", "epi_cv_bw",
            "epi_bias_cold_mult", "sl_cold_wave_lat", "k1_wave_scale",
        ]
    else:
        p0 = np.array([
            800.0, 950.0, 600.0,
            20.0, 0.013, 0.024,
            1.15, 1.85, 0.08,
            120.0, 8.0, 220.0,
            15.0, 50.0, 42.0,
            0.85, 1.00, 2.80,
            80.0, 17.0, 100.0, 480.0,
            30.0, 10.0,
            220.0, 2.6, 0.35,
            0.10, 0.25, 0.40, 180.0, 120.0, 1.12, 0.92,
        ])
        lb = np.array([
            300, 300, 0,
            0, 0.002, 0.005,
            1.05, 1.55, 0.0,
            0, 0.5, 80.0,
            3.0, 10.0, 10.0,
            0.65, 0.65, 1.2,
            0, 1.0, 0.0, 0.0,
            1.0, 0.5,
            0, 1.0, 0.0,
            0.05, 0.0, 0.05, 0.0, 0.0, 0.90, 0.75,
        ])
        ub = np.array([
            2000, 2500, 1500,
            500, 0.1, 0.1,
            2.0, 3.5, 1.0,
            1000, 200, 1500,
            80.0, 150.0, 150.0,
            2.0, 2.5, 4.5,
            1000, 200, 1000.0, 2000.0,
            200, 200,
            1000, 5.0, 2.0,
            0.35, 0.80, 1.2, 1000.0, 600.0, 1.40, 1.15,
        ])
        eval_fn = eval_simt_ns
        names = [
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

    def resid(p):
        preds = np.array([eval_fn(f, p) for f in feats], dtype=np.float64)
        # Relative error with soft_l1 loss for robustness to any remaining hardware noise
        return (preds - y_ns) / np.maximum(y_ns, 500.0)

    p_opt = lm_fit(resid, p0, lb, ub, f_scale=0.08, max_iter=80)
    preds = np.array([eval_fn(f, p_opt) for f in feats], dtype=np.float64)
    rel_err = np.abs(preds - y_ns) / y_ns * 100.0

    print(f"\n================ FIT RESULT: {mode.upper()} ({len(p_opt)} params, {len(sub)} points) ================")
    print(f"ALL {mode}: MAPE={rel_err.mean():.2f}%  MedAPE={np.median(rel_err):.2f}%  <=10%={(rel_err<=10).mean()*100:.1f}%  <=15%={(rel_err<=15).mean()*100:.1f}%  <=25%={(rel_err<=25).mean()*100:.1f}%")

    # Breakdown by suite & residency
    for suite in ("d1", "d2", "d3", "d4_bf16", "d4_grid", "d4_warps"):
        for residency in ("cold", "hot"):
            idxs = [i for i, r in enumerate(sub) if r["suite"] == suite and r["residency"] == residency]
            if not idxs:
                continue
            e = rel_err[idxs]
            print(f"  {suite:8s} {residency:4s} (n={len(idxs):3d}): MAPE={e.mean():5.2f}%  MedAPE={np.median(e):5.2f}%  <=10%={(e<=10).mean()*100:5.1f}%  <=15%={(e<=15).mean()*100:5.1f}%")

    # Worst 12 outliers
    worst = np.argsort(-rel_err)[:12]
    print("  Worst 12:")
    for i in worst:
        r = sub[i]
        signed = (preds[i] - y_ns[i]) / y_ns[i] * 100.0
        print(f"    {r['suite']:7s} {r['residency']:4s} {r['variant']:14s} {r['BM']:2d}x{r['BN']:2d}x{r['BK']:2d} K={r['K']:2d} g={r['grid']:3d} F={r['factor']} W={r['num_warps']:2d}: meas={y_ns[i]/1000:7.2f} pred={preds[i]/1000:7.2f} err={signed:+6.1f}%")

    return dict(zip(names, [round(float(x), 6) for x in p_opt]))


def main():
    run_dir = Path("/home/c00946898/cal_f1_1128/calibration_dot/runs")
    recs = load_records(run_dir)
    n_spiked = sum(1 for r in recs if r["spiked"])
    print(f"Loaded {len(recs)} records ({n_spiked} spike-cleaned)")
    simd_p = fit_mode(recs, "simd")
    simt_p = fit_mode(recs, "simt")
    out = {"simd": simd_p, "simt": simt_p}
    out_path = Path("/home/c00946898/cal_f1_1128/calibration_dot/fitted_dot_ldst_v1.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path} ({len(simd_p)}+{len(simt_p)}={len(simd_p)+len(simt_p)} params)")


if __name__ == "__main__":
    main()
