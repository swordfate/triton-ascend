#!/usr/bin/env python3
"""Jointly fit and verify Mode 1 (mask-restricted) + Mode 2 (ptr-restricted)
SIMT alignment degradation parameters across all calibration + Exp-A1/A3 points."""
import json
import math
import statistics
from pathlib import Path

CAL_P = Path("/home/c00946898/cal_simt_align/run1/simt_align_cal.json")
ALIGN_P = Path("/home/c00946898/cal_align_probe/exp_run2/align_probe_results.json")

cal_rows = [r for r in json.loads(CAL_P.read_text()) if r.get("status") == "OK"]
align_rows = [r for r in json.loads(ALIGN_P.read_text()) if r.get("status") == "OK"]

# ---------------------------------------------------------------------------
# 1. Fit Mode 1 (mask-restricted: maskVecBytes < ptrVecBytes) on simt_align_cal.json
#    Formula: d_ns_prog = (bytes / (32 * vec_b)) * clamp(bpt, 4, 16) * c(vec_b)
# ---------------------------------------------------------------------------
def fit_mode1(rows):
    by_key = {}
    for r in rows:
        key = (r["suite"], r["dtype"], r["op"], r["blk_b"], r["K"], r["g"], r["W"], r["F"], r["regime"])
        by_key.setdefault(key, []).append(r)

    c_store = {1: [], 2: [], 4: []}
    c_copy = {1: [], 2: [], 4: []}
    c_load = {1: [], 2: [], 4: []}
    all_pts = []

    for key, grp in by_key.items():
        aligned = [x for x in grp if x.get("vec_b", 16) >= 8 and x.get("de", 16) != 0]
        if not aligned:
            aligned = [x for x in grp if x.get("vec_b", 16) >= 8]
        if not aligned:
            continue
        base_us = aligned[0]["avg_us"]
        suite, dt, op, blk_b, K, g, W, F, reg = key
        g_phys = math.ceil(g / F)
        waves = max(1.0, math.ceil(g_phys / 56.0))
        bpt = blk_b / (32.0 * W)
        for r in grp:
            vb = r["vec_b"]
            if vb >= 8 or bpt <= vb:
                continue
            d_ns_prog = (r["avg_us"] - base_us) * 1000.0 / (waves * K * F)
            denom = (blk_b / (32.0 * vb)) * min(16.0, max(4.0, bpt))
            c = d_ns_prog / denom
            if op == "store":
                c_store[vb].append(c)
            elif op == "copy":
                # Skip int8 16KB copy where aligned baseline already spilled (165-196us)
                if not (dt == "int8" and blk_b == 16384):
                    c_copy[vb].append(c)
            elif op == "load":
                c_load[vb].append(c)
            all_pts.append((r["cid"], dt, op, blk_b, K, g, W, F, reg, vb, bpt, waves, base_us, r["avg_us"], denom))

    cs = {vb: round(statistics.median(v), 4) for vb, v in c_store.items()}
    cc = {vb: round(statistics.median(v), 4) for vb, v in c_copy.items()}
    cl = {vb: round(max(0.0, cc[vb] - cs[vb]), 4) for vb in (1, 2, 4)}
    print("Mode 1 (mask-restricted) fitted coefficients (ns / (warp_inst * clamp(bpt,4,16))):")
    print("  c_mask_store:", cs)
    print("  c_mask_copy :", cc)
    print("  c_mask_load (copy - store):", cl)
    print("  c_mask_load (direct load_only median):", {vb: round(statistics.median(v), 4) for vb, v in c_load.items()})

    # Evaluate Mode 1 accuracy across ALL store + copy points (excluding int8 16KB copy spill outlier)
    errs = []
    for cid, dt, op, blk_b, K, g, W, F, reg, vb, bpt, waves, base_us, meas_us, denom in all_pts:
        if op == "load" or (op == "copy" and dt == "int8" and blk_b == 16384):
            continue
        c_eff = cs[vb] if op == "store" else (cs[vb] + cl[vb])
        pred_us = base_us + (denom * c_eff) * (waves * K * F) / 1000.0
        err = abs(pred_us - meas_us) / meas_us * 100.0
        errs.append((err, cid, meas_us, pred_us))
    errs.sort()
    n = len(errs)
    p10 = sum(1 for e, *_ in errs if e <= 10.0)
    p15 = sum(1 for e, *_ in errs if e <= 15.0)
    print(f"  Mode 1 Fit Quality (N={n}): MAPE={sum(e for e,*_ in errs)/n:.2f}% | MedAPE={errs[n//2][0]:.2f}% | <=10%={p10}/{n} ({100*p10/n:.1f}%) | <=15%={p15}/{n} ({100*p15/n:.1f}%)")
    print("  Worst 5:")
    for e, cid, m, p in errs[-5:]:
        print(f"    {cid:36s}: meas={m:7.2f} pred={p:7.2f} err={e:5.1f}%")
    return cs, cl


# ---------------------------------------------------------------------------
# 2. Fit Mode 2 (ptr-restricted: ptrVecBytes < 8 && ptrVecBytes <= maskVecBytes)
#    Formula: d_ns_prog = (bytes / (32 * vec_b)) * c_ptr(vec_b)
# ---------------------------------------------------------------------------
def fit_mode2(rows):
    # Index Exp-A1 baseoff & Exp-A3 2D packed
    idx = {(r["cid"], r["route"]): r for r in rows}
    pts_store = {1: [], 2: [], 4: []}
    pts_load = {1: [], 2: [], 4: []}
    pts_copy = {1: [], 2: [], 4: []}

    # Exp-A1: int8 (16K, 4K, 64K hot/cold), fp16 (16K), fp32 (16K)
    a1_specs = [
        ("a1_int8_16k", 16384, 8,  1, [1, 2, 31]),
        ("a1_int8_4k_hot", 4096, 16, 1, [1]),
        ("a1_int8_64k_hot", 65536, 2, 1, [1]),
        ("a1_int8_64k_cold", 65536, 16, 1, [1]),
        ("a1_fp16_16k", 16384, 8, 2, [2, 30]),
        ("a1_fp32_16k", 16384, 8, 4, [4, 8, 16]),
    ]
    print("\nMode 2 (ptr-restricted) raw ns/warp-inst:")
    for pref, blk_b, K, vb, offs in a1_specs:
        for op in ("store", "load", "copy"):
            b = idx.get((f"{pref}_{op}_off0", "simt_f1"))
            if not b:
                continue
            for off in offs:
                u = idx.get((f"{pref}_{op}_off{off}", "simt_f1"))
                if not u:
                    continue
                d_ns_prog = (u["avg_us"] - b["avg_us"]) * 1000.0 / (4 * K)
                warp_insts = blk_b / (32.0 * vb)
                c = d_ns_prog / warp_insts
                if op == "store":
                    pts_store[vb].append(c)
                elif op == "load":
                    pts_load[vb].append(c)
                else:
                    pts_copy[vb].append(c)
                print(f"  {pref}_{op}_off{off:2d} (v={vb}B): {b['avg_us']:6.2f}->{u['avg_us']:7.2f} | c={c:6.2f} ns/warp-inst")

    # Also check 2D packed (32x127_s127, 31x127_s127, fp16 32x63_s63, fp32 32x31_s31)
    print("\nExp-A3 2D packed (ptrVecBytes == maskVecBytes == eb):")
    for grp_pref, base_s, test_s, blk_b, K, vb in [
        ("a3_i8_store_stat", "32x128_s128", "32x127_s127", 4064, 16, 1),
        ("a3_i8_store_stat", "32x128_s128", "31x127_s127", 3937, 16, 1),
        ("a3_i8_copy_stat1", "32x128_s128", "32x127_s127", 4064, 16, 1),
        ("a3_i8_copy_stat1", "32x128_s128", "31x127_s127", 3937, 16, 1),
        ("a3_fp16_4k_store", "32x64_s64",   "32x63_s63",   4032, 16, 2),
        ("a3_fp16_4k_store", "32x64_s64",   "31x63_s63",   3906, 16, 2),
        ("a3_fp16_4k_copy",  "32x64_s64",   "32x63_s63",   4032, 16, 2),
        ("a3_fp16_4k_copy",  "32x64_s64",   "31x63_s63",   3906, 16, 2),
        ("a3_fp32_4k_store", "32x32_s32",   "32x31_s31",   3968, 16, 4),
        ("a3_fp32_4k_copy",  "32x32_s32",   "32x31_s31",   3968, 16, 4),
    ]:
        b = idx.get((f"{grp_pref}_{base_s}", "simt_f1"))
        u = idx.get((f"{grp_pref}_{test_s}", "simt_f1"))
        if b and u:
            d_ns_prog = (u["avg_us"] - b["avg_us"]) * 1000.0 / (4 * K)
            warp_insts = blk_b / (32.0 * vb)
            c = d_ns_prog / warp_insts
            print(f"  {grp_pref}_{test_s:11s} (v={vb}B): {b['avg_us']:6.2f}->{u['avg_us']:6.2f} | c={c:6.2f} ns/warp-inst")

    ps = {vb: round(statistics.median(v), 3) if v else 0.0 for vb, v in pts_store.items()}
    pl = {vb: round(statistics.median(v), 3) if v else 0.0 for vb, v in pts_load.items()}
    pc = {vb: round(statistics.median(v), 3) if v else 0.0 for vb, v in pts_copy.items()}
    print("\nMode 2 medians (ns/warp-inst):")
    print("  c_ptr_store:", ps)
    print("  c_ptr_load :", pl)
    print("  c_ptr_copy :", pc)


fit_mode1(cal_rows)
fit_mode2(align_rows)
