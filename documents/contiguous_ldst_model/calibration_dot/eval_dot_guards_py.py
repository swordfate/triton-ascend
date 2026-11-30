#!/usr/bin/env python3
"""Evaluate fitted dot load/store model against unseen 48-route dot guard suite (hot & cold)
and print calibration diagnostics for K-loop & epilogue scaling."""
import json
from pathlib import Path
import numpy as np
import fit_dot_ldst_model as fm


def main():
    fit_path = Path("/home/c00946898/cal_f1_1128/calibration_dot/fitted_dot_ldst_v1.json")
    meas_path = Path("/home/c00946898/cal_f1_1128/guard_dot/runs/ground_truth/dot_guards_measured.json")
    fit = json.loads(fit_path.read_text())
    p_simd = np.array(list(fit["simd"].values()), dtype=float)
    p_simt = np.array(list(fit["simt"].values()), dtype=float)
    meas = json.loads(meas_path.read_text())

    kind_to_var = {
        "sl": "fresh_ab",
        "sl_f16out": "st1_f16",
        "dual_store": "st2_f32",
        "kloop_fresh": "fresh_ab",
        "kloop_hoistb": "hoist_b",
        "epi_relu": "epi_relu",
        "epi_bias_relu": "epi_bias_relu",
        "kloop_epi_bias": "kloop8_epi_bias",
    }

    for res in ("hot", "cold"):
        errs = []
        fails = []
        for r in meas:
            if r["residency"] != res:
                continue
            rec = {
                "BM": r["BM"], "BN": r["BN"], "BK": r["BK"], "K": r["K"],
                "grid": r["grid"], "mode": r["mode"], "factor": r["factor"], "num_warps": 4,
                "residency": res, "variant": kind_to_var[r["kind"]], "suite": "guard", "dtype": r["dtype"],
            }
            f = fm.extract_features(rec)
            pred = (fm.eval_simd_ns(f, p_simd) if r["mode"] == "simd" else fm.eval_simt_ns(f, p_simt)) / 1000.0
            m = r["median_us"]
            err = (pred - m) / m * 100.0
            errs.append(abs(err))
            if abs(err) >= 10.0:
                fails.append((r["case"], r["route"], m, pred, err))
        print(f"\n[{res.upper()}] PASS(<10%): {sum(e < 10 for e in errs)}/{len(errs)} | "
              f"MAPE={np.mean(errs):.2f}% | MedAPE={np.median(errs):.2f}% | Max={np.max(errs):.2f}%")
        for c, rt, m, p, e in fails:
            print(f"  FAIL {c:34s} {rt:7s} meas={m:7.3f} pred={p:7.3f} err={e:+6.2f}%")

    print("\n=== CAL K-LOOP 32x32x32 g=224 SIMT ===")
    cal_dir = Path("/home/c00946898/cal_f1_1128/calibration_dot/runs")
    rows = []
    for fn in ("cal_dot_d1.jsonl", "cal_dot_d23.jsonl", "cal_dot_d4.jsonl"):
        for line in (cal_dir / fn).read_text().splitlines():
            r = json.loads(line)
            if r["mode"] == "simt" and r["grid"] == 224 and r["num_warps"] == 4 and r["BM"] == 32 and r["BN"] == 32 and r["K"] in (4, 8, 16) and r["variant"] in ("fresh_ab", "kloop8_epi_bias"):
                rows.append(r)
    for r in sorted(rows, key=lambda x: (x["residency"], x["K"], x["variant"], x["factor"])):
        print(f"  {r['residency']:4s} {r['variant']:16s} K={r['K']:2d} F={r['factor']} ({r['suite']}): {r['median_us']:7.2f} us")


if __name__ == "__main__":
    main()
