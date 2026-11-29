"""离线汇总全部三套守护验证集（F=1 106 路 + SB F>1 32 路 + P0/P1 扩展 49 路 = 187 路）在最新 v3 模型下的精度与选路表现。"""
import csv
import json
import statistics
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "calibration_f1"))

from fit_f1_model import ContigF1CostModel  # noqa: E402
import guard_contig_f1 as GF  # noqa: E402
import guard_sb_f as GSB  # noqa: E402
import guard_ext_p0p1 as GEXT  # noqa: E402


def main():
    model_path = _HERE.parent / "calibration_f1" / "fitted_f1_model.json"
    model = ContigF1CostModel(json.loads(model_path.read_text(encoding="utf-8")))

    def _stats(errs):
        es = sorted(abs(x) for x in errs if x is not None)
        if not es:
            return "N/A"
        return (f"N={len(es):>3d}  MAPE={statistics.mean(es):5.1f}%  MedAPE={statistics.median(es):5.1f}%  "
                f"<=15%:{sum(1 for e in es if e<=15)/len(es)*100:4.0f}%  <=25%:{sum(1 for e in es if e<=25)/len(es)*100:4.0f}%")

    # 1. F=1 Guard (106 routes)
    f1_csv = _HERE / "runs" / "run_1128" / "guard_comparison.csv"
    f1_cases = {c["cid"]: c for c in GF.build_guard_cases()}
    f1_new, f1_base = [], []
    with f1_csv.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            c = f1_cases[r["cid"]]
            body = GF.predict_new_f1_body_ns(model, c, r["mode"], int(r["W"])) / 1000.0
            tot = float(r["launch_us"]) + body
            real = float(r["real_us"])
            f1_new.append((tot - real) / real * 100.0)
            f1_base.append(float(r["err_base_pct"]) if r["err_base_pct"] else None)

    # 2. SB Guard (32 routes)
    sb_csv = _HERE / "runs" / "sb_guard_1128" / "sb_guard_comparison.csv"
    sb_cases = {c["cid"]: c for c in GSB.build_sb_guard_cases()}
    sb_new, sb_base = [], []
    sb_by_cid = {}
    with sb_csv.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            c = sb_cases[r["cid"]]
            mode, w, f = r["mode"], int(r["W"]), int(r["F"])
            body = GSB.predict_new_sb_body_ns(model, c, mode, w, f) / 1000.0
            tot = (1.68 if mode == "simd" else 1.70) + body
            real = float(r["real_us"])
            sb_new.append((tot - real) / real * 100.0)
            sb_base.append(float(r["err_base_pct"]) if r["err_base_pct"] else None)
            sb_by_cid.setdefault(r["cid"], []).append((mode, f, real, tot))

    # 3. EXT Guard (49 routes)
    ext_csv = _HERE / "runs" / "ext_guard_1128" / "ext_guard_comparison.csv"
    ext_cases = {c["cid"]: c for c in GEXT.build_ext_cases()}
    ext_new, ext_base = [], []
    ext_rows = []
    with ext_csv.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            c = ext_cases[r["cid"]]
            mode, w, f, g = r["mode"], int(r["W"]), int(r["F"]), int(r["grid"])
            _, body_ns = model.predict_stage_ops(
                mode, c["ops"], grid_logical=g, W=w, F=f, k=c.get("k", 1),
                is_loop=bool(c.get("is_loop", False)), residency=c["residency"],
                has_reduction=bool(c.get("has_reduction", False)), production_autoblockify=True,
            )
            if c.get("epilogue_store"):
                _, ep_ns = model.predict_stage_ops(
                    mode, [{"op": "store", "bytes": c["bytes"], "dtype": c["dtype"], "dep": True}],
                    grid_logical=g, W=w, F=f, k=1, is_loop=False, residency=c["residency"],
                )
                body_ns += ep_ns
            tot = GEXT.launch_us_for(mode, g) + body_ns / 1000.0
            real = float(r["real_us"])
            err = (tot - real) / real * 100.0
            ext_new.append(err)
            ext_base.append(float(r["err_base_pct"]) if r["err_base_pct"] else None)
            ext_rows.append((r["cid"], mode, w, f, real, tot, err))

    print("================ UNIFIED V3 ALL-GUARD SCOREBOARD (187 ROUTES) ================")
    print(f"F=1 Guard (106)   NEW : {_stats(f1_new)}")
    print(f"                  BASE: {_stats(f1_base)}")
    print(f"SB  Guard ( 32)   NEW : {_stats(sb_new)}")
    print(f"                  BASE: {_stats(sb_base)}")
    print(f"EXT Guard ( 49)   NEW : {_stats(ext_new)}")
    print(f"                  BASE: {_stats(ext_base)}")
    print("------------------------------------------------------------------------------")
    print(f"ALL 187 ROUTES    NEW : {_stats(f1_new + sb_new + ext_new)}")
    print(f"                  BASE: {_stats(f1_base + sb_base + ext_base)}")

    # SB optimal F check
    sb_f_regs = []
    for cid, items in sorted(sb_by_cid.items()):
        simts = [x for x in items if x[0] == "simt"]
        opt = min(simts, key=lambda x: x[2])
        pk = min(simts, key=lambda x: x[3])
        sb_f_regs.append((pk[2] - opt[2]) / opt[2] * 100.0)
    print(f"SB F-selection    NEW : <=5% {sum(1 for x in sb_f_regs if x<=5)}/{len(sb_f_regs)}, mean_regret={statistics.mean(sb_f_regs):.2f}%")

    print("\nFixed EXT e07/e08/e09 detail:")
    for cid, mode, w, f, real, tot, err in ext_rows:
        if cid.startswith(("e07", "e08", "e09")):
            print(f"  {cid:<28s} {mode:<4s} W={w:<2d} real={real:6.2f}us  new={tot:6.2f}us ({err:+5.1f}%)")


if __name__ == "__main__":
    main()
