"""Superblock Factor (F > 1) 生产形态整核守护验证脚本。

在真实多波次场景（G = 224，即 4 波次 @ 56 核）下，对比：
  - 真实整核耗时（torch_npu.profiler，无 SYS_CNT 内联汇编，AutoBlockify=True 完整生效）
  - 统一连续访存模型（ContigF1CostModel Layer 5: R = W * F, G_phys = ceil(G / F)）
  - 基线 Costmodel（route.json 中 all_simt_factor_routes["1"/"2"/"4"] 及 all_simd）

同时校验两类核心指标：
  1. F ∈ {1, 2, 4} 与 SIMD 整核预测绝对误差（MAPE / MedAPE）
  2. 最优 superblock_factor（F ∈ {1, 2, 4}）选因子准确率与选路遗憾（Regret%）
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _cand in (
    _HERE,
    _HERE.parent / "calibration_f1",
    _HERE.parent / "experiments" / "common",
    _HERE.parent / "common",
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from fit_f1_model import ContigF1CostModel  # noqa: E402
import guard_contig_f1 as GF  # noqa: E402


def build_sb_guard_cases():
    return [
        dict(cid="sb01_copy_4k_g224_w4", cat="sb_straight", kernel="copy_1d", grid=224, bytes=4096,
             dtype="fp32", nl=1, ns=1, dep=True, W=4, factors=[1, 2, 4], residency="cold",
             desc="Straight 1D copy 4KB G=224 W=4 (waves 4->2->1)"),
        dict(cid="sb02_loop_carry_4k_g224_w4", cat="sb_loop", kernel="loop_carry", grid=224, bytes=4096,
             k=16, dtype="fp32", variant="carry", nl=1, ns=0, epilogue_store=True, W=4, factors=[1, 2, 4],
             residency="cold", desc="Loop carry 4KB k=16 G=224 W=4 (R=4/8/16)"),
        dict(cid="sb03_loop_copy_4k_g224_w4", cat="sb_loop", kernel="loop_copy", grid=224, bytes=4096,
             k=16, dtype="fp32", variant="store_dep", nl=1, ns=1, epilogue_store=False, W=4, factors=[1, 2, 4],
             residency="cold", desc="Loop copy 4KB k=16 G=224 W=4 (HBM RW)"),
        dict(cid="sb04_loop_carry_4k_g224_w16", cat="sb_loop", kernel="loop_carry", grid=224, bytes=4096,
             k=16, dtype="fp32", variant="carry", nl=1, ns=0, epilogue_store=True, W=16, factors=[1, 2, 4],
             residency="cold", desc="Loop carry 4KB k=16 G=224 W=16 (R=16/32/64 reg cap)"),
        dict(cid="sb05_loop_copy_8k_g224_w16", cat="sb_loop", kernel="loop_copy", grid=224, bytes=8192,
             k=16, dtype="fp32", variant="store_dep", nl=1, ns=1, epilogue_store=False, W=16, factors=[1, 2, 4],
             residency="cold", desc="Loop copy 8KB k=16 G=224 W=16 (R=16/32/64, 32KB spill)"),
        dict(cid="sb06_loop_fill_4k_g224_w8", cat="sb_loop", kernel="loop_fill", grid=224, bytes=4096,
             k=16, dtype="fp32", variant="store_only", nl=0, ns=1, epilogue_store=False, W=8, factors=[1, 2, 4],
             residency="cold", desc="Loop fill 4KB k=16 G=224 W=8 (R=8/16/32)"),
        dict(cid="sb07_loop_red_max_4k_g224_w8", cat="sb_loop", kernel="loop_red_max", grid=224, bytes=4096,
             k=16, dtype="fp32", variant="red_max", nl=1, ns=0, epilogue_store=False, W=8, factors=[1, 2, 4],
             residency="cold", desc="Loop red_max 4KB k=16 G=224 W=8 (R=8/16/32)"),
        dict(cid="sb08_loop_hot_1k_g224_w4", cat="sb_hot", kernel="loop_carry", grid=224, bytes=1024,
             k=32, dtype="fp32", variant="carry", nl=1, ns=0, epilogue_store=True, W=4, factors=[1, 2, 4],
             residency="hot", desc="L2-hot loop carry 1KB k=32 G=224 W=4 (7MB hot, pure wave win)"),
    ]


def predict_new_sb_body_ns(model: ContigF1CostModel, case: dict, mode: str, W: int, F: int) -> float:
    g = case["grid"]
    nb = case["bytes"]
    res = case.get("residency", "cold")
    dt = case.get("dtype", "fp32")
    if "k" in case:
        _, tot_ns = model.predict_loop_sb(
            mode, case["variant"], nb, case["k"], grid_logical=g, W=W, F=F,
            residency=res, nl=case.get("nl", 1), ns=case.get("ns", 0), dtype=dt,
            production_autoblockify=True,
        )
        if case.get("epilogue_store"):
            _, ep_ns = model.predict_straight_line_sb(
                mode, 0, 1, nb, grid_logical=g, W=W, F=F, residency=res, dtype=dt,
            )
            tot_ns += ep_ns
        return tot_ns
    _, tot_ns = model.predict_straight_line_sb(
        mode, case.get("nl", 0), case.get("ns", 0), nb, grid_logical=g, W=W, F=F,
        residency=res, dep_store=case.get("dep", True), dtype=dt,
    )
    return tot_ns


def extract_baseline_all_factors(doc: dict):
    """提取基线 costmodel 对 all_simd 以及 F=1,2,4 的整核耗时预测 (ns)。"""
    if not isinstance(doc, dict):
        return {}
    cand = doc.get("candidate_elapsed_costs") or {}
    cand_body = doc.get("candidate_costs") or {}
    simd_ns = cand.get("all_simd")
    simt_best_ns = cand.get("all_simt_only")
    simt_best_body = cand_body.get("all_simt_only")
    simt_fixed = (float(simt_best_ns) - float(simt_best_body)) if (simt_best_ns is not None and simt_best_body is not None) else 2180.0
    sm = doc.get("stage_model") or {}
    afr = sm.get("all_simt_factor_routes") or {}
    by_f = {}
    for f_str, f_obj in afr.items():
        if isinstance(f_obj, dict) and f_obj.get("total_system_cycles") is not None:
            by_f[int(f_str)] = float(f_obj["total_system_cycles"]) + simt_fixed
    return {
        "simd_ns": float(simd_ns) if simd_ns is not None else None,
        "simt_by_f_ns": by_f,
        "decision": doc.get("effective_decision_kind"),
        "selected_factor": doc.get("selected_superblock_factor", 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-json", default=str(_HERE.parent / "calibration_f1" / "fitted_f1_model.json"))
    ap.add_argument("--out-dir", default=str(_HERE / "runs" / "sb_guard_1128"))
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--active", type=int, default=10)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    route_dir = out_dir / "routes"
    route_dir.mkdir(parents=True, exist_ok=True)

    model = ContigF1CostModel(json.loads(Path(args.model_json).read_text(encoding="utf-8")))
    cases = build_sb_guard_cases()

    GF._ensure_npu_imports()

    # ---- Phase 1: Compile-only baseline costmodel dump (all F=1/2/4 in one route.json per case!) ----
    GF.H.setup(device=0, dry_run=True)
    base_by_cid = {}
    for case in cases:
        cid = case["cid"]
        g = case["grid"]
        w = case["W"]
        dump_file = route_dir / f"{cid}.route.json"
        if dump_file.exists():
            dump_file.unlink()
        fn, pos_args, constexpr = GF.make_call_args(case, GF.H.Slicer("hot", align_bytes=4096))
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
        try:
            fn.warmup(*pos_args, grid=(g,), **kw)
            doc = GF.parse_last_json_doc(dump_file) if dump_file.is_file() else None
            base_by_cid[cid] = extract_baseline_all_factors(doc)
        except Exception as e:
            base_by_cid[cid] = {"error": GF.H.err_text(e)}
        print(f"[SB PRED] {cid:<30s} base={base_by_cid[cid]}", flush=True)

    # ---- Phase 2: Real NPU whole-kernel profiler measurement (with pre/post canary) ----
    GF.H.setup(device=0, dry_run=False)
    h_pre, _ = GF.cal_common.canary_check(need_simt_rate=True, pass_idx=0, where="sb_guard_pre")
    if not h_pre.get("ok"):
        raise RuntimeError(f"Card unhealthy before SB guard: {h_pre}")

    # 统一使用前面实测干净的 g=56 满核固定启动开销 (simd=1.68us, simt=1.70us)
    LAUNCH_US = {"simd": 1.68, "simt": 1.70}

    rows = []
    for case in cases:
        cid = case["cid"]
        g = case["grid"]
        w = case["W"]
        res = case["residency"]
        binfo = base_by_cid.get(cid, {})

        routes = [("simd", 4, 1)] + [("simt", w, f) for f in case["factors"]]
        for mode, rw, f in routes:
            fn, _, constexpr = GF.make_call_args(case, GF.H.Slicer("hot", align_bytes=4096))
            kw = dict(constexpr)
            kw.update({
                "num_warps": rw,
                "compile_on_910_95": True,
                "compile_mode": "simd" if mode == "simd" else "simt_only",
                "superblock_factor": f,
                "auto_simt_scope_mode": "off",
            })

            def _next_args():
                _, pos_a, _ = GF.make_call_args(case, GF.H.Slicer(res, align_bytes=4096))
                return pos_a

            med_us, min_us, max_us, n_s = GF.measure_kernel_profiler_us(
                fn, _next_args, g, kw, warmup=args.warmup, active=args.active
            )
            new_body_us = predict_new_sb_body_ns(model, case, mode, rw, f) / 1000.0
            new_tot_us = LAUNCH_US[mode] + new_body_us
            base_ns = binfo.get("simd_ns") if mode == "simd" else (binfo.get("simt_by_f_ns") or {}).get(f)
            base_us = (base_ns / 1000.0) if base_ns is not None else None
            err_new = (new_tot_us - med_us) / med_us * 100.0
            err_base = ((base_us - med_us) / med_us * 100.0) if base_us is not None else None

            row = {
                "cid": cid, "mode": mode, "W": rw, "F": f, "R": rw * f, "grid": g,
                "bytes_per_prog": case["bytes"], "residency": res,
                "real_us": round(med_us, 2), "new_body_us": round(new_body_us, 2),
                "new_tot_us": round(new_tot_us, 2), "err_new_pct": round(err_new, 1),
                "base_us": round(base_us, 2) if base_us is not None else None,
                "err_base_pct": round(err_base, 1) if err_base is not None else None,
            }
            rows.append(row)
            bs = f"{base_us:6.2f}us ({err_base:+5.1f}%)" if base_us is not None else "N/A"
            print(f"[SB MEAS] {cid:<28s} {mode:<4s} W={rw:<2d} F={f} (R={rw*f:<2d})  "
                  f"real={med_us:6.2f}us  new={new_tot_us:6.2f}us ({err_new:+5.1f}%)  base={bs}", flush=True)

    h_post, _ = GF.cal_common.canary_check(need_simt_rate=True, pass_idx=0, where="sb_guard_post")

    # ---- Phase 3: Save CSV + Markdown Summary ----
    csv_path = out_dir / "sb_guard_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)

    def _stat(sub, fld):
        es = sorted(abs(r[fld]) for r in sub if r[fld] is not None)
        if not es:
            return "N/A"
        return (f"MAPE **{statistics.mean(es):.1f}%** / MedAPE {statistics.median(es):.1f}% / "
                f"≤25%: {sum(1 for e in es if e <= 25)/len(es)*100:.0f}%")

    # 选最优 F (在 F=1,2,4 中选) + 全候选选优 (SIMD vs SIMT F=1/2/4)
    by_cid = {}
    for r in rows:
        by_cid.setdefault(r["cid"], []).append(r)

    f_picks = []
    for cid, rs in by_cid.items():
        simts = [r for r in rs if r["mode"] == "simt"]
        best_real = min(simts, key=lambda x: x["real_us"])
        pick_new = min(simts, key=lambda x: x["new_tot_us"])
        reg_new = (pick_new["real_us"] - best_real["real_us"]) / best_real["real_us"] * 100.0
        simts_b = [r for r in simts if r["base_us"] is not None]
        if simts_b:
            pick_b = min(simts_b, key=lambda x: x["base_us"])
            reg_b = (pick_b["real_us"] - best_real["real_us"]) / best_real["real_us"] * 100.0
            pb_f = pick_b["F"]
        else:
            pb_f, reg_b = None, None
        f_picks.append((cid, best_real["F"], best_real["real_us"], pick_new["F"], reg_new, pb_f, reg_b))

    lines = [
        "# Superblock Factor (F > 1) 多波次整核守护验证报告",
        "",
        f"> 金丝雀状态：Pre OK={h_pre.get('ok')} (`simd4KB={h_pre.get('canary_simd_4kb_ns')}ns`), "
        f"Post OK={h_post.get('ok')} (`simd4KB={h_post.get('canary_simd_4kb_ns')}ns`)",
        "",
        "## 1. 整体误差汇总",
        "",
        f"- **全部 32 条路线（SIMD + SIMT F=1/2/4）**：新模型 {_stat(rows, 'err_new_pct')} | 基线 {_stat(rows, 'err_base_pct')}",
        f"- **仅 SIMT F > 1（16 条 F=2/4 路线）**：新模型 {_stat([r for r in rows if r['mode']=='simt' and r['F']>1], 'err_new_pct')} | 基线 {_stat([r for r in rows if r['mode']=='simt' and r['F']>1], 'err_base_pct')}",
        f"- **SIMT 最优 F 选择（8 个多波次用例）**：",
        f"  - 新模型：遗憾 ≤5% 占比 **{sum(1 for x in f_picks if x[4] <= 5.0)}/{len(f_picks)}**，平均遗憾 **{statistics.mean(x[4] for x in f_picks):.2f}%**",
        f"  - 基线模型：遗憾 ≤5% 占比 **{sum(1 for x in f_picks if x[6] is not None and x[6] <= 5.0)}/{len(f_picks)}**，平均遗憾 **{statistics.mean(x[6] for x in f_picks if x[6] is not None):.2f}%**",
        "",
        "## 2. 逐用例 F=1/2/4 选因子对比",
        "",
        "| Case | 实测最优 F (耗时 us) | 新模型所选 F (遗憾%) | 基线所选 F (遗憾%) |",
        "|---|---:|---:|---:|",
    ]
    for cid, bf, bu, nf, nr, bsf, bsr in f_picks:
        bs_s = f"F={bsf} ({bsr:.1f}%)" if bsf is not None else "N/A"
        lines.append(f"| `{cid}` | **F={bf}** ({bu:.2f}) | **F={nf}** ({nr:.1f}%) | {bs_s} |")

    lines += [
        "",
        "## 3. 全量 32 条路线明细",
        "",
        "| Case | Mode | W | F | R=W×F | Real (us) | New Total (us) | New Err% | Base (us) | Base Err% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        bs = f"{r['base_us']:.2f}" if r["base_us"] is not None else "—"
        be = f"{r['err_base_pct']:+.1f}%" if r["err_base_pct"] is not None else "—"
        lines.append(
            f"| `{r['cid']}` | {r['mode']} | {r['W']} | {r['F']} | {r['R']} | "
            f"{r['real_us']:.2f} | {r['new_tot_us']:.2f} | **{r['err_new_pct']:+.1f}%** | {bs} | {be} |"
        )

    md_path = out_dir / "SB_GUARD_REPORT.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[:30]))
    print(f"\nSaved SB guard report to {md_path}")


if __name__ == "__main__":
    main()
