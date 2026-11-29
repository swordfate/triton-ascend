"""用新编译部署的 C++ CostModel 对全部 55 个守护样例（187 条路线）运行整核 compile-only 预测，
与已采集的干净 NPU Profiler 实测真值、旧基线 C++ CostModel 及 Python v3 离线参考逐一对比，
并输出所有误差 >10% 路线的完整 stage/诊断拆解表。

用法（在 63 机器 wj_autoscope 环境下，纯 compile-only，不跑 NPU 执行）：
  python3 eval_cpp_guards.py --out-dir /home/c00946898/cal_f1_1128/guard_f1/runs/cpp_eval_1128
"""
import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "calibration_f1"))

import guard_contig_f1 as GF  # noqa: E402
import guard_sb_f as GSB  # noqa: E402
import guard_ext_p0p1 as GEXT  # noqa: E402
from fit_f1_model import ContigF1CostModel  # noqa: E402


def extract_route_info(doc):
    """提取 route.json 中的 SIMD 整核预测、各 SIMT F 整核预测以及 contiguous_memory_v2 诊断信息。"""
    if not doc:
        return {"error": "no_doc"}
    cec = doc.get("candidate_elapsed_costs") or {}
    cc = doc.get("candidate_costs") or {}
    sm = doc.get("stage_model") or {}
    routes = sm.get("routes") or {}
    f_routes = sm.get("all_simt_factor_routes") or {}

    r_simd = routes.get("all_simd") or {}
    r_simt = routes.get("all_simt_only") or {}

    simd_ns = cec.get("all_simd")
    simd_body = cc.get("all_simd")
    simt_elapsed = cec.get("all_simt_only")
    simt_sel_body = cc.get("all_simt_only")
    simt_sel_f = r_simt.get("route_superblock_factor")

    simt_fixed = (float(simt_elapsed) - float(simt_sel_body)) if (simt_elapsed is not None and simt_sel_body is not None) else None
    simd_fixed = (float(simd_ns) - float(simd_body)) if (simd_ns is not None and simd_body is not None) else None

    bpts = [(1, 408.3), (2, 703.65), (4, 772.95), (8, 909.4), (16, 1041.4), (32, 1203.4), (56, 1704.95)]

    def _interp_b(p):
        if p <= 1:
            return 408.3
        if p >= 56:
            return 1704.95
        for idx_b in range(len(bpts) - 1):
            x0, y0 = bpts[idx_b]
            x1, y1 = bpts[idx_b + 1]
            if x0 <= p <= x1:
                return y0 + (y1 - y0) * (p - x0) / (x1 - x0)
        return 1704.95

    simt_by_f = {}
    simt_diag_by_f = {}
    for fk, fdoc in f_routes.items():
        if not isinstance(fdoc, dict) or not fdoc.get("legal", True):
            continue
        try:
            fi = int(fk)
        except Exception:
            continue
        fbody = fdoc.get("total_system_cycles")
        pp = fdoc.get("runtime_physical_program_count") or 1
        if fbody is not None:
            if fi == simt_sel_f and simt_elapsed is not None:
                ffix = simt_fixed
                simt_by_f[fi] = float(simt_elapsed)
            else:
                ffix = max(_interp_b(pp), 1130.0) if fdoc.get("contiguous_memory_v2_applied") else (_interp_b(pp) + 485.79)
                simt_by_f[fi] = float(fbody) + float(ffix)
            simt_diag_by_f[fi] = {
                "body_ns": float(fbody),
                "fixed_ns": ffix,
                "phys_progs": pp,
                "loop_iters": fdoc.get("runtime_loop_iteration_count"),
                "contig_v2": fdoc.get("contiguous_memory_v2_applied"),
                "contig_runs": fdoc.get("contiguous_memory_v2_runs"),
                "contig_ns": fdoc.get("contiguous_memory_v2_total_system_cycles"),
            }
    if simt_sel_f is not None and simt_elapsed is not None and int(simt_sel_f) not in simt_by_f:
        simt_by_f[int(simt_sel_f)] = float(simt_elapsed)

    # 收集 stage 模型与公式证据摘要
    stages_brief = []
    for st in sm.get("logical_stages") or []:
        m = st.get("model")
        if m in ("auto_blockify_dispatch", "auto_blockify_loop"):
            continue
        stages_brief.append(f"{m}(k={st.get('iteration_count')})")

    return {
        "decision": doc.get("decision_kind"),
        "simd_ns": float(simd_ns) if simd_ns is not None else None,
        "simd_body_ns": float(simd_body) if simd_body is not None else None,
        "simd_fixed_ns": simd_fixed,
        "simd_contig_v2": r_simd.get("contiguous_memory_v2_applied"),
        "simd_contig_runs": r_simd.get("contiguous_memory_v2_runs"),
        "simd_contig_ns": r_simd.get("contiguous_memory_v2_total_system_cycles"),
        "simt_by_f_ns": simt_by_f,
        "simt_diag_by_f": simt_diag_by_f,
        "simt_sel_f": simt_sel_f,
        "stages": "+".join(stages_brief),
    }


def compile_predict_one(case, fn_builder, grid, w, max_f, dump_file):
    if dump_file.exists():
        dump_file.unlink()
    fn, pos_args, constexpr = fn_builder(case, GF.H.Slicer("hot", align_bytes=4096))
    kw = dict(constexpr)
    kw.update({
        "num_warps": w,
        "compile_on_910_95": True,
        "compile_mode": "simd_simt",
        "superblock_factor": 1,
        "logical_program_count_hint": grid,
        "physical_vector_core_count_hint": 56,
        "auto_simt_scope_mode": "auto",
        "auto_simt_scope_dump": str(dump_file),
    })
    try:
        fn.warmup(*pos_args, grid=(grid,), **kw)
    except Exception as e:
        return {"error": GF.H.err_text(e)}
    doc = GF.parse_last_json_doc(dump_file) if dump_file.is_file() else None
    return extract_route_info(doc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--runs-root", default=str(_HERE / "runs"))
    ap.add_argument("--filter", default="", help="只跑 cid 包含该子串的用例（调试加速）")
    args = ap.parse_args()

    os.environ["TRITON_ASCEND_COSTMODEL_DETAILED_REPORT"] = "1"
    # 避免复用旧编译缓存，确保每次都执行新 C++ CostModel
    out_dir = Path(args.out_dir)
    routes_dir = out_dir / "routes"
    routes_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = str(out_dir / "triton_cache")

    GF._ensure_npu_imports()
    GEXT._define_ext_kernels()
    GF.H.setup(device=0, dry_run=True)

    runs_root = Path(args.runs_root)
    model_path = _HERE.parent / "calibration_f1" / "fitted_f1_model.json"
    py_model = ContigF1CostModel(json.loads(model_path.read_text(encoding="utf-8")))

    # 加载全部三套守护实测 CSV 与 case 定义
    f1_cases = {c["cid"]: c for c in GF.build_guard_cases()}
    sb_cases = {c["cid"]: c for c in GSB.build_sb_guard_cases()}
    ext_cases = {c["cid"]: c for c in GEXT.build_ext_cases()}

    suite_rows = []
    # 1) F=1 (106 routes)
    with (runs_root / "run_1128" / "guard_comparison.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            c = f1_cases[r["cid"]]
            body = GF.predict_new_f1_body_ns(py_model, c, r["mode"], int(r["W"])) / 1000.0
            suite_rows.append({
                "suite": "F1", "cid": r["cid"], "cat": r["cat"],
                "mode": r["mode"], "W": int(r["W"]), "F": 1, "grid": int(r["grid"]),
                "real_us": float(r["real_us"]),
                "base_us": float(r["base_us"]) if r["base_us"] else None,
                "py_v3_us": round(float(r["launch_us"]) + body, 2),
                "case": c, "builder": GF.make_call_args,
            })
    # 2) SB F>1 (32 routes)
    with (runs_root / "sb_guard_1128" / "sb_guard_comparison.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            c = sb_cases[r["cid"]]
            mode, w, f = r["mode"], int(r["W"]), int(r["F"])
            body = GSB.predict_new_sb_body_ns(py_model, c, mode, w, f) / 1000.0
            suite_rows.append({
                "suite": "SB", "cid": r["cid"], "cat": "sb_f",
                "mode": mode, "W": w, "F": f, "grid": int(r["grid"]),
                "real_us": float(r["real_us"]),
                "base_us": float(r["base_us"]) if r["base_us"] else None,
                "py_v3_us": round((1.68 if mode == "simd" else 1.70) + body, 2),
                "case": c, "builder": GF.make_call_args,
            })
    # 3) EXT P0/P1 (49 routes)
    with (runs_root / "ext_guard_1128" / "ext_guard_comparison.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            c = ext_cases[r["cid"]]
            mode, w, f, g = r["mode"], int(r["W"]), int(r["F"]), int(r["grid"])
            _, body_ns = py_model.predict_stage_ops(
                mode, c["ops"], grid_logical=g, W=w, F=f, k=c.get("k", 1),
                is_loop=bool(c.get("is_loop", False)), residency=c["residency"],
                has_reduction=bool(c.get("has_reduction", False)), production_autoblockify=True,
            )
            if c.get("epilogue_store"):
                _, ep_ns = py_model.predict_stage_ops(
                    mode, [{"op": "store", "bytes": c["bytes"], "dtype": c["dtype"], "dep": True}],
                    grid_logical=g, W=w, F=f, k=1, is_loop=False, residency=c["residency"],
                )
                body_ns += ep_ns
            suite_rows.append({
                "suite": "EXT", "cid": r["cid"], "cat": r["cat"],
                "mode": mode, "W": w, "F": f, "grid": g,
                "real_us": float(r["real_us"]),
                "base_us": float(r["base_us"]) if r["base_us"] else None,
                "py_v3_us": round(GEXT.launch_us_for(mode, g) + body_ns / 1000.0, 2),
                "case": c, "builder": GEXT.make_ext_args,
            })

    if args.filter:
        suite_rows = [r for r in suite_rows if args.filter in r["cid"]]

    # 按 (suite, cid, W) 去重编译（一次编译同时出 all_simd 与该 W 的所有 F 因子）
    compile_keys = {}
    for r in suite_rows:
        key = (r["suite"], r["cid"], r["W"])
        if key not in compile_keys:
            compile_keys[key] = {"case": r["case"], "builder": r["builder"], "grid": r["grid"], "max_f": r["F"]}
        else:
            compile_keys[key]["max_f"] = max(compile_keys[key]["max_f"], r["F"])

    print(f"[CPP EVAL] Total routes={len(suite_rows)}, unique (case, W) compiles={len(compile_keys)}", flush=True)
    t0 = time.time()
    pred_cache = {}
    for idx, (key, meta) in enumerate(sorted(compile_keys.items()), 1):
        suite, cid, w = key
        dump_file = routes_dir / f"{suite}_{cid}__W{w}.route.json"
        info = compile_predict_one(meta["case"], meta["builder"], meta["grid"], w, meta["max_f"], dump_file)
        pred_cache[key] = info
        if "error" in info:
            print(f"  [{idx:3d}/{len(compile_keys)}] {suite}/{cid} W={w}: ERROR {info['error']}", flush=True)
        elif idx % 15 == 0 or idx == len(compile_keys):
            print(f"  [{idx:3d}/{len(compile_keys)}] elapsed={time.time()-t0:.1f}s last={suite}/{cid} W={w} "
                  f"simd={info.get('simd_ns')} v2={info.get('simd_contig_v2')}", flush=True)

    # 合并打分
    out_rows = []
    for r in suite_rows:
        key = (r["suite"], r["cid"], r["W"])
        info = pred_cache.get(key) or {}
        if r["mode"] == "simd":
            cpp_ns = info.get("simd_ns")
            body_ns = info.get("simd_body_ns")
            fixed_ns = info.get("simd_fixed_ns")
            c_v2 = info.get("simd_contig_v2")
            c_ns = info.get("simd_contig_ns")
        else:
            cpp_ns = (info.get("simt_by_f_ns") or {}).get(r["F"])
            d_f = (info.get("simt_diag_by_f") or {}).get(r["F"]) or {}
            body_ns = d_f.get("body_ns")
            fixed_ns = d_f.get("fixed_ns")
            c_v2 = d_f.get("contig_v2")
            c_ns = d_f.get("contig_ns")

        cpp_us = (cpp_ns / 1000.0) if cpp_ns is not None else None
        real = r["real_us"]
        err_cpp = ((cpp_us - real) / real * 100.0) if cpp_us is not None else None
        err_base = ((r["base_us"] - real) / real * 100.0) if r["base_us"] is not None else None
        err_py = (r["py_v3_us"] - real) / real * 100.0

        out_rows.append({
            "suite": r["suite"], "cid": r["cid"], "cat": r["cat"],
            "mode": r["mode"], "W": r["W"], "F": r["F"], "grid": r["grid"],
            "real_us": round(real, 2),
            "cpp_us": round(cpp_us, 2) if cpp_us is not None else None,
            "err_cpp_pct": round(err_cpp, 1) if err_cpp is not None else None,
            "py_v3_us": r["py_v3_us"],
            "err_py_pct": round(err_py, 1),
            "base_us": r["base_us"],
            "err_base_pct": round(err_base, 1) if err_base is not None else None,
            "cpp_body_us": round(body_ns / 1000.0, 2) if body_ns is not None else None,
            "cpp_contig_us": round(c_ns / 1000.0, 2) if c_ns is not None else None,
            "cpp_fixed_us": round(fixed_ns / 1000.0, 2) if fixed_ns is not None else None,
            "contig_v2": c_v2,
            "stages": info.get("stages", ""),
        })

    csv_path = out_dir / "cpp_guard_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(out_rows)

    def _stats(sub, fld):
        es = sorted(abs(x[fld]) for x in sub if x[fld] is not None)
        if not es:
            return "N/A"
        return (f"N={len(es):>3d}  MAPE={statistics.mean(es):5.1f}%  MedAPE={statistics.median(es):5.1f}%  "
                f"<=10%:{sum(1 for e in es if e<=10)/len(es)*100:4.0f}%  "
                f"<=15%:{sum(1 for e in es if e<=15)/len(es)*100:4.0f}%  "
                f"<=25%:{sum(1 for e in es if e<=25)/len(es)*100:4.0f}%")

    print("\n================ NEW C++ COSTMODEL ALL-GUARD SCOREBOARD ================")
    for s in ("F1", "SB", "EXT"):
        sub = [x for x in out_rows if x["suite"] == s]
        if not sub:
            continue
        print(f"{s:<4s} NEW C++ : {_stats(sub, 'err_cpp_pct')}")
        print(f"     PY  V3  : {_stats(sub, 'err_py_pct')}")
        print(f"     OLD BASE: {_stats(sub, 'err_base_pct')}")
    print("------------------------------------------------------------------------")
    print(f"ALL  NEW C++ : {_stats(out_rows, 'err_cpp_pct')}")
    print(f"     PY  V3  : {_stats(out_rows, 'err_py_pct')}")
    print(f"     OLD BASE: {_stats(out_rows, 'err_base_pct')}")

    over10 = sorted([x for x in out_rows if x["err_cpp_pct"] is not None and abs(x["err_cpp_pct"]) > 10.0],
                    key=lambda x: abs(x["err_cpp_pct"]), reverse=True)
    print(f"\nRoutes with |err_cpp_pct| > 10%: {len(over10)} / {len(out_rows)}")
    for x in over10[:40]:
        print(f"  {x['suite']:<3s} {x['cid']:<28s} {x['mode']:<4s} W={x['W']:<2d} F={x['F']} "
              f"real={x['real_us']:6.2f}  cpp={x['cpp_us']:6.2f} ({x['err_cpp_pct']:+5.1f}%)  "
              f"py={x['py_v3_us']:6.2f} ({x['err_py_pct']:+5.1f}%)  "
              f"body={x['cpp_body_us']} contig={x['cpp_contig_us']} fix={x['cpp_fixed_us']} v2={x['contig_v2']}")
    print(f"\nSaved CSV -> {csv_path}")


if __name__ == "__main__":
    main()
