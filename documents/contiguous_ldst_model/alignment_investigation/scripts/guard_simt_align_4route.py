#!/usr/bin/env python3
"""
SIMT Alignment / Vectorization-Width Degradation 4-Route Natural Guard Suite (Ascend 950PR).

Tests ALL 4 routes (simd, simt_f1, simt_f2, simt_f4) with ZERO env overrides:
  - 100% of cases enter ContiguousMemoryCostModel (v2=1/1).
  - Working sets cleanly <= 56 MiB (L2-hot) or >= 224 MiB (cold HBM).
  - Per-route 15-iter warm burn-in prevents post-parse DVFS idle-clock droop.
  - Covers Mode 1 (1B/2B/4B static/dynamic, 1D global tail, 50% partial, hot/cold HBM),
    Mode 2 (1B/2B unaligned GM pointer slices + R<16 warp-hiding), and aligned 16B control.
"""
import argparse
import csv
import json
import os
import shutil
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------

@triton.jit
def k_burnin(X, Y, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    base = pid * K * BLOCK
    for i in range(0, K):
        off = base + i * BLOCK + lane
        tl.store(Y + off, tl.load(X + off) + 1.0)


@triton.jit
def k_g1d_store_tail(Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    v = tl.full((BLOCK,), 1, dtype=Y.dtype.element_ty)
    tl.store(Y + offs, v, mask=m)


@triton.jit
def k_g1d_copy_tail(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(X + offs, mask=m, other=0)
    tl.store(Y + offs, x, mask=m)


@triton.jit
def k_loop_copy_stat(X, Y, K: tl.constexpr, BLOCK: tl.constexpr, N_VALID: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    m = lane < N_VALID
    base = pid * K * BLOCK
    for i in range(0, K):
        off = base + i * BLOCK + lane
        x = tl.load(X + off, mask=m, other=0)
        tl.store(Y + off, x, mask=m)


@triton.jit
def k_loop_store_dyn(Y, n_valid, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    m = lane < n_valid
    base = pid * K * BLOCK
    v = tl.full((BLOCK,), 1, dtype=Y.dtype.element_ty)
    for i in range(0, K):
        tl.store(Y + base + i * BLOCK + lane, v, mask=m)


@triton.jit
def k_loop_copy_dyn(X, Y, n_valid, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    m = lane < n_valid
    base = pid * K * BLOCK
    for i in range(0, K):
        off = base + i * BLOCK + lane
        x = tl.load(X + off, mask=m, other=0)
        tl.store(Y + off, x, mask=m)


@triton.jit
def k_loop_store_slice(Y, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    base = pid * K * BLOCK
    v = tl.full((BLOCK,), 1, dtype=Y.dtype.element_ty)
    for i in range(0, K):
        tl.store(Y + base + i * BLOCK + lane, v)


@triton.jit
def k_loop_copy_slice(X, Y, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    base = pid * K * BLOCK
    for i in range(0, K):
        off = base + i * BLOCK + lane
        x = tl.load(X + off)
        tl.store(Y + off, x + x)


# ---------------------------------------------------------------------------
# Case Builder (10 diverse cases, all v2=1/1)
# ---------------------------------------------------------------------------

def build_cases():
    cases = []

    def add(cid, kind, dtype, mode_tag, g, w_base, fn, args_fn, constexpr):
        cases.append({
            "cid": cid, "kind": kind, "dtype": dtype, "mode_tag": mode_tag,
            "grid": g, "W": w_base, "fn": fn, "args_fn": args_fn, "constexpr": constexpr,
        })

    # 1: 1D global dynamic tail int8 store (Mode 1 1B dyn store, flips SIMT -> SIMD)
    add("a01_g1d_i8_store_tail_m1e", "g1d_store", "int8", "M1_1B", 1792, 16,
        k_g1d_store_tail,
        lambda: (torch.empty(1792 * 4096, dtype=torch.int8, device="npu"), 1792 * 4096 - 1),
        {"BLOCK": 4096})

    # 2: Aligned 16B control (1D global fp32 copy N-32, exact aligned twin of a04)
    add("a02_g1d_fp32_copy_tail_m32e", "g1d_copy", "fp32", "ALIGN_16B", 896, 8,
        k_g1d_copy_tail,
        lambda: (torch.ones(896 * 4096, dtype=torch.float32, device="npu"),
                 torch.empty(896 * 4096, dtype=torch.float32, device="npu"),
                 896 * 4096 - 32),
        {"BLOCK": 4096})

    # 3-4: 1D global dynamic tail fp16 / fp32 copy (Mode 1 2B / 4B)
    add("a03_g1d_fp16_copy_tail_m1e", "g1d_copy", "fp16", "M1_2B", 896, 8,
        k_g1d_copy_tail,
        lambda: (torch.ones(896 * 8192, dtype=torch.float16, device="npu"),
                 torch.empty(896 * 8192, dtype=torch.float16, device="npu"),
                 896 * 8192 - 1),
        {"BLOCK": 8192})

    add("a04_g1d_fp32_copy_tail_m1e", "g1d_copy", "fp32", "M1_4B", 896, 8,
        k_g1d_copy_tail,
        lambda: (torch.ones(896 * 4096, dtype=torch.float32, device="npu"),
                 torch.empty(896 * 4096, dtype=torch.float32, device="npu"),
                 896 * 4096 - 1),
        {"BLOCK": 4096})

    # 5-6: 1D local static mask (4095/4096 + 50% partial 2047/4096)
    add("a05_loc_i8_4k_copy_stat_4095", "loc_copy_stat", "int8", "M1_1B", 224, 16,
        k_loop_copy_stat,
        lambda: (torch.ones(224 * 16 * 4096, dtype=torch.int8, device="npu"),
                 torch.empty(224 * 16 * 4096, dtype=torch.int8, device="npu")),
        {"K": 16, "BLOCK": 4096, "N_VALID": 4095})

    add("a06_loc_i8_4k_copy_stat_3071", "loc_copy_stat", "int8", "M1_1B_75p", 224, 8,
        k_loop_copy_stat,
        lambda: (torch.ones(224 * 16 * 4096, dtype=torch.int8, device="npu"),
                 torch.empty(224 * 16 * 4096, dtype=torch.int8, device="npu")),
        {"K": 16, "BLOCK": 4096, "N_VALID": 3071})

    # 7-8: 1D local masks (fp16 8KB hot dyn store + fp16 32KB cold HBM 448 MiB static copy)
    add("a07_loc_fp16_8k_store_dyn_m1e", "loc_store_dyn", "fp16", "M1_2B", 224, 16,
        k_loop_store_dyn,
        lambda: (torch.empty(224 * 16 * 4096, dtype=torch.float16, device="npu"), 4095),
        {"K": 16, "BLOCK": 4096})

    # Natural cold HBM: 224 * 32 * 16384 * 2B * 2 tensors = 448 MiB > 64 MiB L2
    add("a08_loc_fp16_32k_cold_copy_m1e", "loc_copy_cold", "fp16", "M1_2B_COLD", 224, 16,
        k_loop_copy_stat,
        lambda: (torch.ones(224 * 32 * 16384, dtype=torch.float16, device="npu"),
                 torch.empty(224 * 32 * 16384, dtype=torch.float16, device="npu")),
        {"K": 32, "BLOCK": 16384, "N_VALID": 16383})

    # 9-10: Mode 2 pointer-restricted (unaligned GM tensor slices)
    add("a09_ptr_i8_4k_store_slice1", "ptr_store", "int8", "M2_1B", 224, 16,
        k_loop_store_slice,
        lambda: (torch.empty(224 * 16 * 4096 + 64, dtype=torch.int8, device="npu")[1:],),
        {"K": 16, "BLOCK": 4096})

    add("a10_ptr_fp16_4k_store_slice1", "ptr_store", "fp16", "M2_2B", 224, 16,
        k_loop_store_slice,
        lambda: (torch.empty(224 * 16 * 2048 + 64, dtype=torch.float16, device="npu")[1:],),
        {"K": 16, "BLOCK": 2048})

    return cases


# ---------------------------------------------------------------------------
# Profiler & C++ CostModel Helpers
# ---------------------------------------------------------------------------

def parse_op_statistic_csv(prof_dir: Path):
    csvs = list(prof_dir.rglob("op_statistic.csv"))
    if not csvs:
        return {}
    out = {}
    with csvs[0].open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            name = row.get("OP Type", "")
            avg = row.get("Avg Time(us)", "")
            cnt = row.get("Count", "")
            if name and avg:
                try:
                    out[name] = (float(avg), int(float(cnt)))
                except ValueError:
                    pass
    return out


_BURN_TENSORS = None


def run_burnin(iters: int = 80):
    global _BURN_TENSORS
    # Tiny 7 MiB working set keeps NPU at 1650 MHz without evicting the 128 MiB L2
    if _BURN_TENSORS is None:
        bx = torch.ones(56 * 4 * 4096, dtype=torch.float32, device="npu")
        by = torch.empty_like(bx)
        _BURN_TENSORS = (bx, by)
    bx, by = _BURN_TENSORS
    for _ in range(iters):
        k_burnin[(56,)](bx, by, K=4, BLOCK=4096, compile_mode="simd", num_warps=4)
    torch.npu.synchronize()


def measure_all(cases, out_dir: Path, active_iters: int = 10):
    prof_root = out_dir / "prof_tmp"
    if prof_root.exists():
        shutil.rmtree(prof_root)
    prof_root.mkdir(parents=True, exist_ok=True)

    routes = [
        ("simd",    "simd",      1),
        ("simt_f1", "simt_only", 1),
        ("simt_f2", "simt_only", 2),
        ("simt_f4", "simt_only", 4),
    ]
    meas_p = out_dir / "simt_align_4route_measured.json"
    existing = {}
    if meas_p.exists():
        for r in json.loads(meas_p.read_text(encoding="utf-8")):
            existing[(r["cid"], r["route"])] = r
    results = []

    for c in cases:
        cid = c["cid"]
        g = c["grid"]
        w_base = c["W"]
        fn = c["fn"]
        constexpr = c["constexpr"]
        pos_args = c["args_fn"]()

        compiled_routes = []
        for rname, cmode, sf in routes:
            kw = dict(constexpr)
            kw.update({
                "compile_mode": cmode,
                "num_warps": 4 if cmode == "simd" else w_base,
                "superblock_factor": sf,
                "logical_program_count_hint": g,
                "physical_vector_core_count_hint": 56,
                "auto_simt_scope_mode": "off",
            })
            for _ in range(3):
                fn[(g,)](*pos_args, **kw)
            torch.npu.synchronize()
            compiled_routes.append((rname, kw))

        for rname, kw in compiled_routes:
            # Per-route 7 MiB L2-safe burn-in + 4 warmup calls keep 1650 MHz & L2 residency
            run_burnin(80)
            for _ in range(4):
                fn[(g,)](*pos_args, **kw)
            torch.npu.synchronize()
            pdir = prof_root / f"{cid}__{rname}"
            if pdir.exists():
                shutil.rmtree(pdir)
            exp_cfg = torch_npu.profiler._ExperimentalConfig(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                export_type=[torch_npu.profiler.ExportType.Text],
            )
            with torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.NPU],
                schedule=torch_npu.profiler.schedule(wait=1, warmup=2, active=active_iters, repeat=1),
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(pdir)),
                experimental_config=exp_cfg,
            ) as prof:
                for _ in range(1 + 2 + active_iters):
                    fn[(g,)](*pos_args, **kw)
                    torch.npu.synchronize()
                    prof.step()

            stats = parse_op_statistic_csv(pdir)
            kname = fn.__name__
            best = None
            for k, v in stats.items():
                if kname in k:
                    best = (k, v[0], v[1])
                    break
            if best is None and stats:
                k = max(stats.keys(), key=lambda x: stats[x][0])
                best = (k, stats[k][0], stats[k][1])
            avg_us = best[1] if best else None
            cnt = best[2] if best else 0
            print(f"[MEAS] {cid:30s} | {rname:7s} | avg_us={avg_us if avg_us is not None else -1:9.3f} (cnt={cnt})", flush=True)
            row = {"cid": cid, "route": rname, "avg_us": avg_us, "count": cnt}
            existing[(cid, rname)] = row
            results.append(row)
            shutil.rmtree(pdir, ignore_errors=True)

        meas_p.write_text(json.dumps(list(existing.values()), indent=2), encoding="utf-8")
        del pos_args
        torch.npu.empty_cache()

    print(f"Saved measurements -> {meas_p}", flush=True)
    return results


def parse_last_json(path: Path):
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    dec = json.JSONDecoder()
    idx, last = 0, None
    while idx < len(text):
        while idx < len(text) and text[idx] in " \r\n\t":
            idx += 1
        if idx >= len(text):
            break
        obj, idx = dec.raw_decode(text, idx)
        last = obj
    return last


def extract_4route_preds(doc):
    if not doc:
        return {}, False, False
    sm = doc.get("stage_model", {})
    routes = sm.get("routes", {})
    cands = doc.get("candidate_elapsed_costs", {})
    body = doc.get("candidate_costs", {})
    simd_us = cands.get("all_simd", 0.0) / 1000.0
    rs = routes.get("all_simd", {})
    rt = routes.get("all_simt_only", {})
    is_cold = bool(rs.get("contiguous_memory_v2_is_cold") or rt.get("contiguous_memory_v2_is_cold"))
    v2 = bool(rs.get("contiguous_memory_v2_applied") and rt.get("contiguous_memory_v2_applied"))

    simt_tot = cands.get("all_simt_only", 0.0)
    simt_body = body.get("all_simt_only", 0.0)
    simt_fix_us = (simt_tot - simt_body) / 1000.0

    fr = sm.get("all_simt_factor_routes", {})
    preds = {"simd": simd_us}
    for f in (1, 2, 4):
        ent = fr.get(str(f), {})
        if ent.get("legal", False):
            preds[f"simt_f{f}"] = ent.get("total_system_cycles", 0.0) / 1000.0 + simt_fix_us
        else:
            preds[f"simt_f{f}"] = None
    return preds, is_cold, v2


def eval_cpp(cases, out_dir: Path):
    os.environ["TRITON_ASCEND_COSTMODEL_DETAILED_REPORT"] = "1"
    os.environ["TRITON_ALWAYS_COMPILE"] = "1"
    meas_p = out_dir / "simt_align_4route_measured.json"
    meas_map = {}
    if meas_p.exists():
        for r in json.loads(meas_p.read_text(encoding="utf-8")):
            if r.get("avg_us") is not None:
                meas_map[(r["cid"], r["route"])] = float(r["avg_us"])

    dump_dir = out_dir / "cpp_dumps"
    dump_dir.mkdir(parents=True, exist_ok=True)

    all_errs = []
    pass10 = 0
    pass15 = 0
    case_all4_pass = 0
    case_regrets = []
    case_exact = 0
    csv_rows = []

    print(f"{'CASE':30s} | {'MODE':10s} | {'V2':2s} | {'ROUTE':7s} | {'MEAS_US':>9s} | {'PRED_US':>9s} | {'ERR%':>7s} | STATUS", flush=True)
    print("-" * 104, flush=True)

    for c in cases:
        cid = c["cid"]
        g = c["grid"]
        w_base = c["W"]
        fn = c["fn"]
        constexpr = c["constexpr"]
        pos_args = c["args_fn"]()

        dump_f = dump_dir / f"{cid}.json"
        if dump_f.exists():
            dump_f.unlink()
        kw = dict(constexpr)
        kw.update({
            "num_warps": w_base,
            "compile_mode": "simd_simt",
            "superblock_factor": 1,
            "logical_program_count_hint": g,
            "physical_vector_core_count_hint": 56,
            "auto_simt_scope_mode": "auto",
            "auto_simt_scope_dump": str(dump_f),
        })
        fn.warmup(*pos_args, grid=(g,), **kw)
        doc = parse_last_json(dump_f)
        preds, is_cold, v2 = extract_4route_preds(doc)

        c_ok_all = True
        c_pairs = []
        for rname in ("simd", "simt_f1", "simt_f2", "simt_f4"):
            m_us = meas_map.get((cid, rname))
            p_us = preds.get(rname)
            if p_us is None or m_us is None:
                print(f"{cid:30s} | {c['mode_tag']:10s} | {int(v2):2d} | {rname:7s} | {str(m_us):>9s} | {str(p_us):>9s} | {'N/A':>7s} | SKIP", flush=True)
                c_ok_all = False
                continue
            err = (p_us - m_us) / m_us * 100.0
            ae = abs(err)
            all_errs.append(ae)
            if ae <= 10.0:
                pass10 += 1
            else:
                c_ok_all = False
            if ae <= 15.0:
                pass15 += 1
            c_pairs.append((rname, m_us, p_us))
            tag = "PASS" if ae <= 10.0 else "FAIL"
            print(f"{cid:30s} | {c['mode_tag']:10s} | {int(v2):2d} | {rname:7s} | {m_us:9.2f} | {p_us:9.2f} | {err:+6.1f}% | {tag}", flush=True)
            csv_rows.append({
                "cid": cid, "kind": c["kind"], "dtype": c["dtype"], "mode_tag": c["mode_tag"],
                "grid": g, "W": w_base, "v2": int(v2), "is_cold": int(is_cold), "route": rname,
                "meas_us": round(m_us, 3), "pred_us": round(p_us, 3), "err_pct": round(err, 2),
            })
        if c_ok_all and c_pairs:
            case_all4_pass += 1
        if c_pairs:
            best_m = min(x[1] for x in c_pairs)
            pick = min(c_pairs, key=lambda x: x[2])
            reg = (pick[1] - best_m) / best_m * 100.0
            case_regrets.append(reg)
            if reg < 1e-6:
                case_exact += 1

        del pos_args
        torch.npu.empty_cache()

    all_errs.sort()
    n = len(all_errs)
    print("-" * 104, flush=True)
    print(f"ROUTES (N={n}): PASS(<10%)={pass10}/{n} ({100*pass10/max(1,n):.1f}%) | <=15%={pass15}/{n} ({100*pass15/max(1,n):.1f}%) | MAPE={sum(all_errs)/max(1,n):.2f}% | MedAPE={all_errs[n//2] if n else 0:.2f}%", flush=True)
    print(f"CASES  (N={len(cases)}): ALL-4-ROUTES <10% = {case_all4_pass}/{len(cases)} | REGRET mean={sum(case_regrets)/max(1,len(case_regrets)):.2f}% exact={case_exact}/{len(case_regrets)}", flush=True)

    csv_p = out_dir / "simt_align_4route_eval.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["cid", "kind", "dtype", "mode_tag", "grid", "W", "v2", "is_cold", "route", "meas_us", "pred_us", "err_pct"])
        w.writeheader()
        w.writerows(csv_rows)
    print(f"Saved eval CSV -> {csv_p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["measure", "eval_cpp", "both"], default="both")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--active-iters", type=int, default=10)
    ap.add_argument("--filter", default="")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_cases = build_cases()
    sel_cases = [c for c in all_cases if (not args.filter or any(tok in c["cid"] for tok in args.filter.split(",")))]
    if args.mode in ("measure", "both"):
        measure_all(sel_cases, args.out_dir, active_iters=args.active_iters)
    if args.mode in ("eval_cpp", "both"):
        eval_cpp(all_cases, args.out_dir)


if __name__ == "__main__":
    main()
