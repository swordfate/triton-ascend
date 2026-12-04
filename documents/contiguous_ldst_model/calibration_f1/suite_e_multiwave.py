"""Suite E: Dedicated multi-wave (Q = 1, 2, 4; G = 56, 112, 224) small-block calibration.

Measures whole-kernel Ascend Profiler Task Duration (L2-Cold, AutoBlockify=True)
across Q in {1, 2, 4} and B in {2KB, 4KB, 8KB} for:
  - copy_1d (straight-line load+store)
  - loop_carry (k=16, load-only + epilogue store)
  - loop_copy (k=16, load+store)
  - loop_red_max (k=16, load + tl.max)

Outputs CSV + exact Q-scaling ratio: body(Q) / (Q * body(Q=1)).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _cand in (
    _HERE,
    _HERE.parent / "guard_f1",
    _HERE.parent / "experiments" / "common",
    _HERE.parent / "common",
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import guard_contig_f1 as GF  # noqa: E402


def build_cases():
    cases = []
    grids = [56, 112, 224]
    sizes = [2048, 4096, 8192]
    for nb in sizes:
        for g in grids:
            cases.append((
                dict(cid=f"mw_copy_{nb//1024}k_g{g}", kernel="copy_1d", grid=g, bytes=nb,
                     dtype="fp32", nl=1, ns=1, dep=True, residency="cold"),
                [("simd", 4), ("simt", 4), ("simt", 16)],
            ))
            cases.append((
                dict(cid=f"mw_lcarry_{nb//1024}k_g{g}", kernel="loop_carry", grid=g, bytes=nb,
                     k=16, dtype="fp32", variant="carry", nl=1, ns=0, epilogue_store=True, residency="cold"),
                [("simd", 4), ("simt", 4), ("simt", 16)],
            ))
            cases.append((
                dict(cid=f"mw_lcopy_{nb//1024}k_g{g}", kernel="loop_copy", grid=g, bytes=nb,
                     k=16, dtype="fp32", variant="store_dep", nl=1, ns=1, epilogue_store=False, residency="cold"),
                [("simd", 4), ("simt", 4), ("simt", 16)],
            ))
            cases.append((
                dict(cid=f"mw_lred_{nb//1024}k_g{g}", kernel="loop_red_max", grid=g, bytes=nb,
                     k=16, dtype="fp32", variant="red_max", nl=1, ns=0, epilogue_store=False, residency="cold"),
                [("simd", 4), ("simt", 8)],
            ))
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(_HERE / "runs" / "suite_e_multiwave"))
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--active", type=int, default=7)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    GF._ensure_npu_imports()
    GF.H.setup(device=0, dry_run=False)
    h_pre, _ = GF.cal_common.canary_check(need_simt_rate=True, pass_idx=0, where="suite_e_pre")
    if not h_pre.get("ok"):
        raise RuntimeError(f"Card unhealthy before Suite E: {h_pre}")

    LAUNCH_US = {"simd": 1.70, "simt": 1.70}
    rows = []
    for case, routes in build_cases():
        g = case["grid"]
        q = g // 56
        nb = case["bytes"]
        for mode, rw in routes:
            fn, _, constexpr = GF.make_call_args(case, GF.H.Slicer("hot", align_bytes=4096))
            kw = dict(constexpr)
            kw.update({
                "num_warps": rw,
                "compile_on_910_95": True,
                "compile_mode": "simd" if mode == "simd" else "simt_only",
                "superblock_factor": 1,
                "auto_simt_scope_mode": "off",
            })

            def _next_args():
                _, pos_a, _ = GF.make_call_args(case, GF.H.Slicer("cold", align_bytes=4096))
                return pos_a

            med_us, min_us, max_us, n_s = GF.measure_kernel_profiler_us(
                fn, _next_args, g, kw, warmup=args.warmup, active=args.active
            )
            body_us = max(0.05, med_us - LAUNCH_US[mode])
            row = {
                "cid": case["cid"],
                "kernel": case["kernel"],
                "bytes": nb,
                "grid": g,
                "Q": q,
                "mode": mode,
                "W": rw,
                "real_us": round(med_us, 3),
                "min_us": round(min_us, 3),
                "max_us": round(max_us, 3),
                "body_us": round(body_us, 3),
            }
            rows.append(row)
            print(f"[MW] {case['kernel']:<12s} B={nb:>4d} Q={q} {mode:<4s} W={rw:<2d}  "
                  f"real={med_us:6.2f}us (body={body_us:6.2f}us, range={min_us:.2f}-{max_us:.2f})",
                  flush=True)

    h_post, _ = GF.cal_common.canary_check(need_simt_rate=True, pass_idx=0, where="suite_e_post")

    csv_path = out_dir / "suite_e_multiwave.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    meta = {"pre": h_pre, "post": h_post, "n_rows": len(rows)}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Print Q-scaling summary: body(Q) / (Q * body(Q=1))
    print("\n=== MULTI-WAVE SCALING SUMMARY: ratio = body(Q) / (Q * body(Q=1)) ===", flush=True)
    by_key = {}
    for r in rows:
        key = (r["kernel"], r["bytes"], r["mode"], r["W"])
        by_key.setdefault(key, {})[r["Q"]] = r["body_us"]
    for key in sorted(by_key):
        d = by_key[key]
        b1 = d.get(1)
        if not b1:
            continue
        r2 = (d[2] / (2.0 * b1)) if 2 in d else float("nan")
        r4 = (d[4] / (4.0 * b1)) if 4 in d else float("nan")
        kname, nb, mode, rw = key
        print(f"  {kname:<12s} B={nb:>4d} {mode:<4s} W={rw:<2d} | "
              f"body(Q=1)={b1:6.2f}  Q=2:{d.get(2,0):6.2f} ({r2:5.3f}x)  "
              f"Q=4:{d.get(4,0):6.2f} ({r4:5.3f}x)", flush=True)
    print(f"Saved -> {csv_path}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
