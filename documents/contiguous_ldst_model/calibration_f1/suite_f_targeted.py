"""Suite F: Targeted hardware calibration for the 5 remaining physical gaps + L2-Hot BW.

Measures whole-kernel Ascend Profiler Task Duration (AutoBlockify=True) on Card 1:
  G1: Partial-grid & W=8 I=16 transition (loop_copy 16KB k=16, G in {1,4,8,16,32,56}, W in {8,16} + SIMD)
  G2: bf16 & int64 vs fp32/fp16 (copy_1d 16KB G=56 + loop_copy 16KB k=16 G=56, W in {8,16,32,64} + SIMD)
  G3: SIMT 2D-c2 runtime-stride G=1 vs G=56 (copy_2d_c2 16KB, W in {8,16,32,64} + SIMD)
  G4: SIMT register-spill curve (loop_carry 32KB/64KB G=1 W in {16,32,64}; loop_multi_ld4 16KB G=56 W in {8,16,32,64})
  G5: Loop reduction+store (loop_red_store 4KB/16KB k=16 G=56, W in {8,16,32,64} + SIMD)
  G6: L2-Hot aggregate bandwidth roofline (loop_copy / loop_2l1s / loop_4l1s 4KB k=32 G=56 SIMD hot)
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
import guard_ext_p0p1 as GE  # noqa: E402


def build_cases():
    cases = []

    # G1: Partial-grid & W=8 I=16 transition (18 pts)
    for g in (1, 4, 8, 16, 32, 56):
        cases.append((
            "G1_partial",
            dict(cid=f"f_g1_lcopy_16k_g{g}", kernel="loop_copy", grid=g, bytes=16384, k=16,
                 dtype="fp32", residency="cold"),
            [("simd", 4), ("simt", 8), ("simt", 16)],
        ))

    # G2: bf16 & int64 vs fp32/fp16 (16 pts)
    for dt in ("fp32", "fp16", "bf16", "int64"):
        cases.append((
            "G2_dtype",
            dict(cid=f"f_g2_copy_{dt}_16k_g56", kernel="copy_1d", grid=56, bytes=16384,
                 dtype=dt, residency="cold"),
            [("simd", 4), ("simt", 16), ("simt", 32), ("simt", 64)],
        ))

    # G3: 2D-c2 G=1 vs G=56 (10 pts)
    for g in (1, 56):
        cases.append((
            "G3_2d",
            dict(cid=f"f_g3_2d_16k_g{g}", kernel="copy_2d_c2", grid=g, bytes=16384,
                 dtype="fp32", bm=32, bn=128, stride_m=256, residency="cold"),
            [("simd", 4), ("simt", 8), ("simt", 16), ("simt", 32), ("simt", 64)],
        ))

    # G4: Register spill curve (10 pts)
    for nb in (32768, 65536):
        cases.append((
            "G4_spill_carry",
            dict(cid=f"f_g4_lcarry_{nb//1024}k_g1", kernel="loop_carry", grid=1, bytes=nb, k=16,
                 dtype="fp32", residency="cold"),
            [("simt", 16), ("simt", 32), ("simt", 64)],
        ))
    cases.append((
        "G4_spill_ld4",
        dict(cid="f_g4_ld4_16k_g56", kernel="loop_multi_ld4", grid=56, bytes=16384, k=16,
             dtype="fp32", residency="cold"),
        [("simt", 8), ("simt", 16), ("simt", 32), ("simt", 64)],
    ))

    # G5: Loop reduction + store (9 pts)
    cases.append((
        "G5_red_store",
        dict(cid="f_g5_redst_16k_g56", kernel="loop_red_store", grid=56, bytes=16384, k=16,
             dtype="fp32", residency="cold"),
        [("simd", 4), ("simt", 8), ("simt", 16), ("simt", 32), ("simt", 64)],
    ))
    cases.append((
        "G5_red_store",
        dict(cid="f_g5_redst_4k_g56", kernel="loop_red_store", grid=56, bytes=4096, k=16,
             dtype="fp32", residency="cold"),
        [("simd", 4), ("simt", 8), ("simt", 16), ("simt", 64)],
    ))

    # G6: L2-Hot aggregate BW roofline (3 pts)
    cases.append((
        "G6_hot_bw",
        dict(cid="f_g6_hot_1l1s_4k_g56", kernel="loop_copy", grid=56, bytes=4096, k=32,
             dtype="fp32", residency="hot"),
        [("simd", 4)],
    ))
    cases.append((
        "G6_hot_bw",
        dict(cid="f_g6_hot_2l1s_4k_g56", kernel="loop_2l1s_dyn", grid=56, bytes=4096, k=32,
             dtype="fp32", residency="hot"),
        [("simd", 4)],
    ))
    cases.append((
        "G6_hot_bw",
        dict(cid="f_g6_hot_4l1s_4k_g56", kernel="loop_4l1s_dyn", grid=56, bytes=4096, k=32,
             dtype="fp32", residency="hot"),
        [("simd", 4)],
    ))
    return cases


def make_args(case, sl):
    if case["kernel"] in ("loop_red_store", "loop_2l1s_dyn", "loop_4l1s_dyn") or case["dtype"] in ("bf16", "int64"):
        return GE.make_ext_args(case, sl)
    return GF.make_call_args(case, sl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(_HERE / "runs" / "suite_f_targeted"))
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--active", type=int, default=7)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    GF._ensure_npu_imports()
    GE._define_ext_kernels()
    GF.H.setup(device=0, dry_run=False)
    h_pre, _ = GF.cal_common.canary_check(need_simt_rate=True, pass_idx=0, where="suite_f_pre")
    if not h_pre.get("ok"):
        raise RuntimeError(f"Card unhealthy before Suite F: {h_pre}")

    rows = []
    for grp, case, routes in build_cases():
        g = case["grid"]
        res = case["residency"]
        for mode, rw in routes:
            fn, _, constexpr = make_args(case, GF.H.Slicer("hot", align_bytes=4096))
            kw = dict(constexpr)
            kw.update({
                "num_warps": rw,
                "compile_on_910_95": True,
                "compile_mode": "simd" if mode == "simd" else "simt_only",
                "superblock_factor": 1,
                "auto_simt_scope_mode": "off",
            })

            def _next_args():
                _, pos_a, _ = make_args(case, GF.H.Slicer(res, align_bytes=4096))
                return pos_a

            med_us, min_us, max_us, n_s = GF.measure_kernel_profiler_us(
                fn, _next_args, g, kw, warmup=args.warmup, active=args.active
            )
            row = {
                "group": grp,
                "cid": case["cid"],
                "kernel": case["kernel"],
                "dtype": case["dtype"],
                "bytes": case["bytes"],
                "k": case.get("k", 1),
                "grid": g,
                "residency": res,
                "mode": mode,
                "W": rw,
                "real_us": round(med_us, 3),
                "min_us": round(min_us, 3),
                "max_us": round(max_us, 3),
            }
            rows.append(row)
            print(f"[SF {grp:<14s}] {case['cid']:<28s} {mode:<4s} W={rw:<2d}  "
                  f"real={med_us:6.2f}us (range={min_us:.2f}-{max_us:.2f})", flush=True)

    h_post, _ = GF.cal_common.canary_check(need_simt_rate=True, pass_idx=0, where="suite_f_post")

    csv_path = out_dir / "suite_f_targeted.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    (out_dir / "meta.json").write_text(json.dumps({"pre": h_pre, "post": h_post, "n_rows": len(rows)}, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} rows -> {csv_path}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
