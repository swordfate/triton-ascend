#!/usr/bin/env python3
"""Analyze align_probe_results.json across all 6 user dimensions."""
import json
from collections import defaultdict
from pathlib import Path

P = Path("/home/c00946898/cal_align_probe/exp_run2/align_probe_results.json")
rows = json.loads(P.read_text())

print(f"Loaded {len(rows)} records (OK={sum(1 for r in rows if r.get('status')=='OK')})\n")

# Index by (group, cid, route)
idx = {}
groups = defaultdict(list)
seen = set()
for r in rows:
    idx[(r["cid"], r["route"])] = r
    k = (r["group"], r["cid"])
    if k not in seen:
        seen.add(k)
        groups[r["group"]].append(r["cid"])


def fmt(cid, route, base_cid=None):
    r = idx.get((cid, route))
    if not r or r.get("status") != "OK":
        return "   -   "
    v = r["avg_us"]
    if base_cid:
        rb = idx.get((base_cid, route))
        if rb and rb.get("status") == "OK" and rb["avg_us"] > 0:
            pct = (v - rb["avg_us"]) / rb["avg_us"] * 100.0
            return f"{v:6.2f}({pct:+5.1f}%)"
    return f"{v:6.2f}us"


# 1. Group 1A/1B/1C: Base-pointer misalignment
print("=" * 105)
print("EXP-A1: GM BASE-POINTER MISALIGNMENT (NO MASK)")
print("=" * 105)
for grp in ("G1_baseoff", "G1_baseoff_sz"):
    if grp not in groups:
        continue
    print(f"\n--- {grp} ---")
    print(f"{'Case':44s} | {'simd':>15s} | {'simt_f1':>15s} | {'simt_f2':>15s} | {'simt_f4':>15s}")
    print("-" * 105)
    for cid in groups[grp]:
        # find off0 baseline
        base_cid = cid
        for suf in ("_off1_constexpr", "_off31", "_off30", "_off28", "_off16", "_off8", "_off4", "_off2", "_off1"):
            if cid.endswith(suf):
                base_cid = cid[:-len(suf)] + "_off0"
                break
        b = None if base_cid == cid else base_cid
        print(f"{cid:44s} | {fmt(cid,'simd',b):>15s} | {fmt(cid,'simt_f1',b):>15s} | {fmt(cid,'simt_f2',b):>15s} | {fmt(cid,'simt_f4',b):>15s}")

# 2. Group 2A/2B: 1D Tail Misalignment
print("\n" + "=" * 105)
print("EXP-A2: 1D TAIL LENGTH MISALIGNMENT x MASK MODE x SEVERITY x DTYPE x SIZE")
print("=" * 105)
for grp in ("G2_1dtail", "G2_1dtail_sz"):
    if grp not in groups:
        continue
    print(f"\n--- {grp} ---")
    print(f"{'Case':44s} | {'simd':>15s} | {'simt_f1':>15s} | {'simt_f2':>15s} | {'simt_f4':>15s}")
    print("-" * 105)
    for cid in groups[grp]:
        base_cid = None
        if grp == "G2_1dtail":
            for op in ("copy", "load", "store"):
                if f"_{op}_" in cid and not cid.endswith("nomask_4096"):
                    base_cid = f"a2_int8_4k_{op}_nomask_4096"
        else:
            if not cid.endswith("_nomask"):
                parts = cid.rsplit("_copy_", 1)
                if len(parts) == 2:
                    base_cid = parts[0] + "_copy_nomask"
        print(f"{cid:44s} | {fmt(cid,'simd',base_cid):>15s} | {fmt(cid,'simt_f1',base_cid):>15s} | {fmt(cid,'simt_f2',base_cid):>15s} | {fmt(cid,'simt_f4',base_cid):>15s}")

# 3. Group 3: 2D Matrix Shapes
print("\n" + "=" * 105)
print("EXP-A3: 2D MATRIX SHAPES ([32,128] vs [32,127] vs [31,127] vs [31,128] vs [32,96])")
print("=" * 105)
for grp in sorted(k for k in groups if k.startswith("G3_")):
    print(f"\n--- {grp} ---")
    print(f"{'Case':44s} | {'simd':>15s} | {'simt_f1':>15s} | {'simt_f2':>15s} | {'simt_f4':>15s}")
    print("-" * 105)
    # Find aligned baseline per (op, mask) inside group
    baselines = {}
    for cid in groups[grp]:
        if any(s in cid for s in ("32x128_s128", "32x64_s64", "32x32_s32")):
            prefix = cid.rsplit("_32x", 1)[0]
            baselines[prefix] = cid
    for cid in groups[grp]:
        base_cid = None
        for pref, bc in baselines.items():
            if cid.startswith(pref + "_") and cid != bc:
                base_cid = bc
                break
        print(f"{cid:44s} | {fmt(cid,'simd',base_cid):>15s} | {fmt(cid,'simt_f1',base_cid):>15s} | {fmt(cid,'simt_f2',base_cid):>15s} | {fmt(cid,'simt_f4',base_cid):>15s}")
