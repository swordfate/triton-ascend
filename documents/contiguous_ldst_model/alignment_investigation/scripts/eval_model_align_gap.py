#!/usr/bin/env python3
"""Evaluate current pr/vector-contiguous-ldst C++ CostModel predictions on key misaligned cases."""
import json
import os
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl

# Import kernels directly from exp_align_batched
import sys
sys.path.insert(0, "/home/c00946898/cal_align_probe")
import exp_align_batched as E

OUT_DIR = Path("/home/c00946898/cal_align_probe/model_gap")
OUT_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TRITON_ASCEND_COSTMODEL_DETAILED_REPORT"] = "1"
os.environ["TRITON_CACHE_DIR"] = str(OUT_DIR / "cache")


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


def main():
    torch.npu.set_device(0)
    xi8 = torch.ones((40 * 1024 * 1024,), dtype=torch.int8, device="npu")
    yi8 = torch.zeros_like(xi8)
    xf16 = torch.ones((20 * 1024 * 1024,), dtype=torch.float16, device="npu")
    yf16 = torch.zeros_like(xf16)

    # Load measured data from exp_run2
    mdata = json.loads(Path("/home/c00946898/cal_align_probe/exp_run2/align_probe_results.json").read_text())
    mmap = {(r["cid"], r["route"]): r["avg_us"] for r in mdata if r.get("status") == "OK"}

    cases = [
        ("a1_int8_16k_copy_off0",        E.k1d_off_copy,       (xi8, yi8, 0),    {"K": 8, "BLOCK": 16384}, 224),
        ("a1_int8_16k_copy_off1",        E.k1d_off_copy,       (xi8, yi8, 1),    {"K": 8, "BLOCK": 16384}, 224),
        ("a1_int8_4k_hot_store_off0",    E.k1d_off_store,      (yi8, 0),         {"K": 16, "BLOCK": 4096}, 224),
        ("a1_int8_4k_hot_store_off1",    E.k1d_off_store,      (yi8, 1),         {"K": 16, "BLOCK": 4096}, 224),
        ("a2_int8_4k_store_stat_n4064",  E.k1d_tail_store_stat,(yi8,),           {"N": 4064, "K": 16, "BLOCK": 4096}, 224),
        ("a2_int8_4k_store_stat_n4095",  E.k1d_tail_store_stat,(yi8,),           {"N": 4095, "K": 16, "BLOCK": 4096}, 224),
        ("a2_int8_4k_copy_stat_o1_n4064",E.k1d_tail_copy_stat, (xi8, yi8),       {"N": 4064, "K": 16, "BLOCK": 4096, "USE_OTHER": True}, 224),
        ("a2_int8_4k_copy_stat_o1_n4095",E.k1d_tail_copy_stat, (xi8, yi8),       {"N": 4095, "K": 16, "BLOCK": 4096, "USE_OTHER": True}, 224),
        ("a3_i8_copy_stat1_32x128_s128", E.k2d_copy_stat,      (xi8, yi8),       {"M": 32, "N": 128, "STRIDE": 128, "K": 16, "BM": 32, "BN": 128, "USE_OTHER": True}, 224),
        ("a3_i8_copy_stat1_32x127_s127", E.k2d_copy_stat,      (xi8, yi8),       {"M": 32, "N": 127, "STRIDE": 127, "K": 16, "BM": 32, "BN": 128, "USE_OTHER": True}, 224),
        ("a3_i8_copy_stat1_31x127_s127", E.k2d_copy_stat,      (xi8, yi8),       {"M": 31, "N": 127, "STRIDE": 127, "K": 16, "BM": 32, "BN": 128, "USE_OTHER": True}, 224),
        ("a3_i8_store_stat_32x128_s128", E.k2d_store_stat,     (yi8,),           {"M": 32, "N": 128, "STRIDE": 128, "K": 16, "BM": 32, "BN": 128}, 224),
        ("a3_i8_store_stat_32x127_s127", E.k2d_store_stat,     (yi8,),           {"M": 32, "N": 127, "STRIDE": 127, "K": 16, "BM": 32, "BN": 128}, 224),
        ("a3_fp16_4k_store_32x64_s64",   E.k2d_store_stat,     (yf16,),          {"M": 32, "N": 64, "STRIDE": 64, "K": 16, "BM": 32, "BN": 64}, 224),
        ("a3_fp16_4k_store_32x63_s63",   E.k2d_store_stat,     (yf16,),          {"M": 32, "N": 63, "STRIDE": 63, "K": 16, "BM": 32, "BN": 64}, 224),
    ]

    print(f"{'Case':32s} | {'SIMD m/p (err)':>22s} | {'SIMT_F1 m/p (err)':>24s} | {'Pick':>10s} | {'TrueBest':>8s}")
    print("-" * 108)
    for cid, fn, args, kw_c, g in cases:
        df = OUT_DIR / f"{cid}.json"
        if df.exists():
            df.unlink()
        kw = dict(kw_c)
        kw.update({
            "num_warps": 16,
            "compile_mode": "simd_simt",
            "superblock_factor": 1,
            "logical_program_count_hint": g,
            "physical_vector_core_count_hint": 56,
            "auto_simt_scope_mode": "auto",
            "auto_simt_scope_dump": str(df),
        })
        fn.warmup(*args, grid=(g,), **kw)
        doc = parse_last_json(df)
        cands = doc.get("candidate_elapsed_costs", {})
        p_simd = cands.get("all_simd", 0.0) / 1000.0
        p_simt = cands.get("all_simt_only", 0.0) / 1000.0
        m_simd = mmap.get((cid, "simd"), 0.0)
        m_simt = mmap.get((cid, "simt_f1"), 0.0)
        e_simd = (p_simd - m_simd) / m_simd * 100.0 if m_simd else 0.0
        e_simt = (p_simt - m_simt) / m_simt * 100.0 if m_simt else 0.0
        pick = doc.get("selected_candidate", "?")
        best = "SIMD" if m_simd < m_simt else "SIMT"
        print(f"{cid:32s} | {m_simd:5.2f}/{p_simd:5.2f} ({e_simd:+5.1f}%) | {m_simt:6.2f}/{p_simt:5.2f} ({e_simt:+6.1f}%) | {pick:>10s} | {best:>8s}", flush=True)


if __name__ == "__main__":
    main()
