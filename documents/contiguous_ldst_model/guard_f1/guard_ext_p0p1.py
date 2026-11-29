"""P0/P1 扩展守护样例集（16 个真实算子 & 100-case 缺口全覆盖）。

覆盖上一轮公式审计定位出的全部 P0/P1 空白域（零 SYS_CNT 内联汇编，AutoBlockify=True 完整保留）：
  - P0-1 复合循环体：2L+1S+dyn_mask (muls_add)、4L+1S+dyn_mask (memory_stream)、load+red_max+store (softmax/layernorm)、1L+2S same-ptr
  - P0-2 异构尺寸同 Stage：16KB 大块 + 64B 小向量 + 4B 标量写
  - P0-3 极小块 (<1KB, SIMT I<1)：64B g=1、256B g=1、512B g=56
  - P1-5 高条数：8L+1S (Q4 中位条数)、4L+4S diff-ptr
  - P1-6 数据类型补齐：bf16 (Q4 14%)、int64 (索引张量 5%)
  - P1-7 部分核/非整波/W=1循环/F=8：g=8、g=97 (尾波)、W=1 循环、F=1/2/4/8 (G=448)

全程直接调用统一模型 v3 的异构 Op 列表接口 predict_stage_ops，并与基线 Costmodel 及 NPU 整核实测逐条对比。
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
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
import guard_sb_f as GSB  # noqa: E402

EXT_KERNELS = {}


def _define_ext_kernels():
    if EXT_KERNELS:
        return
    triton = GF.triton
    tl = GF.tl

    @triton.jit
    def k_hetero_tile_scalar(X, B_SMALL, Y, OUT_S, BLOCK: tl.constexpr, SMALL: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + offs)
        b = tl.load(B_SMALL + tl.arange(0, SMALL))
        s = tl.sum(b, axis=0)
        tl.store(Y + offs, x + s)
        # 每核独占 128B cache line，避免标量写伪共享
        tl.store(OUT_S + pid * 32, s)

    @triton.jit
    def k_add8_1d(A0, A1, A2, A3, A4, A5, A6, A7, Y, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        x = (tl.load(A0 + offs) + tl.load(A1 + offs) + tl.load(A2 + offs) + tl.load(A3 + offs) +
             tl.load(A4 + offs) + tl.load(A5 + offs) + tl.load(A6 + offs) + tl.load(A7 + offs))
        tl.store(Y + offs, x)

    @triton.jit
    def k_l4s4_diff(A0, A1, A2, A3, Y0, Y1, Y2, Y3, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        v0 = tl.load(A0 + offs)
        v1 = tl.load(A1 + offs)
        v2 = tl.load(A2 + offs)
        v3 = tl.load(A3 + offs)
        tl.store(Y0 + offs, v0 + v1)
        tl.store(Y1 + offs, v1 + v2)
        tl.store(Y2 + offs, v2 + v3)
        tl.store(Y3 + offs, v3 + v0)

    @triton.jit(do_not_specialize=["k", "n_valid"])
    def k_loop_2l1s_dyn(A, B, Y, k, n_valid, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        ar = tl.arange(0, BLOCK)
        base = pid * k * BLOCK
        for i in range(k):
            off = base + i * BLOCK + ar
            m = ar < n_valid
            x = tl.load(A + off, mask=m, other=0.0)
            y = tl.load(B + off, mask=m, other=0.0)
            tl.store(Y + off, x + y, mask=m)

    @triton.jit(do_not_specialize=["k", "n_valid"])
    def k_loop_4l1s_dyn(A0, A1, A2, A3, Y, k, n_valid, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        ar = tl.arange(0, BLOCK)
        base = pid * k * BLOCK
        for i in range(k):
            off = base + i * BLOCK + ar
            m = ar < n_valid
            v = (tl.load(A0 + off, mask=m, other=0.0) + tl.load(A1 + off, mask=m, other=0.0) +
                 tl.load(A2 + off, mask=m, other=0.0) + tl.load(A3 + off, mask=m, other=0.0))
            tl.store(Y + off, v, mask=m)

    @triton.jit(do_not_specialize=["k"])
    def k_loop_red_store(X, Y, k, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        ar = tl.arange(0, BLOCK)
        base = pid * k * BLOCK
        for i in range(k):
            off = base + i * BLOCK + ar
            x = tl.load(X + off)
            m = tl.max(x, axis=0)
            tl.store(Y + off, x - m)

    @triton.jit(do_not_specialize=["k", "stride"])
    def k_loop_l1s2_same(X, Y, k, stride, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        ar = tl.arange(0, BLOCK)
        base = pid * k * BLOCK
        for i in range(k):
            off = base + i * BLOCK + ar
            x = tl.load(X + off)
            tl.store(Y + off, x)
            tl.store(Y + stride + off, x + 1.0)

    EXT_KERNELS.update({
        "hetero_tile_scalar": k_hetero_tile_scalar,
        "add8_1d": k_add8_1d,
        "l4s4_diff": k_l4s4_diff,
        "loop_2l1s_dyn": k_loop_2l1s_dyn,
        "loop_4l1s_dyn": k_loop_4l1s_dyn,
        "loop_red_store": k_loop_red_store,
        "loop_l1s2_same": k_loop_l1s2_same,
    })


def build_ext_cases():
    return [
        # 1. 极小块 (<1KB, SIMT I<1)
        dict(cid="e01_tiny_64b_g1", cat="tiny", kernel="copy_1d", grid=1, bytes=64, dtype="fp32",
             routes=[("simd", 4, 1), ("simt", 1, 1), ("simt", 4, 1)], residency="cold",
             ops=[{"op": "load", "bytes": 64}, {"op": "store", "bytes": 64, "dep": True}]),
        dict(cid="e02_tiny_256b_g1", cat="tiny", kernel="copy_1d", grid=1, bytes=256, dtype="fp32",
             routes=[("simd", 4, 1), ("simt", 1, 1), ("simt", 4, 1)], residency="cold",
             ops=[{"op": "load", "bytes": 256}, {"op": "store", "bytes": 256, "dep": True}]),
        dict(cid="e03_tiny_512b_g56", cat="tiny", kernel="copy_1d", grid=56, bytes=512, dtype="fp32",
             routes=[("simd", 4, 1), ("simt", 1, 1), ("simt", 4, 1)], residency="cold",
             ops=[{"op": "load", "bytes": 512}, {"op": "store", "bytes": 512, "dep": True}]),

        # 2. 异构尺寸同 Stage (16KB tile + 64B bias + 4B scalar)
        dict(cid="e04_hetero_tile_scalar_16k_g56", cat="hetero", kernel="hetero_tile_scalar", grid=56,
             bytes=16384, small_bytes=64, dtype="fp32",
             routes=[("simd", 4, 1), ("simt", 16, 1), ("simt", 64, 1)], residency="cold",
             ops=[{"op": "load", "bytes": 16384}, {"op": "load", "bytes": 64},
                  {"op": "store", "bytes": 16384, "dep": True}, {"op": "store", "bytes": 4, "dep": True}]),

        # 3. 高条数 (8L+1S, 4L+4S diff)
        dict(cid="e05_high_op_l8s1_4k_g56", cat="high_op", kernel="add8_1d", grid=56, bytes=4096, dtype="fp32",
             routes=[("simd", 4, 1), ("simt", 4, 1), ("simt", 16, 1)], residency="cold",
             ops=[{"op": "load", "bytes": 4096} for _ in range(8)] + [{"op": "store", "bytes": 4096, "dep": True}]),
        dict(cid="e06_high_op_l4s4_diff_4k_g1", cat="high_op", kernel="l4s4_diff", grid=1, bytes=4096, dtype="fp32",
             routes=[("simd", 4, 1), ("simt", 4, 1), ("simt", 16, 1)], residency="cold",
             ops=[{"op": "load", "bytes": 4096} for _ in range(4)] + [{"op": "store", "bytes": 4096, "dep": True} for _ in range(4)]),

        # 4. 复合循环体 (2L+1S+dyn, 4L+1S+dyn, load+red+store, 1L+2S same_ptr)
        dict(cid="e07_loop_2l1s_dyn_4k_g56", cat="comp_loop", kernel="loop_2l1s_dyn", grid=56, bytes=4096, k=32, dtype="fp32",
             routes=[("simd", 4, 1), ("simt", 4, 1), ("simt", 16, 1)], residency="cold", is_loop=True,
             ops=[{"op": "load", "bytes": 4096, "mask": "dyn_alltrue"},
                  {"op": "load", "bytes": 4096, "mask": "dyn_alltrue"},
                  {"op": "store", "bytes": 4096, "mask": "dyn_alltrue", "dep": True}]),
        dict(cid="e08_loop_4l1s_dyn_4k_g56", cat="comp_loop", kernel="loop_4l1s_dyn", grid=56, bytes=4096, k=32, dtype="fp32",
             routes=[("simd", 4, 1), ("simt", 4, 1), ("simt", 16, 1)], residency="cold", is_loop=True,
             ops=[{"op": "load", "bytes": 4096, "mask": "dyn_alltrue"} for _ in range(4)] +
                 [{"op": "store", "bytes": 4096, "mask": "dyn_alltrue", "dep": True}]),
        dict(cid="e09_loop_red_store_16k_g56", cat="comp_loop", kernel="loop_red_store", grid=56, bytes=16384, k=16, dtype="fp32",
             routes=[("simd", 4, 1), ("simt", 16, 1), ("simt", 64, 1)], residency="cold", is_loop=True, has_reduction=True,
             ops=[{"op": "load", "bytes": 16384}, {"op": "store", "bytes": 16384, "dep": True}]),
        dict(cid="e10_loop_l1s2_same_4k_g1", cat="comp_loop", kernel="loop_l1s2_same", grid=1, bytes=4096, k=16, dtype="fp32",
             routes=[("simd", 4, 1), ("simt", 4, 1), ("simt", 16, 1)], residency="cold", is_loop=True,
             ops=[{"op": "load", "bytes": 4096},
                  {"op": "store", "bytes": 4096, "dep": True, "same_ptr_group": "Y"},
                  {"op": "store", "bytes": 4096, "dep": True, "same_ptr_group": "Y"}]),

        # 5. 数据类型补齐 (bf16, int64)
        dict(cid="e11_dtype_bf16_16k_g56", cat="dtype", kernel="copy_1d", grid=56, bytes=16384, dtype="bf16",
             routes=[("simd", 4, 1), ("simt", 16, 1), ("simt", 64, 1)], residency="cold",
             ops=[{"op": "load", "bytes": 16384, "dtype": "bf16"}, {"op": "store", "bytes": 16384, "dtype": "bf16", "dep": True}]),
        dict(cid="e12_dtype_int64_16k_g56", cat="dtype", kernel="copy_1d", grid=56, bytes=16384, dtype="int64",
             routes=[("simd", 4, 1), ("simt", 16, 1), ("simt", 64, 1)], residency="cold",
             ops=[{"op": "load", "bytes": 16384, "dtype": "int64"}, {"op": "store", "bytes": 16384, "dtype": "int64", "dep": True}]),

        # 6. 部分核 (g=8) 与非整波尾波 (g=97)
        dict(cid="e13_grid_partial_g8_16k", cat="grid_edge", kernel="loop_copy", grid=8, bytes=16384, k=16, dtype="fp32",
             routes=[("simd", 4, 1), ("simt", 8, 1), ("simt", 16, 1)], residency="cold", is_loop=True,
             ops=[{"op": "load", "bytes": 16384}, {"op": "store", "bytes": 16384, "dep": True}]),
        dict(cid="e14_grid_tail_g97_4k", cat="grid_edge", kernel="loop_copy", grid=97, bytes=4096, k=16, dtype="fp32",
             routes=[("simd", 4, 1), ("simt", 4, 1), ("simt", 16, 1)], residency="cold", is_loop=True,
             ops=[{"op": "load", "bytes": 4096}, {"op": "store", "bytes": 4096, "dep": True}]),

        # 7. W=1 循环 & F=8 高因子多波次 (G=448)
        dict(cid="e15_loop_w1_1k_g56", cat="w1_f8", kernel="loop_carry", grid=56, bytes=1024, k=32, dtype="fp32",
             routes=[("simd", 4, 1), ("simt", 1, 1)], residency="cold", is_loop=True, epilogue_store=True,
             ops=[{"op": "load", "bytes": 1024}]),
        dict(cid="e16_sb_f8_loop_1k_g448_w2", cat="w1_f8", kernel="loop_carry", grid=448, bytes=1024, k=16, dtype="fp32",
             routes=[("simd", 4, 1), ("simt", 2, 1), ("simt", 2, 2), ("simt", 2, 4), ("simt", 2, 8)],
             residency="cold", is_loop=True, epilogue_store=True,
             ops=[{"op": "load", "bytes": 1024}]),
    ]


def _torch_dtype_ext(name):
    return {
        "fp32": GF.torch.float32,
        "fp16": GF.torch.float16,
        "bf16": GF.torch.bfloat16,
        "int8": GF.torch.int8,
        "int64": GF.torch.int64,
    }[name]


def make_ext_args(case, sl):
    kname = case["kernel"]
    g = case["grid"]
    dt = _torch_dtype_ext(case["dtype"])
    es = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1, "int64": 8}[case["dtype"]]
    BLOCK = case["bytes"] // es

    if kname in GF.KERNELS:
        # 复用 guard_contig_f1 的标准 kernel，但支持 int64
        fn = GF.KERNELS[kname]
        if kname == "copy_1d":
            n = g * BLOCK
            return fn, (sl.get(n, dt), sl.get(n, dt)), {"BLOCK": BLOCK}
        if kname == "loop_copy":
            n = g * case["k"] * BLOCK
            return fn, (sl.get(n, dt), sl.get(n, dt), case["k"]), {"BLOCK": BLOCK}
        if kname == "loop_carry":
            n = g * case["k"] * BLOCK
            return fn, (sl.get(n, dt), sl.get(g * BLOCK, dt), case["k"]), {"BLOCK": BLOCK}

    fn = EXT_KERNELS[kname]
    if kname == "hetero_tile_scalar":
        n = g * BLOCK
        nsm = case["small_bytes"] // es
        return fn, (sl.get(n, dt), sl.get(nsm, dt), sl.get(n, dt), sl.get(max(g, 16) * 32, dt)), {"BLOCK": BLOCK, "SMALL": nsm}
    if kname == "add8_1d":
        n = g * BLOCK
        return fn, tuple(sl.get(n, dt) for _ in range(9)), {"BLOCK": BLOCK}
    if kname == "l4s4_diff":
        n = g * BLOCK
        return fn, tuple(sl.get(n, dt) for _ in range(8)), {"BLOCK": BLOCK}
    if kname == "loop_2l1s_dyn":
        n = g * case["k"] * BLOCK
        return fn, (sl.get(n, dt), sl.get(n, dt), sl.get(n, dt), case["k"], BLOCK), {"BLOCK": BLOCK}
    if kname == "loop_4l1s_dyn":
        n = g * case["k"] * BLOCK
        return fn, (sl.get(n, dt), sl.get(n, dt), sl.get(n, dt), sl.get(n, dt), sl.get(n, dt), case["k"], BLOCK), {"BLOCK": BLOCK}
    if kname == "loop_red_store":
        n = g * case["k"] * BLOCK
        return fn, (sl.get(n, dt), sl.get(n, dt), case["k"]), {"BLOCK": BLOCK}
    if kname == "loop_l1s2_same":
        n = g * case["k"] * BLOCK
        stride = max(n, 4096)
        return fn, (sl.get(n, dt), sl.get(stride + n, dt), case["k"], stride), {"BLOCK": BLOCK}
    raise ValueError(kname)


def launch_us_for(mode, g):
    # g=1: simd=0.93, simt=1.13; g>=56: simd=1.68, simt=1.70; 中间按 log 线性插值
    if g <= 1:
        return 0.93 if mode == "simd" else 1.13
    if g >= 56:
        return 1.68 if mode == "simd" else 1.70
    t = (g - 1.0) / 55.0
    lo = 0.93 if mode == "simd" else 1.13
    hi = 1.68 if mode == "simd" else 1.70
    return lo + (hi - lo) * (t ** 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-json", default=str(_HERE.parent / "calibration_f1" / "fitted_f1_model.json"))
    ap.add_argument("--out-dir", default=str(_HERE / "runs" / "ext_guard_1128"))
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--active", type=int, default=10)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    route_dir = out_dir / "routes"
    route_dir.mkdir(parents=True, exist_ok=True)

    model = ContigF1CostModel(json.loads(Path(args.model_json).read_text(encoding="utf-8")))
    cases = build_ext_cases()

    GF._ensure_npu_imports()
    _define_ext_kernels()

    # ---- Phase 1: Baseline costmodel compile-only dump ----
    GF.H.setup(device=0, dry_run=True)
    base_map = {}
    for case in cases:
        cid = case["cid"]
        g = case["grid"]
        ws = sorted({w for m, w, _ in case["routes"] if m == "simt"})
        fn, pos_args, constexpr = make_ext_args(case, GF.H.Slicer("hot", align_bytes=4096))
        for w in ws:
            dump_file = route_dir / f"{cid}__W{w}.route.json"
            if dump_file.exists():
                dump_file.unlink()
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
                base_map[(cid, w)] = GSB.extract_baseline_all_factors(doc)
            except Exception as e:
                base_map[(cid, w)] = {"error": GF.H.err_text(e)}
        print(f"[EXT PRED] {cid:<32s} dumped {len(ws)} W configs", flush=True)

    # ---- Phase 2: NPU whole-kernel profiler measurement ----
    GF.H.setup(device=0, dry_run=False)
    h_pre, _ = GF.cal_common.canary_check(need_simt_rate=True, pass_idx=0, where="ext_pre")
    if not h_pre.get("ok"):
        raise RuntimeError(f"Card unhealthy before ext guard: {h_pre}")

    rows = []
    for case in cases:
        cid = case["cid"]
        g = case["grid"]
        res = case["residency"]
        is_lp = bool(case.get("is_loop", False))
        k_iter = case.get("k", 1)
        has_red = bool(case.get("has_reduction", False))

        first_w = next(w for m, w, _ in case["routes"] if m == "simt")
        for mode, w, f in case["routes"]:
            fn, _, constexpr = make_ext_args(case, GF.H.Slicer("hot", align_bytes=4096))
            kw = dict(constexpr)
            kw.update({
                "num_warps": w,
                "compile_on_910_95": True,
                "compile_mode": "simd" if mode == "simd" else "simt_only",
                "superblock_factor": f,
                "auto_simt_scope_mode": "off",
            })

            def _next_args():
                _, pos_a, _ = make_ext_args(case, GF.H.Slicer(res, align_bytes=4096))
                return pos_a

            try:
                med_us, min_us, max_us, n_s = GF.measure_kernel_profiler_us(
                    fn, _next_args, g, kw, warmup=args.warmup, active=args.active
                )
            except Exception as e:
                print(f"[EXT ERR] {cid:<30s} {mode} W={w} F={f}: {GF.H.err_text(e)[:100]}", flush=True)
                continue

            _, body_ns = model.predict_stage_ops(
                mode, case["ops"], grid_logical=g, W=w, F=f, k=k_iter, is_loop=is_lp,
                residency=res, has_reduction=has_red, production_autoblockify=True,
            )
            if case.get("epilogue_store"):
                _, ep_ns = model.predict_stage_ops(
                    mode, [{"op": "store", "bytes": case["bytes"], "dtype": case["dtype"], "dep": True}],
                    grid_logical=g, W=w, F=f, k=1, is_loop=False, residency=res,
                )
                body_ns += ep_ns

            new_tot_us = launch_us_for(mode, g) + body_ns / 1000.0
            binfo = base_map.get((cid, first_w if mode == "simd" else w), {})
            base_ns = binfo.get("simd_ns") if mode == "simd" else (binfo.get("simt_by_f_ns") or {}).get(f)
            base_us = (base_ns / 1000.0) if base_ns is not None else None
            err_new = (new_tot_us - med_us) / med_us * 100.0
            err_base = ((base_us - med_us) / med_us * 100.0) if base_us is not None else None

            row = {
                "cid": cid, "cat": case["cat"], "mode": mode, "W": w, "F": f, "grid": g,
                "bytes": case["bytes"], "k": k_iter,
                "real_us": round(med_us, 2), "new_body_us": round(body_ns / 1000.0, 2),
                "new_tot_us": round(new_tot_us, 2), "err_new_pct": round(err_new, 1),
                "base_us": round(base_us, 2) if base_us is not None else None,
                "err_base_pct": round(err_base, 1) if err_base is not None else None,
            }
            rows.append(row)
            bs = f"{base_us:6.2f}us ({err_base:+5.1f}%)" if base_us is not None else "N/A"
            print(f"[EXT MEAS] {cid:<30s} {mode:<4s} W={w:<2d} F={f}  real={med_us:6.2f}us  "
                  f"new={new_tot_us:6.2f}us ({err_new:+5.1f}%)  base={bs}", flush=True)

    h_post, _ = GF.cal_common.canary_check(need_simt_rate=True, pass_idx=0, where="ext_post")

    # ---- Phase 3: Write CSV & Markdown report ----
    csv_path = out_dir / "ext_guard_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)

    def _stat(sub, fld):
        es = sorted(abs(r[fld]) for r in sub if r[fld] is not None)
        if not es:
            return "N/A"
        return (f"MAPE **{statistics.mean(es):.1f}%** / MedAPE {statistics.median(es):.1f}% / "
                f"≤15%: {sum(1 for e in es if e <= 15)/len(es)*100:.0f}% / "
                f"≤25%: {sum(1 for e in es if e <= 25)/len(es)*100:.0f}%")

    # 选路准确率 (逐 case 最优路线)
    by_cid = {}
    for r in rows:
        by_cid.setdefault(r["cid"], []).append(r)
    case_reg_new, case_reg_base = [], []
    for cid, rs in by_cid.items():
        opt = min(rs, key=lambda x: x["real_us"])
        pn = min(rs, key=lambda x: x["new_tot_us"])
        case_reg_new.append((pn["real_us"] - opt["real_us"]) / opt["real_us"] * 100.0)
        rs_b = [x for x in rs if x["base_us"] is not None]
        if rs_b:
            pb = min(rs_b, key=lambda x: x["base_us"])
            case_reg_base.append((pb["real_us"] - opt["real_us"]) / opt["real_us"] * 100.0)

    lines = [
        "# P0/P1 扩展守护样例整核验证报告（16 个新场景）",
        "",
        f"> 金丝雀状态：Pre OK={h_pre.get('ok')} (`simd4KB={h_pre.get('canary_simd_4kb_ns')}ns`), "
        f"Post OK={h_post.get('ok')} (`simd4KB={h_post.get('canary_simd_4kb_ns')}ns`)",
        "",
        "## 1. 整体精度汇总",
        "",
        f"- **全部 {len(rows)} 条扩展路线**：新模型 v3 {_stat(rows, 'err_new_pct')} | 基线 {_stat(rows, 'err_base_pct')}",
        f"- **复合循环 + 边界网格 + W1/F8（循环类）**：新模型 v3 {_stat([r for r in rows if r['k']>1], 'err_new_pct')} | 基线 {_stat([r for r in rows if r['k']>1], 'err_base_pct')}",
        f"- **极小块 + 异构 + 高条数 + bf16/int64（直线类）**：新模型 v3 {_stat([r for r in rows if r['k']==1], 'err_new_pct')} | 基线 {_stat([r for r in rows if r['k']==1], 'err_base_pct')}",
        f"- **全路线最优选择（16 个用例）**：新模型平均遗憾 **{statistics.mean(case_reg_new):.2f}%**（≤10% 占比 **{sum(1 for x in case_reg_new if x<=10)}/{len(case_reg_new)}**）"
        + (f" | 基线平均遗憾 **{statistics.mean(case_reg_base):.2f}%**（≤10% 占比 **{sum(1 for x in case_reg_base if x<=10)}/{len(case_reg_base)}**）" if case_reg_base else ""),
        "",
        "## 2. 全量明细表",
        "",
        "| Case | Cat | Mode | W | F | Grid | Real (us) | New Total (us) | New Err% | Base (us) | Base Err% |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        bs = f"{r['base_us']:.2f}" if r["base_us"] is not None else "—"
        be = f"{r['err_base_pct']:+.1f}%" if r["err_base_pct"] is not None else "—"
        lines.append(
            f"| `{r['cid']}` | {r['cat']} | {r['mode']} | {r['W']} | {r['F']} | {r['grid']} | "
            f"{r['real_us']:.2f} | {r['new_tot_us']:.2f} | **{r['err_new_pct']:+.1f}%** | {bs} | {be} |"
        )

    md_path = out_dir / "EXT_GUARD_REPORT.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[:35]))
    print(f"\nSaved extended guard report to {md_path}")


if __name__ == "__main__":
    main()
