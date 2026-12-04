"""Suite B (F=1): 直线阶段多条连续访存组合规则（SIMD + SIMT 含 W=64，g=1 & g=56）。

测试内容：
  1. 多 load：NL ∈ {1, 2, 3, 4}, NS=0（检验 SIMD 总字节折叠 vs SIMT 多流增长）
  2. 多 store：NL=0, NS ∈ {1, 2, 4} × {diff_ptr 异指针, same_ptr 同基址}
     （检验 SIMD 异指针并发 vs 同基址串行；同时检验 SIMT 是否存在同基址序列化）
  3. 混合读写：(NL, NS) ∈ {(1,1), (2,1), (2,2), (4,1)} × {dep 依赖, indep 独立}

用法：
  python calibration_f1/suite_b_multi_access.py [--passes 3] [--quick] [--dry-run]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cal_common as C  # noqa: E402
from cal_common import H, clk  # noqa: E402
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

EXP = "cal_f1_b_multi"


@triton.jit
def b_multi_mix(X0, X1, X2, X3, Y0, Y1, Y2, Y3, OUT, TIME,
                BLOCK: tl.constexpr, NL: tl.constexpr, NS: tl.constexpr, DEP: tl.constexpr):
    """异指针多 load / 多 store / 混合读写。DEP=1 写 s（依赖 load），DEP=0 写预计算 v0..v3（独立于 load）。"""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v0 = (offs + 1).to(tl.float32)
    v1 = v0 + 1.0
    v2 = v0 + 2.0
    v3 = v0 + 3.0
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    if NL == 0:
        if NS >= 1:
            tl.store(Y0 + offs, v0)
        if NS >= 2:
            tl.store(Y1 + offs, v1)
        if NS >= 3:
            tl.store(Y2 + offs, v2)
        if NS >= 4:
            tl.store(Y3 + offs, v3)
    else:
        s = tl.load(X0 + offs)
        if NL >= 2:
            s = s + tl.load(X1 + offs)
        if NL >= 3:
            s = s + tl.load(X2 + offs)
        if NL >= 4:
            s = s + tl.load(X3 + offs)
        if DEP:
            if NS >= 1:
                tl.store(Y0 + offs, s)
            if NS >= 2:
                tl.store(Y1 + offs, s)
            if NS >= 3:
                tl.store(Y2 + offs, s)
            if NS >= 4:
                tl.store(Y3 + offs, s)
        else:
            if NS >= 1:
                tl.store(Y0 + offs, v0)
            if NS >= 2:
                tl.store(Y1 + offs, v1)
            if NS >= 3:
                tl.store(Y2 + offs, v2)
            if NS >= 4:
                tl.store(Y3 + offs, v3)
    tl.debug_barrier()
    t1 = clk()
    if NL > 0 and (NS == 0 or DEP == 0):
        tl.store(OUT + offs, s)
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit
def b_store_same_ptr(D, TIME, BLOCK: tl.constexpr, NS: tl.constexpr):
    """同基址多 store（D + j*BLOCK），检验同指针 alias barrier。"""
    pid = tl.program_id(0)
    offs = pid * NS * BLOCK + tl.arange(0, BLOCK)
    v = (offs + 1).to(tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    for j in tl.static_range(NS):
        tl.store(D + j * BLOCK + offs, v)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


def mk_mix(ne):
    def f(tb, sl):
        return tuple(sl.get(ne, torch.float32) for _ in range(9)) + (tb,)
    return f


def mk_same(nd):
    def f(tb, sl):
        return (sl.get(nd, torch.float32), tb)
    return f


def analyze(rows, last):
    ok = [r for r in rows if r.get("status") == "ok" and r.get("pass_idx") == last]
    print(f"\n== Suite B: 直线多条组合汇总（pass={last}，cold，单位 ns）==")
    by = {}
    for r in ok:
        w = int(r["num_warps"]) if r["mode"] == "simt" else 0
        by.setdefault((r["mode"], w, r["grid"], r["bytes"]), {})[r["variant"]] = (r["ppmax_ns"], r.get("used_regs"), r.get("stack_bytes"))
    cols = ["L1S0", "L2S0", "L3S0", "L4S0", "S1_diff", "S2_diff", "S4_diff", "S2_same", "S4_same",
            "L1S1_dep", "L1S1_ind", "L2S1_dep", "L2S2_dep", "L2S2_ind", "L4S1_dep"]
    for key in sorted(by):
        mode, w, g, nb = key
        m = by[key]
        print(f"\n  [{mode} W={w} g={g} {nb}B]")
        for c in cols:
            if c in m:
                v, rg, st = m[c]
                rs = f"  ({rg}r/{st}B)" if rg is not None else ""
                print(f"    {c:<10s}: {v:>8.1f} ns{rs}")


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="Suite B: 直线多条组合"))
    args = ap.parse_args()
    ctx = H.begin(args, EXP)

    simd_sizes = [4096] if args.quick else [1024, 4096, 16384]
    simd_grids = [1] if args.quick else [1, 56]
    simt_targets = [(4, 4096), (64, 32768)] if args.quick else [(4, 4096), (16, 4096), (16, 16384), (64, 32768)]

    simd_mix = [
        ("L1S0", 1, 0, 1), ("L2S0", 2, 0, 1), ("L3S0", 3, 0, 1), ("L4S0", 4, 0, 1),
        ("S1_diff", 0, 1, 0), ("S2_diff", 0, 2, 0), ("S4_diff", 0, 4, 0),
        ("L1S1_dep", 1, 1, 1), ("L1S1_ind", 1, 1, 0),
        ("L2S1_dep", 2, 1, 1), ("L2S2_dep", 2, 2, 1), ("L2S2_ind", 2, 2, 0), ("L4S1_dep", 4, 1, 1),
    ]
    simt_mix = [
        ("L1S0", 1, 0, 1), ("L2S0", 2, 0, 1), ("L4S0", 4, 0, 1),
        ("S1_diff", 0, 1, 0), ("S2_diff", 0, 2, 0), ("S4_diff", 0, 4, 0),
        ("L1S1_dep", 1, 1, 1), ("L1S1_ind", 1, 1, 0),
        ("L2S2_dep", 2, 2, 1), ("L2S2_ind", 2, 2, 0),
    ]

    rows, rates, health = [], [], []
    for p in range(ctx["passes"]):
        h_pre, rate = C.canary_check(need_simt_rate=True, pass_idx=p, where="pre")
        health.append(h_pre)
        if isinstance(rate, dict) and "rate_med" in rate:
            rates.append(rate)

        # B1: SIMD
        for g in simd_grids:
            run = H.Runner("simd", g, n_launch=args.n_launch, warmup=args.warmup, residency="cold", exp=EXP)
            for nb in simd_sizes:
                blk = nb // 4
                for vname, nl, ns, dep in simd_mix:
                    run.run(b_multi_mix, mk_mix(g * blk), tag=f"simd/g{g}/b{nb}/{vname}",
                            constexpr={"BLOCK": blk, "NL": nl, "NS": ns, "DEP": dep},
                            pass_idx=p, bytes=nb, variant=vname, NL=nl, NS=ns, dep=dep)
                for ns in (2, 4):
                    run.run(b_store_same_ptr, mk_same(g * ns * blk), tag=f"simd/g{g}/b{nb}/S{ns}_same",
                            constexpr={"BLOCK": blk, "NS": ns},
                            pass_idx=p, bytes=nb, variant=f"S{ns}_same", NL=0, NS=ns, alias="same_ptr")
            rows += run.rows

        # B2: SIMT (含 W=64)
        for w, nb in simt_targets:
            blk = nb // 4
            run = H.Runner("simt", 1, num_warps=w, n_launch=args.n_launch, warmup=args.warmup,
                           residency="cold", rate=rate, exp=EXP)
            for vname, nl, ns, dep in simt_mix:
                run.run(b_multi_mix, mk_mix(blk), tag=f"simt/W{w}/b{nb}/{vname}",
                        constexpr={"BLOCK": blk, "NL": nl, "NS": ns, "DEP": dep},
                        pass_idx=p, bytes=nb, W=w, I=blk // (32 * w), variant=vname, NL=nl, NS=ns, dep=dep)
            for ns in (2, 4):
                run.run(b_store_same_ptr, mk_same(ns * blk), tag=f"simt/W{w}/b{nb}/S{ns}_same",
                        constexpr={"BLOCK": blk, "NS": ns},
                        pass_idx=p, bytes=nb, W=w, I=blk // (32 * w), variant=f"S{ns}_same", NL=0, NS=ns, alias="same_ptr")
            rows += run.rows

        h_post, _ = C.canary_check(need_simt_rate=False, pass_idx=p, where="post")
        health.append(h_post)

    if not ctx["dry_run"]:
        C.report_repeatability(rows, ctx["passes"])
        analyze(H.best_rows(rows, ctx["passes"]), ctx["passes"] - 1)
    ctx["health"] = health
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
