"""E3: 解开 S6 vs S9 的 SIMD 多 store 7× 矛盾 + 独立 load+store + g=56 并发叠加。

Part A（解开 7× 矛盾）：
  SIMD 下 K ∈ {1, 2, 4}（以及 same_ptr K=8），对比 4 种多 store 写法：
    1. diff_ptr_diff_val : 4 个不同指针 Y0..Y3，写 v+0.5..3.5（同 S6）
    2. diff_ptr_same_val : 4 个不同指针 Y0..Y3，全写同一个 v
    3. same_ptr_diff_val : 同基址 D + j*BLOCK，写 v+0.5..3.5
    4. same_ptr_same_val : 同基址 D + j*BLOCK，全写同一个 v（同 S9 sustained）
  加 --dump-ir 可直接对比四者的 ttadapter / npuir / bcmlir，查看是否插入了 PIPE_BARRIER(MTE3)。

Part B（独立 vs 依赖 load+store + g=56）：
  对比 L1S0, L0S1, L2S0, L4S0, L1S1_dep, L1S1_indep, L2S2_dep, L2S2_indep
  在 grid ∈ {1, 56} 下的表现（SIMD 1KB/4KB/16KB；SIMT W=4 4KB）。

用法：
  python e_audit/e03_multi_store_alias.py [--passes 3] [--dump-ir] [--quick] [--dry-run]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
import ldst_common as H  # noqa: E402
from ldst_common import clk  # noqa: E402

EXP = "e03_multi_store_alias"


@triton.jit
def e03_store_diff_ptr(Y0, Y1, Y2, Y3, TIME, BLOCK: tl.constexpr, K: tl.constexpr, DIFF_VAL: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = (offs + 1).to(tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    if K >= 1:
        tl.store(Y0 + offs, v + 0.5 if DIFF_VAL else v)
    if K >= 2:
        tl.store(Y1 + offs, v + 1.5 if DIFF_VAL else v)
    if K >= 3:
        tl.store(Y2 + offs, v + 2.5 if DIFF_VAL else v)
    if K >= 4:
        tl.store(Y3 + offs, v + 3.5 if DIFF_VAL else v)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit
def e03_store_same_ptr(D, TIME, BLOCK: tl.constexpr, K: tl.constexpr, DIFF_VAL: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * K * BLOCK + tl.arange(0, BLOCK)
    v = (offs + 1).to(tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    for j in tl.static_range(K):
        val = v + (j + 0.5) if DIFF_VAL else v
        tl.store(D + j * BLOCK + offs, val)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit
def e03_mix_kernel(X0, X1, X2, X3, Y0, Y1, OUT, TIME,
                   BLOCK: tl.constexpr, NL: tl.constexpr, NS: tl.constexpr, DEP: tl.constexpr):
    """DEP=1: store 写 s + const（依赖 load）；DEP=0: store 写窗口前算好的 v（独立于 load）。"""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = (offs + 1).to(tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    s = tl.zeros([BLOCK], dtype=tl.float32)
    if NL >= 1:
        s += tl.load(X0 + offs)
    if NL >= 2:
        s += tl.load(X1 + offs)
    if NL >= 3:
        s += tl.load(X2 + offs)
    if NL >= 4:
        s += tl.load(X3 + offs)
    if NS >= 1:
        tl.store(Y0 + offs, (s + 0.5) if DEP else (v + 0.5))
    if NS >= 2:
        tl.store(Y1 + offs, (s + 1.5) if DEP else (v + 1.5))
    tl.debug_barrier()
    t1 = clk()
    if NL > 0 and (NS == 0 or DEP == 0):
        tl.store(OUT + offs, s)
    tl.store(TIME + pid * 16 + 1, t1)


def mk_diff_ptr(ne):
    def f(tb, sl):
        return (sl.get(ne, torch.float32), sl.get(ne, torch.float32),
                sl.get(ne, torch.float32), sl.get(ne, torch.float32), tb)
    return f


def mk_same_ptr(nd):
    def f(tb, sl):
        return (sl.get(nd, torch.float32), tb)
    return f


def mk_mix(ne):
    def f(tb, sl):
        bufs = [sl.get(ne, torch.float32) for _ in range(7)]
        return tuple(bufs) + (tb,)
    return f


def analyze(rows, last):
    ok = [r for r in rows if r.get("status") == "ok" and r.get("pass_idx") == last]
    print(f"\n== E3 Part A: SIMD 多 store 指针别名与同/异值对照（pass={last}，单位 ns）==")
    pa = [r for r in ok if r.get("group") == "partA"]
    by_a = {}
    for r in pa:
        by_a.setdefault((r["grid"], r["bytes"], r["K"]), {})[r["alias"]] = r["ppmax_ns"]
    print(f"  {'g':>2s} {'bytes':>6s} {'K':>2s} | {'diffP_diffV':>12s} {'diffP_sameV':>12s} {'sameP_diffV':>12s} {'sameP_sameV':>12s} | {'same/diff':>9s}")
    for key in sorted(by_a):
        g, nb, kk = key
        m = by_a[key]
        d1, d2 = m.get("diff_ptr_diff_val"), m.get("diff_ptr_same_val")
        s1, s2 = m.get("same_ptr_diff_val"), m.get("same_ptr_same_val")
        rat = (s2 / d1) if (s2 and d1) else None
        fmt = lambda x: f"{x:>12.1f}" if x is not None else f"{'-':>12s}"
        print(f"  {g:>2d} {nb:>6d} {kk:>2d} | {fmt(d1)} {fmt(d2)} {fmt(s1)} {fmt(s2)} | {f'{rat:.2f}x' if rat else '-':>9s}")

    print(f"\n== E3 Part B: 独立 vs 依赖 Load+Store 与 g=1/56 叠加（pass={last}，单位 ns）==")
    pb = [r for r in ok if r.get("group") == "partB"]
    by_b = {}
    for r in pb:
        by_b.setdefault((r["mode"], r["grid"], r["bytes"]), {})[r["variant"]] = r["ppmax_ns"]
    cols = ["L1S0", "L0S1", "L2S0", "L4S0", "L1S1_dep", "L1S1_indep", "L2S2_dep", "L2S2_indep"]
    print(f"  {'mode':<4s} {'g':>2s} {'bytes':>6s} | " + " ".join(f"{c:>10s}" for c in cols))
    for key in sorted(by_b):
        mode, g, nb = key
        m = by_b[key]
        vals = " ".join(f"{m[c]:>10.1f}" if c in m else f"{'-':>10s}" for c in cols)
        print(f"  {mode:<4s} {g:>2d} {nb:>6d} | {vals}")


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="E3 多 store 7x 矛盾拆解与独立读写叠加"))
    ap.add_argument("--grids", type=int, nargs="+", default=[1, 56])
    args = ap.parse_args()
    ctx = H.begin(args, EXP)

    sizes_a = [1024, 4096] if args.quick else [1024, 4096, 16384]
    sizes_b_simd = [1024, 4096] if args.quick else [1024, 4096, 16384]
    mix_combos = [
        ("L1S0", 1, 0, 1), ("L0S1", 0, 1, 0), ("L2S0", 2, 0, 1), ("L4S0", 4, 0, 1),
        ("L1S1_dep", 1, 1, 1), ("L1S1_indep", 1, 1, 0),
        ("L2S2_dep", 2, 2, 1), ("L2S2_indep", 2, 2, 0),
    ]

    rows, rates = [], []
    for p in range(ctx["passes"]):
        rate = H.calibrate_rate("load", 1, num_warps=4, residency="cold")
        rate["pass_idx"] = p
        rates.append(rate)
        if not args.dry_run:
            print(f"  [rate pass={p} g=1] med={rate['rate_med']:.1f} win/prof={rate['win_over_prof']:.3f}", flush=True)

        # Part A: SIMD multi-store alias test
        for g in args.grids:
            run = H.Runner("simd", g, n_launch=args.n_launch, warmup=args.warmup,
                           residency=args.residency, exp=EXP)
            for nb in sizes_a:
                blk = nb // 4
                for kk in ([1, 4] if args.quick else [1, 2, 4]):
                    for aname, fn, diff_val, is_same in (
                        ("diff_ptr_diff_val", e03_store_diff_ptr, 1, False),
                        ("diff_ptr_same_val", e03_store_diff_ptr, 0, False),
                        ("same_ptr_diff_val", e03_store_same_ptr, 1, True),
                        ("same_ptr_same_val", e03_store_same_ptr, 0, True),
                    ):
                        mk = mk_same_ptr(g * kk * blk) if is_same else mk_diff_ptr(g * blk)
                        run.run(fn, mk, tag=f"A/simd/g{g}/b{nb}/K{kk}/{aname}",
                                constexpr={"BLOCK": blk, "K": kk, "DIFF_VAL": diff_val},
                                pass_idx=p, group="partA", bytes=nb, K=kk, alias=aname)
                # 补一个 same_ptr K=8 直接对照 S9
                if not args.quick:
                    run.run(e03_store_same_ptr, mk_same_ptr(g * 8 * blk),
                            tag=f"A/simd/g{g}/b{nb}/K8/same_ptr_same_val",
                            constexpr={"BLOCK": blk, "K": 8, "DIFF_VAL": 0},
                            pass_idx=p, group="partA", bytes=nb, K=8, alias="same_ptr_same_val")
            rows += run.rows

        # Part B: Independent vs Dependent Load+Store
        for g in args.grids:
            run_simd = H.Runner("simd", g, n_launch=args.n_launch, warmup=args.warmup,
                                residency=args.residency, exp=EXP)
            for nb in sizes_b_simd:
                blk = nb // 4
                for vname, nl, ns, dep in mix_combos:
                    run_simd.run(e03_mix_kernel, mk_mix(g * blk), tag=f"B/simd/g{g}/b{nb}/{vname}",
                                 constexpr={"BLOCK": blk, "NL": nl, "NS": ns, "DEP": dep},
                                 pass_idx=p, group="partB", bytes=nb, variant=vname, NL=nl, NS=ns, dep=dep)
            rows += run_simd.rows

            run_simt = H.Runner("simt", g, num_warps=4, n_launch=args.n_launch, warmup=args.warmup,
                                residency=args.residency, rate=rate, exp=EXP)
            for nb in [4096]:
                blk = nb // 4
                for vname, nl, ns, dep in mix_combos:
                    run_simt.run(e03_mix_kernel, mk_mix(g * blk), tag=f"B/simt/W4/g{g}/b{nb}/{vname}",
                                 constexpr={"BLOCK": blk, "NL": nl, "NS": ns, "DEP": dep},
                                 pass_idx=p, group="partB", bytes=nb, variant=vname, NL=nl, NS=ns, dep=dep,
                                 I=blk // 128)
            rows += run_simt.rows

    if not ctx["dry_run"]:
        analyze(H.best_rows(rows, ctx["passes"]), ctx["passes"] - 1)
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
