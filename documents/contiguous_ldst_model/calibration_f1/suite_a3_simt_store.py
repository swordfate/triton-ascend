"""Suite A3 (F=1): SIMT Store 双口径基准（Completion + Sustained，Cold + Hot，W ∈ {1,2,4,8,16,32,64} × I ∈ {1,2,4,8} × {none, dyn}）
+ dtype 抽检（fp16/bf16）+ 2D runtime-stride 抽检 + W=1 profiler 复核。

双口径测法：
  1. Completion 口径（stage 末尾 / barrier 前独立落盘）：
     - W >= 2：tl.store + tl.debug_barrier 窗口（issue）；
     - W == 1：因 debug_barrier 在 W=1 失效，测 readback（store 后立刻同址 load）与同址 hot load（靠 Slicer("hot") 复用，不依赖失效 barrier），
       同时给出 readback 与 drain_est = readback - ld_hot，并附 profiler 校准。
  2. Sustained 口径（背靠背连续写 / 循环内边际写）：
     - 使用运行时循环 for j in range(K): tl.store(D + j*BLOCK + offs, v)（do_not_specialize=["K"]），
       对比 K=4 与 K=16，取斜率 (T(16) - T(4)) / 12；彻底避免 static_range(32) 寄存器爆炸且完全避开 W=1 barrier 塌陷。

用法：
  python calibration_f1/suite_a3_simt_store.py [--passes 3] [--quick] [--dry-run]
"""
import argparse
import csv
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cal_common as C  # noqa: E402
from cal_common import H, clk  # noqa: E402
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

EXP = "cal_f1_a3_simt_store"
WS_FULL = [1, 2, 4, 8, 16, 32, 64]
WS_QUICK = [1, 4, 64]
IS_FULL = [1, 2, 4, 8]
IS_QUICK = [2, 8]


@triton.jit(do_not_specialize=["cut"])
def a3_st_comp(D, TIME, cut, BLOCK: tl.constexpr, MASK_KIND: tl.constexpr):
    pid = tl.program_id(0)
    offs_local = tl.arange(0, BLOCK)
    offs = pid * BLOCK + offs_local
    v = (offs + 1).to(D.dtype.element_ty)
    if MASK_KIND == "dyn":
        m = offs_local < cut
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    if MASK_KIND == "none":
        tl.store(D + offs, v)
    else:
        tl.store(D + offs, v, mask=m)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit(do_not_specialize=["cut"])
def a3_st_readback(D, OUT, TIME, cut, BLOCK: tl.constexpr, MASK_KIND: tl.constexpr):
    """W=1 completion 测法：store 后立刻同址 load，强制等写落盘可回读。"""
    pid = tl.program_id(0)
    offs_local = tl.arange(0, BLOCK)
    offs = pid * BLOCK + offs_local
    v = (offs + 1).to(tl.float32)
    if MASK_KIND == "dyn":
        m = offs_local < cut
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    if MASK_KIND == "none":
        tl.store(D + offs, v)
        x = tl.load(D + offs)
    else:
        tl.store(D + offs, v, mask=m)
        x = tl.load(D + offs, mask=m, other=0.0)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit(do_not_specialize=["cut", "K"])
def a3_st_sustained_loop(D, TIME, cut, K, BLOCK: tl.constexpr, MASK_KIND: tl.constexpr):
    """运行时循环背靠背 K 次冷/热 store，通过 K=4 vs K=16 差分得到纯边际 sustained store 代价。"""
    pid = tl.program_id(0)
    offs_local = tl.arange(0, BLOCK)
    base0 = pid * K * BLOCK
    v = (offs_local + 1).to(D.dtype.element_ty)
    if MASK_KIND == "dyn":
        m = offs_local < cut
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    for j in range(K):
        p = D + base0 + j * BLOCK + offs_local
        if MASK_KIND == "none":
            tl.store(p, v)
        else:
            tl.store(p, v, mask=m)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit(do_not_specialize=["stride_m"])
def a3_st_2d(D, TIME, stride_m, M: tl.constexpr, N: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, M)[:, None]
    rn = tl.arange(0, N)[None, :]
    offs = pid * M * stride_m + rm * stride_m + rn
    v = (rm * N + rn + 1).to(tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    tl.store(D + offs, v)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit(do_not_specialize=["rounds"])
def a3_prof_store_rounds(D, rounds, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    v = (lane + 1).to(tl.float32)
    for r in range(rounds):
        tl.store(D + (pid * rounds + r) * BLOCK + lane, v + r * 0.01)


def run_w1_prof_verify(dry_run):
    if dry_run:
        return
    import torch_npu.profiler as np_prof
    from torch_npu.profiler import ProfilerActivity
    print("\n== Suite A3 附测：Profiler 轮次差分校验 W=1/4/64 真实每轮冷 store ==")
    for w, iv in ((1, 2), (1, 8), (4, 8), (64, 4)):
        blk = 32 * w * iv
        kw = H.launch_kwargs("simt", 1, num_warps=w)
        H.set_tag(f"a3_prof_st/W{w}/I{iv}")
        sl = H.Slicer("cold")
        for _ in range(3):
            for r in (1, 32):
                a3_prof_store_rounds[(1,)](sl.get(r * blk, torch.float32), r, BLOCK=blk, **kw)
            torch.npu.synchronize()
        trace = Path(tempfile.mkdtemp(prefix="a3_prof_"))
        with np_prof.profile(activities=[ProfilerActivity.NPU],
                             on_trace_ready=np_prof.tensorboard_trace_handler(str(trace))):
            for _ in range(8):
                for r in (1, 32):
                    a3_prof_store_rounds[(1,)](sl.get(r * blk, torch.float32), r, BLOCK=blk, **kw)
                torch.npu.synchronize()
        durs = []
        for f in sorted(trace.rglob("kernel_details.csv")):
            with open(f) as fh:
                durs += [float(row["Duration(us)"]) for row in csv.DictReader(fh)
                         if (row.get("Name") or "").startswith("a3_prof_store_rounds")]
        shutil.rmtree(trace, ignore_errors=True)
        if len(durs) == 16:
            d1, d32 = statistics.median(durs[0::2]), statistics.median(durs[1::2])
            per_ns = (d32 - d1) * 1000.0 / 31.0
            print(f"  W={w:>2d} I={iv} ({blk*4:>5d}B): prof(r=1)={d1:.2f}us  prof(r=32)={d32:.2f}us  -> {per_ns:.1f} ns/store", flush=True)


def analyze(rows, last):
    ok = [r for r in rows if r.get("status") == "ok" and r.get("pass_idx") == last]
    print(f"\n== Suite A3: SIMT F=1 Store 双口径主网格（pass={last}，fp32，g=1，单位 ns）==")
    for res in ("cold", "hot"):
        for mk in ("none", "dyn"):
            comp, sus4, sus16, regs = {}, {}, {}, {}
            for r in ok:
                if r.get("group") != "main" or r["residency"] != res or r["mask"] != mk:
                    continue
                key = (r["W"], r["I"])
                if r["kind"] in ("comp", "readback"):
                    comp[key] = r["ppmax_ns"]
                    regs[key] = (r.get("used_regs"), r.get("stack_bytes"))
                elif r["kind"] == "sus" and r["K"] == 4:
                    sus4[key] = r["ppmax_ns"]
                elif r["kind"] == "sus" and r["K"] == 16:
                    sus16[key] = r["ppmax_ns"]
            ws_seen = sorted({k[0] for k in comp} | {k[0] for k in sus16})
            if not ws_seen:
                continue
            print(f"\n  [{res} | mask={mk}]  格式: comp / sus_per_op (regs/stk)  (注: W=1 comp列为readback)")
            print(f"  {'W':>3s} | " + "  ".join(f"{'I='+str(iv):>26s}" for iv in IS_FULL))
            for w in ws_seen:
                cells = []
                for iv in IS_FULL:
                    key = (w, iv)
                    cv = comp.get(key)
                    sv = (sus16[key] - sus4[key]) / 12.0 if (key in sus16 and key in sus4) else None
                    rg, st = regs.get(key, (None, None))
                    if cv is None and sv is None:
                        cells.append(f"{'-':>26s}")
                    else:
                        cs = f"{cv:.1f}" if cv is not None else "-"
                        ss = f"{sv:.1f}" if sv is not None else "-"
                        sp = f"!{st}B" if (st and st > 0) else "0B"
                        cells.append(f"{cs}/{ss} ({rg}r/{sp})".rjust(26))
                print(f"  {w:>3d} | " + "  ".join(cells))

    dt_rows = [r for r in ok if r.get("group") == "dtype"]
    if dt_rows:
        print("\n== Suite A3: SIMT Store dtype 对照（cold, unmasked, comp）==")
        ref = {(r["W"], r["bytes"]): r["ppmax_ns"] for r in ok
               if r.get("group") == "main" and r["residency"] == "cold" and r["mask"] == "none" and r["kind"] == "comp"}
        by_dt = {}
        for r in dt_rows:
            by_dt.setdefault((r["W"], r["bytes"]), {})[r["dtype"]] = (r["ppmax_ns"], r.get("used_regs"))
        for (w, nb), m in sorted(by_dt.items()):
            r32 = ref.get((w, nb))
            parts = [f"fp32={r32:.1f}" if r32 else "fp32=-"]
            for dn in ("fp16", "bf16"):
                if dn in m:
                    v, rg = m[dn]
                    parts.append(f"{dn}={v:.1f}({v/r32:.2f}x,{rg}r)" if r32 else f"{dn}={v:.1f}({rg}r)")
            print(f"  W={w:>2d} {nb:>5d}B: " + "  ".join(parts))

    r2d = [r for r in ok if r.get("group") == "stride2d"]
    if r2d:
        print("\n== Suite A3: SIMT Store 2D runtime-stride (c2) 对照 1D（cold, unmasked, comp）==")
        ref = {(r["W"], r["bytes"]): r["ppmax_ns"] for r in ok
               if r.get("group") == "main" and r["residency"] == "cold" and r["mask"] == "none" and r["kind"] == "comp"}
        for r in sorted(r2d, key=lambda x: (x["W"], x["bytes"], x["shape_2d"])):
            r1 = ref.get((r["W"], r["bytes"]))
            rat = f"{r['ppmax_ns']/r1:.2f}x" if r1 else "-"
            print(f"  W={r['W']:>2d} {r['shape_2d']:<7s} ({r['bytes']:>5d}B): 1D={r1 if r1 else 0:>7.1f}  2d_adj={r['ppmax_ns']:>7.1f} ({rat}, {r.get('used_regs')}r)")


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="Suite A3: SIMT F=1 Store 双口径基准"))
    args = ap.parse_args()
    ctx = H.begin(args, EXP)
    ws = WS_QUICK if args.quick else WS_FULL
    is_list = IS_QUICK if args.quick else IS_FULL
    ks_sus = [4] if args.dry_run else [4, 16]

    dt_specs = [(4, 4096), (64, 32768)] if args.quick else [(4, 4096), (16, 16384), (64, 32768)]
    s2d_specs = [(4, 16, 64), (64, 64, 64)] if args.quick else [
        (4, 16, 16), (4, 16, 64), (4, 64, 16), (16, 64, 64), (64, 64, 64), (64, 128, 64),
    ]

    rows, rates, health = [], [], []
    for p in range(ctx["passes"]):
        h_pre, rate = C.canary_check(need_simt_rate=True, pass_idx=p, where="pre")
        health.append(h_pre)
        if isinstance(rate, dict) and "rate_med" in rate:
            rates.append(rate)

        for res in ("cold", "hot"):
            for w in ws:
                run = H.Runner("simt", 1, num_warps=w, n_launch=args.n_launch, warmup=args.warmup,
                               residency=res, rate=rate, exp=EXP)
                for iv in is_list:
                    blk = 32 * w * iv
                    nb = blk * 4
                    for mk in ("none", "dyn"):
                        # 1. Completion metric
                        if w == 1:
                            run.run(
                                a3_st_readback,
                                lambda tb, sl, b=blk: (sl.get(b, torch.float32), sl.get(b, torch.float32), tb, b),
                                tag=f"main/{res}/W{w}/I{iv}/{mk}/readback",
                                constexpr={"BLOCK": blk, "MASK_KIND": mk},
                                pass_idx=p, group="main", op="store", kind="readback", dtype="fp32",
                                bytes=nb, elements=blk, W=w, I=iv, mask=mk,
                            )
                        else:
                            run.run(
                                a3_st_comp,
                                lambda tb, sl, b=blk: (sl.get(b, torch.float32), tb, b),
                                tag=f"main/{res}/W{w}/I{iv}/{mk}/comp",
                                constexpr={"BLOCK": blk, "MASK_KIND": mk},
                                pass_idx=p, group="main", op="store", kind="comp", dtype="fp32",
                                bytes=nb, elements=blk, W=w, I=iv, mask=mk,
                            )
                        # 2. Sustained metric (runtime loop K=4 vs K=16)
                        for kk in ks_sus:
                            run.run(
                                a3_st_sustained_loop,
                                lambda tb, sl, n=kk * blk, b=blk, k_=kk: (sl.get(n, torch.float32), tb, b, k_),
                                tag=f"main/{res}/W{w}/I{iv}/{mk}/sus",
                                constexpr={"BLOCK": blk, "MASK_KIND": mk},
                                pass_idx=p, group="main", op="store", kind="sus", dtype="fp32",
                                bytes=nb, elements=blk, W=w, I=iv, mask=mk, K=kk,
                            )
                rows += run.rows

        # dtype 抽检 (cold, unmasked, comp)
        for w, nb in dt_specs:
            run = H.Runner("simt", 1, num_warps=w, n_launch=args.n_launch, warmup=args.warmup,
                           residency="cold", rate=rate, exp=EXP)
            for dn in ("fp16", "bf16"):
                dt = H.dtype_of(dn)
                blk = nb // 2
                run.run(
                    a3_st_comp,
                    lambda tb, sl, b=blk, d_=dt: (sl.get(b, d_), tb, b),
                    tag=f"dtype/W{w}/b{nb}/{dn}",
                    constexpr={"BLOCK": blk, "MASK_KIND": "none"},
                    pass_idx=p, group="dtype", op="store", kind="comp", dtype=dn,
                    bytes=nb, elements=blk, W=w, I=blk // (32 * w), mask="none",
                )
            rows += run.rows

        # 2D runtime-stride 抽检 (cold, unmasked, comp)
        for w, md, nd in s2d_specs:
            ne = md * nd
            nb = ne * 4
            sh = f"{md}x{nd}"
            run = H.Runner("simt", 1, num_warps=w, n_launch=args.n_launch, warmup=args.warmup,
                           residency="cold", rate=rate, exp=EXP)
            run.run(
                a3_st_2d,
                lambda tb, sl, n=ne, s_=nd: (sl.get(n, torch.float32), tb, s_),
                tag=f"2d/W{w}/{sh}/row2d_adj",
                constexpr={"M": md, "N": nd},
                pass_idx=p, group="stride2d", op="store", kind="comp", dtype="fp32",
                bytes=nb, elements=ne, W=w, I=ne // (32 * w), shape_2d=sh, stride_kind="row2d_adj",
            )
            rows += run.rows

        h_post, _ = C.canary_check(need_simt_rate=False, pass_idx=p, where="post")
        health.append(h_post)

    run_w1_prof_verify(ctx["dry_run"])
    if not ctx["dry_run"]:
        C.report_repeatability(rows, ctx["passes"])
        analyze(H.best_rows(rows, ctx["passes"]), ctx["passes"] - 1)
    ctx["health"] = health
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
