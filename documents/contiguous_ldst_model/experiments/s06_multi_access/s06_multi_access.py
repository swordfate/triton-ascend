"""S6 多条访问的组合规则：一个程序里多条 load / store 怎么组合——可加还是重叠。

问题：真实 kernel 的直线代码里常有 1~4 条 load、0~4 条 store（FINDINGS §1）。costmodel 不打算给
(nL, nS) 的 25 种组合逐一标定，而是用"单条代价 + 组合规则"来推（FINDINGS §2.1 的 P3、§5 第 2 条）。
这里量 T(nL, nS)：grid=1 的一个程序，窗口内按顺序做 nL 条 load（逐条累加进 s）、再做 nS 条 store，
每条访问 b 字节（fp32），然后拿单条代价去预测它：
  可加模型  nL·L + nS·S          （同方向排队、load 与 store 不重叠）
  重叠模型  max(nL·L, nS·S)      （load 与 store 互相掩藏）
其中 L = T(1,0)，S = T(0,1)。

变体之间唯一的差别：窗口里有几条 load、几条 store。
另做一个跨尺寸对照：4 条 1024B 的 load 对 1 条 4096B 的 load（总字节数相同）。
simt 行带 bishengir 报告的寄存器数与私栈大小；stack_bytes > 0（spilled，寄存器溢出到私栈）的行照常参与，只在表里标出。
结论只用最后一遍（--passes）的结果。

用法：
  python s06_multi_access.py [--mode simd simt] [--bytes 1024 4096] [--quick] [--dry-run]
"""
# 变体表（kernel = s06_multi；窗口骨架对所有变体相同，constexpr 的 NL / NS 决定窗口里留下哪几条访问）
# | 变体                    | 与对照的唯一差别                 | 说明 |
# |-------------------------|----------------------------------|------|
# | <mode>/<b>B/L<nL>S<nS>  | 窗口里 load 的条数 nL、store 的条数 nS | 其余全同：同一副骨架、每条访问 b 字节、fp32、grid=1 |
# 对照关系：每个变体对"由 L = T(1,0)、S = T(0,1) 推出来的预测"，不另设对照变体。
# 取值：mode ∈ {simd, simt}（simt 固定 num_warps=4）；b ∈ {1024, 4096}；
#       nL ∈ {0,1,2,3,4}，nS ∈ {0,1,2,3,4}，去掉 (0,0)，共 24 个组合。
# --quick：b ∈ {4096}，nL ∈ {1,2,4}，nS ∈ {0,1}，另加 (0,1)——没有它就没有 S = T(0,1)，预测算不出来。
# 窗口里的语句顺序：t0 → s = 0 → load X0..X3（按 NL 截断）→ store Y0..Y3 = s + 0.5/1.5/2.5/3.5（按 NS 截断）
#   → barrier → t1 → （NS == 0 时）sink store OUT = s → TIME 两个槽。
# 注意：store 写的是 s + 常数，窗口里每条 store 带一次加法；NL = 0 时 s 恒为 0，这次加法仍在。
# 所有带 store 的行都有同样的这一次加法，保持一致，S = T(0,1) 里也包含它。

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
import ldst_common as H  # noqa: E402
from ldst_common import clk  # noqa: E402

EXP = "s06"
SIZES = [1024, 4096]              # 每条访问的字节数（fp32）
QUICK_SIZES = [4096]
COUNTS = [0, 1, 2, 3, 4]
QUICK_NL, QUICK_NS = [1, 2, 4], [0, 1]
TH = 0.05                         # 可加模型的最大相对误差 < 5% → 不需要做 (nL, nS) 全组合
REPEAT_NOTE_TH = 0.10             # 两遍之间 ppmax 的偏离超过 10% 就提示
SIMT_WARPS = 4


@triton.jit
def s06_multi(X0, X1, X2, X3, Y0, Y1, Y2, Y3, OUT, TIME,
              NL: tl.constexpr, NS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    s = tl.zeros([BLOCK], tl.float32)
    if NL >= 1:
        s += tl.load(X0 + offs)
    if NL >= 2:
        s += tl.load(X1 + offs)
    if NL >= 3:
        s += tl.load(X2 + offs)
    if NL >= 4:
        s += tl.load(X3 + offs)
    if NS >= 1:
        tl.store(Y0 + offs, s + 0.5)
    if NS >= 2:
        tl.store(Y1 + offs, s + 1.5)
    if NS >= 3:
        tl.store(Y2 + offs, s + 2.5)
    if NS >= 4:
        tl.store(Y3 + offs, s + 3.5)
    tl.debug_barrier()
    t1 = clk()
    if NS == 0:
        tl.store(OUT + offs, s)       # sink：没有 store 的变体也要把 load 的结果用掉
    tl.store(TIME + pid * 16 + 1, t1)


def safe_div(a, b):
    return a / b if b else float("nan")


def fmt_int(v, width):
    return f"{v:>{width}d}" if v is not None else f"{'-':>{width}s}"


def spilled(r):
    return False      # 溢出但能跑的行照常参与；表里仍标出 SPILL


def norm_sizes(raw, modes, quick):
    sizes = list(dict.fromkeys(raw if raw else (QUICK_SIZES if quick else SIZES)))
    for b in sizes:
        ne = b // 4
        # tl.arange 要求 BLOCK 是 2 的幂；simt 下 num_warps=4，要求每线程元素数 ne/128 ≤ 8
        if b % 4 or ne < 128 or ne & (ne - 1) or ("simt" in modes and ne > 1024):
            raise SystemExit(f"--bytes 取值不合规：{b}（fp32 元素数必须是 ≥128 的 2 的幂；simt W=4 时不超过 4096 字节）")
    return sizes


def build_combos(quick):
    if quick:
        # 任务书给的 quick 取值（nL ∈ {1,2,4}，nS ∈ {0,1}）里没有 (0,1)，S = T(0,1) 就无从得出，
        # 任何一个预测都算不了；所以这里补上 (0,1)，每个 mode 多编译一个变体。
        return [(0, 1)] + [(nl, ns) for nl in QUICK_NL for ns in QUICK_NS]
    return [(nl, ns) for nl in COUNTS for ns in COUNTS if (nl, ns) != (0, 0)]


def calibrate(op, p, args):
    """每一遍开始时标一次频（grid=1、num_warps=4；load、store 各自标）。失败返回 None。"""
    try:
        rt = H.calibrate_rate(op, 1, num_warps=SIMT_WARPS, residency=args.residency)
    except Exception as e:
        print(f"[FAIL] rate {op} g1: {H.err_text(e)}", flush=True)
        return None
    rt["pass_idx"] = p
    if not rt.get("dry_run"):
        print(f"  [rate pass={p}] {op}: med={rt['rate_med']:.1f} min={rt['rate_min']:.1f} max={rt['rate_max']:.1f} "
              f"win/prof={rt['win_over_prof']:.3f}", flush=True)
    return rt


def make_args(ne):
    def mk(tb, sl):
        # X0..X3、Y0..Y3、OUT：依次取 9 段互不重叠的数据；没用到的参数也照样给，保证各变体的缓冲一致
        bufs = [sl.get(ne, torch.float32) for _ in range(9)]
        return tuple(bufs) + (tb,)
    return mk


def measure(mode, nbytes, nl, ns, p, args, rate):
    """一个变体的一遍测量，返回 Runner 给的结果行。"""
    ne = nbytes // 4
    run = H.Runner(mode, 1, num_warps=SIMT_WARPS, n_launch=args.n_launch, warmup=args.warmup,
                   residency=args.residency, rate=rate, exp=EXP)
    return run.run(s06_multi, make_args(ne), tag=f"{mode}/{nbytes}B/L{nl}S{ns}",
                   constexpr={"NL": nl, "NS": ns, "BLOCK": ne},
                   bytes=nbytes, elements=ne, NL=nl, NS=ns, pass_idx=p)


def analyze_group(mode, nbytes, Rm):
    """一个 (mode, b) 的组合表。Rm: {(nL, nS): 结果行}。返回 (可加模型最大相对误差, 重叠模型最大相对误差,
    参与统计的混合组合数)，算不出预测时返回 None。溢出（stack_bytes > 0）但能跑的行照常统计，只在表里标出。"""
    r10, r01 = Rm.get((1, 0)), Rm.get((0, 1))
    if r10 is None or r01 is None or spilled(r10) or spilled(r01):
        print(f"\n== {mode} 每条 {nbytes}B：缺 T(1,0) 或 T(0,1)，或者这两个基线里有溢出的行，这一组算不了预测 ==")
        return None
    L, S = r10["ppmax_ns"], r01["ppmax_ns"]
    print(f"\n== {mode} 每条 {nbytes}B：L = T(1,0) = {L:.1f} ns，S = T(0,1) = {S:.1f} ns ==")
    print(f"{'nL':>3s}{'nS':>3s}{'measured ns':>13s}{'nL*L+nS*S':>12s}{'err':>9s}{'max(nL*L,nS*S)':>16s}"
          f"{'err':>9s}  closer{'regs':>7s}{'stack':>7s}  spill")
    e_add, e_max = [], []
    for nl, ns in sorted(Rm):
        r = Rm[(nl, ns)]
        pa, pm = nl * L + ns * S, max(nl * L, ns * S)
        ea, em = safe_div(r["ppmax_ns"] - pa, pa), safe_div(r["ppmax_ns"] - pm, pm)
        closer = "add" if abs(ea) < abs(em) else ("max" if abs(em) < abs(ea) else "tie")
        stack = r.get("stack_bytes")
        # 私栈 / 寄存器数来自 bishengir 对 SIMT VF 的报告：simd 行没有；simt 行读不到才是 "?"
        spill = "" if mode == "simd" else ("?" if stack is None else ("SPILL" if stack > 0 else ""))
        print(f"{nl:>3d}{ns:>3d}{r['ppmax_ns']:>13.1f}{pa:>12.1f}{ea * 100:>8.1f}%{pm:>16.1f}{em * 100:>8.1f}%"
              f"  {closer:<6s}{fmt_int(r.get('used_regs'), 7)}{fmt_int(stack, 7)}  {spill}")
        if nl >= 1 and ns >= 1 and not spilled(r):
            e_add.append(abs(ea))
            e_max.append(abs(em))
    if not e_add:
        print("  没有混合组合（nL≥1 且 nS≥1）的数据")
        return None
    return max(e_add), max(e_max), len(e_add)


def analyze(rows, modes, sizes, combos, rates, passes):
    last = passes - 1
    okrows = [r for r in rows if r.get("status") == "ok" and r["pass_idx"] == last]
    if not okrows:
        print("\n最后一遍没有测量成功的变体（见上面的 [FAIL] 行）。", flush=True)
        return
    by = {}
    for r in okrows:
        by.setdefault((r["mode"], r["bytes"]), {})[(r["NL"], r["NS"])] = r
    first = {(r["mode"], r["bytes"], r["NL"], r["NS"]): r for r in rows
             if r.get("status") == "ok" and r["pass_idx"] == 0}

    print(f"\n== 组合规则（第 {last} 遍，grid=1，T = ppmax ns）==")
    summary, n_mixed = [], sum(1 for nl, ns in combos if nl >= 1 and ns >= 1)
    for mode in modes:
        for nbytes in sizes:
            s = analyze_group(mode, nbytes, by.get((mode, nbytes), {}))
            if s:
                summary.append((mode, nbytes, s))
        for s1 in sizes:
            for s2 in sizes:
                k = s2 // s1
                if k not in (2, 3, 4) or s2 != s1 * k:
                    continue
                a, b = by.get((mode, s1), {}).get((k, 0)), by.get((mode, s2), {}).get((1, 0))
                if a and b and not spilled(a) and not spilled(b):
                    print(f"  [{mode}] {k} 条 {s1}B load = {a['ppmax_ns']:.1f} ns  对  1 条 {s2}B load = "
                          f"{b['ppmax_ns']:.1f} ns  比值 {safe_div(a['ppmax_ns'], b['ppmax_ns']):.3f}")

    print("\n== 结论（只看混合组合 nL≥1 且 nS≥1）==")
    if not summary:
        print("没有可以判读的组。")
    for mode, nbytes, (ma, mm, n) in summary:
        where = f"{mode} 每条 {nbytes}B"
        if n < n_mixed:
            print(f"{where}：混合组合不全（{n}/{n_mixed}），只列出误差：可加 {ma * 100:.1f}%，重叠 {mm * 100:.1f}%")
            continue
        closer = "可加" if ma < mm else ("重叠" if mm < ma else "两者")
        tail = ("可加模型误差 < 5% → 不需要做 (nL, nS) 全组合" if ma < TH
                else "可加模型误差 >= 5% → 全组合不能省，或者需要更细的组合规则")
        print(f"{where}：最大相对误差 可加 {ma * 100:.1f}%，重叠 {mm * 100:.1f}% → {closer}模型更接近；{tail}")

    sp = [r["tag"] for r in okrows if (r.get("stack_bytes") or 0) > 0]
    if sp:
        print(f"\nspilled（stack_bytes > 0，寄存器溢出，测到的不是纯访存代价）：{', '.join(sp)}")

    if last > 0:
        dev = []
        for r in okrows:
            f0 = first.get((r["mode"], r["bytes"], r["NL"], r["NS"]))
            if f0:
                ratio = safe_div(r["ppmax_ns"], f0["ppmax_ns"])
                dev.append((abs(ratio - 1.0), r["tag"], ratio))
        if dev:
            d, tag, ratio = max(dev)
            print(f"\n== 重复性：最后一遍对第 0 遍（含编译的那一遍）的 ppmax ns ==")
            print(f"最大偏离 {d * 100:.1f}%（{tag}，比值 {ratio:.3f}）")
            if d > REPEAT_NOTE_TH:
                print("偏离超过 10%：编译间隔或频率漂移影响了含编译的那一遍；结论只看最后一遍。")
    rl = [x for x in rates if x.get("op") == "load"]
    if len(rl) > 1:
        drift = safe_div(rl[-1]["rate_med"], rl[0]["rate_med"]) - 1.0
        print(f"load 标频：第 {rl[0]['pass_idx']} 遍前 {rl[0]['rate_med']:.1f}，第 {rl[-1]['pass_idx']} 遍前 "
              f"{rl[-1]['rate_med']:.1f} tick/us，漂移 {drift * 100:+.1f}%")


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="S6 多条访问的组合规则"))
    ap.add_argument("--mode", nargs="+", choices=["simd", "simt"], default=["simd", "simt"])
    ap.add_argument("--bytes", type=int, nargs="+", default=None,
                    help="每条访问的字节数（fp32），默认 1024 4096（--quick 4096）")
    args = ap.parse_args()
    modes = list(dict.fromkeys(args.mode))
    sizes = norm_sizes(args.bytes, modes, args.quick)
    combos = build_combos(args.quick)
    ctx = H.begin(args, EXP)
    dry, passes = ctx["dry_run"], ctx["passes"]
    print(f"变体 {len(modes) * len(sizes) * len(combos)} 个（每个一组 constexpr，各编译一次）；测量 {passes} 遍", flush=True)

    rows, rates = [], []
    for p in range(passes):
        rate_l = rate_s = None
        if "simt" in modes:
            rate_l, rate_s = calibrate("load", p, args), calibrate("store", p, args)
            rates += [r for r in (rate_l, rate_s) if r]
        for mode in modes:
            for nbytes in sizes:
                for nl, ns in combos:
                    if mode == "simt" and rate_l is None and not dry:
                        row = dict(status="error", error="load 标频失败，simt 时间无法换算",
                                   tag=f"{mode}/{nbytes}B/L{nl}S{ns}", pass_idx=p, mode=mode, grid=1,
                                   num_warps=SIMT_WARPS, bytes=nbytes, NL=nl, NS=ns)
                    else:
                        row = measure(mode, nbytes, nl, ns, p, args, rate_l)
                    rows.append(row)

    if dry:
        n = {}
        for r in rows:
            n[r["status"]] = n.get(r["status"], 0) + 1
        print(f"\n== 只编译，没有启动：{n} ==", flush=True)
        return H.finish(ctx, rows, rates)
    analyze(H.best_rows(rows, passes), modes, sizes, combos, rates, passes)
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
