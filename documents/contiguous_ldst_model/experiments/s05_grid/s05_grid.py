"""S5 grid 并发：grid=56 相对 grid=1，每个程序的 load / store 窗口怎么变。

问题：56 个物理程序同时搬运时会争抢 L2 / HBM 带宽（FINDINGS §2.3 的 P8）。costmodel 现在只标
grid=1 与 grid=56 两档，更大的 grid 按波数乘上去。这里量出"同一个程序在 56 并发时比独占时慢多少"，
并用 --grids 给出 1→56 之间的过渡形状。
先验：simd 大 tile 在 56 并发时每程序明显变慢；simt（4 warp）几乎不变。

每条曲线 = 一个 (mode, num_warps, op, bytes)；曲线内各点的唯一差别是 grid。
结论取每条曲线的 ppmax_ns(grid) / ppmax_ns(grid=1)，只用最后一遍（--passes）的结果；
表里同时给出各程序中位数的比值 pmed_ratio，用来区分"真的变慢"和"程序数变多后最大值被抬高的离散"。
simt 行带 bishengir 报告的寄存器数与私栈大小；stack_bytes > 0（spilled，寄存器溢出到私栈）的行照常参与，只在表里标出。

用法：
  python s05_grid.py [--mode simd simt] [--op load store] [--grids 1 2 4 8 16 28 56] [--quick] [--dry-run]
"""
# 变体表（一条曲线 = 一个 (mode, num_warps, op, bytes)，曲线内每个 grid 一个变体）
# | 变体                                   | 与对照（同一曲线的 grid=1）的唯一差别 | 说明 |
# |----------------------------------------|--------------------------------------|------|
# | simd/<op>/<bytes>B/g<grid>              | 同时在跑的物理程序数（grid）           | MTE 搬运；num_warps 不参与 |
# | simt/W<num_warps>/<op>/<bytes>B/g<grid> | 同时在跑的物理程序数（grid）           | 逐线程访存；num_warps ∈ {4, 16} |
# load 变体：窗口内一条 tl.load，sink store 在窗口后。
# store 变体：要写的值由运行时的 pid 算出来，在第一个 barrier 之前算好，t0 = clk()；窗口内一条 tl.store。
# 取值：simd 字节 {1024, 4096, 16384, 65536, 131072}（--quick {4096}）；
#       simt W=4 字节 {1024, 4096}，W=16 字节 {4096, 16384}（每线程元素数 ≤ 8；--quick 两个 W 各 {4096}）；
#       grid 默认 [1, 2, 4, 8, 16, 28, 56]：1 → 56 之间的过渡形状也量出来；
#       costmodel 自己只用 1 和 56 两档（大于 56 按波数乘）。

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
import ldst_common as H  # noqa: E402
from ldst_common import clk  # noqa: E402

EXP = "s05"
SIMD_BYTES = [1024, 4096, 16384, 65536, 131072]
SIMD_QUICK = [4096]
SIMT_SETTINGS = [(4, [1024, 4096]), (16, [4096, 16384])]
SIMT_QUICK = [(4, [4096]), (16, [4096])]
DEVIATION_TH = 0.05        # |ppmax_ns(56)/ppmax_ns(1) - 1| > 5% → grid 维度要保留
REPEAT_NOTE_TH = 0.10      # 两遍之间 ppmax ticks 的偏离超过 10% 就提示


@triton.jit
def s05_load(X, OUT, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    x = tl.load(X + offs)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit
def s05_store(D, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = (offs + 1).to(tl.float32)        # 要写的值：由运行时的 pid 算出来，在第一个 barrier 之前算好
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    tl.store(D + offs, v)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


def safe_div(a, b):
    return a / b if b else float("nan")


def fmt_int(v, width):
    return f"{v:>{width}d}" if v is not None else f"{'-':>{width}s}"


def norm_grids(raw):
    gs = sorted(set(raw))
    bad = [g for g in gs if not 1 <= g <= H.NUM_VECTOR_CORES]
    if bad:
        raise SystemExit(f"--grids 只取 1~{H.NUM_VECTOR_CORES}：本实验只看一波以内。simt 下更大的 grid 会被启动器"
                         f"截到 {H.NUM_VECTOR_CORES} 个物理程序、靠 AutoBlockify 的循环跑完，那是多波的问题。越界：{bad}")
    if gs[0] != 1:
        print("[注意] --grids 里没有 1，已补上作为比值基准", flush=True)
        gs = [1] + gs
    return gs


def build_configs(args, grids, modes, ops):
    out = []
    for mode in modes:
        settings = [(4, SIMD_QUICK if args.quick else SIMD_BYTES)] if mode == "simd" else \
            (SIMT_QUICK if args.quick else SIMT_SETTINGS)
        for W, sizes in settings:
            for nbytes in sizes:
                I = nbytes // 4 // (32 * W)
                if mode == "simt" and (I > 8 or I * 32 * W != nbytes // 4):
                    raise SystemExit(f"simt 取值不合规：W={W} bytes={nbytes} 每线程元素数={I}")
                for op in ops:
                    for g in grids:
                        out.append({"mode": mode, "W": W, "bytes": nbytes, "op": op, "grid": g,
                                    "I": I if mode == "simt" else None})
    return out


def curve_key(c):
    """曲线 = (mode, num_warps, op, bytes)；simd 不看 num_warps，记 0。"""
    return (c["mode"], c["W"] if c["mode"] == "simt" else 0, c["op"], c["bytes"])


def tag_of(c):
    if c["mode"] == "simd":
        return f"simd/{c['op']}/{c['bytes']}B/g{c['grid']}"
    return f"simt/W{c['W']}/{c['op']}/{c['bytes']}B/g{c['grid']}"


def calibrate_all(grids, p, args):
    """每一遍开始时给每个 grid 标频（load、store 各一次，num_warps=4）。失败的 (op, grid) 不出现在返回值里。"""
    out = {}
    for g in grids:
        for op in ("load", "store"):
            try:
                rt = H.calibrate_rate(op, g, num_warps=4, residency=args.residency)
            except Exception as e:
                print(f"[FAIL] rate {op} g{g}: {H.err_text(e)}", flush=True)
                continue
            rt["pass_idx"] = p
            out[(op, g)] = rt
            if not rt.get("dry_run"):
                print(f"  [rate pass={p}] g={g} {op}: med={rt['rate_med']:.1f} min={rt['rate_min']:.1f} "
                      f"max={rt['rate_max']:.1f} win/prof={rt['win_over_prof']:.3f}", flush=True)
    return out


def measure(c, p, args, rate):
    """一个变体的一遍测量，返回 Runner 给的结果行。"""
    ne = c["bytes"] // 4
    n = c["grid"] * ne
    W = c["W"] if c["mode"] == "simt" else 0          # simd 下 num_warps 不参与，结果行里记 0
    run = H.Runner(c["mode"], c["grid"], num_warps=c["W"], n_launch=args.n_launch, warmup=args.warmup,
                   residency=args.residency, rate=rate, exp=EXP)
    if c["op"] == "load":
        mk = lambda tb, sl: (sl.get(n, torch.float32), sl.get(n, torch.float32), tb)
    else:
        mk = lambda tb, sl: (sl.get(n, torch.float32), tb)
    return run.run(s05_load if c["op"] == "load" else s05_store, mk, tag=tag_of(c), constexpr={"BLOCK": ne},
                   op=c["op"], bytes=c["bytes"], elements=ne, I=c["I"], num_warps=W, pass_idx=p)


def analyze(rows, configs, grids, rates, passes):
    last = passes - 1
    okrows = [r for r in rows if r.get("status") == "ok" and r["pass_idx"] == last]
    if not okrows:
        print("\n最后一遍没有测量成功的变体（见上面的 [FAIL] 行）。", flush=True)
        return

    def row_key(r):
        return (r["mode"], r["num_warps"], r["op"], r["bytes"], r["grid"])

    final = {row_key(r): r for r in okrows}
    first = {row_key(r): r for r in rows if r.get("status") == "ok" and r["pass_idx"] == 0}
    curves = []
    for c in configs:
        if curve_key(c) not in curves:
            curves.append(curve_key(c))

    print(f"\n== grid 并发（第 {last} 遍）：每曲线内 grid=1 是基准 ==")
    print(f"{'mode':5s}{'W':>4s} {'op':6s}{'bytes':>8s}{'grid':>6s}{'ppmax_ns':>12s}{'ns_ratio':>10s}"
          f"{'pmed_ratio':>12s}{'ticks_ratio':>13s}{'rate_med':>10s}{'regs':>6s}{'stack':>7s}  spill")
    spilled_rows = []
    for mode, W, op, nbytes in curves:
        ref = final.get((mode, W, op, nbytes, 1))
        wtxt = str(W) if W else "-"
        slow = []
        for g in grids:
            r = final.get((mode, W, op, nbytes, g))
            if r is None:
                print(f"{mode:5s}{wtxt:>4s} {op:6s}{nbytes:>8d}{g:>6d}   （这一遍没有成功结果）")
                continue
            ratio = safe_div(r["ppmax_ns"], ref["ppmax_ns"]) if ref else float("nan")
            if ratio - 1.0 > DEVIATION_TH:
                slow.append(g)
            regs, stack = r.get("used_regs"), r.get("stack_bytes")
            # 私栈 / 寄存器数来自 bishengir 对 SIMT VF 的报告：simd 行没有；simt 行读不到才是 "?"
            spill = "" if mode == "simd" else ("?" if stack is None else ("SPILL" if stack > 0 else ""))
            if stack is not None and stack > 0:
                spilled_rows.append(r["tag"])
            rate_txt = f"{r['rate_med']:>10.1f}" if r.get("rate_med") else f"{'-':>10s}"
            pmed = safe_div(r["pmed_ns"], ref["pmed_ns"]) if ref else float("nan")
            print(f"{mode:5s}{wtxt:>4s} {op:6s}{nbytes:>8d}{g:>6d}{r['ppmax_ns']:>12.1f}{ratio:>10.3f}"
                  f"{pmed:>12.3f}"
                  f"{safe_div(r['ppmax_ticks'], ref['ppmax_ticks']) if ref else float('nan'):>13.3f}"
                  f"{rate_txt}{fmt_int(regs, 6)}{fmt_int(stack, 7)}  {spill}")
        have = [g for g in grids if (mode, W, op, nbytes, g) in final]
        if ref is None or not have:
            print(f"  {mode} W={wtxt} {op} {nbytes}B：没有 grid=1 的成功结果，不算比值")
            continue
        gmax, rmax = max(have), final[(mode, W, op, nbytes, max(have))]
        dev = safe_div(rmax["ppmax_ns"], ref["ppmax_ns"]) - 1.0
        verdict = "grid 维度要保留" if abs(dev) > DEVIATION_TH else "并发下没有可见变化（<= 5%）"
        print(f"  {mode} W={wtxt} {op} {nbytes}B：最大 grid g={gmax}，ns 比偏离 {dev * 100:+.1f}% → {verdict}")
        if slow and slow[0] != 1:
            print(f"    从 g={slow[0]} 起变慢超过 5%")
    if spilled_rows:
        print(f"spilled（stack_bytes > 0，寄存器溢出，测到的不是纯访存代价）：{', '.join(spilled_rows)}")

    if last > 0:
        dev = []
        for k, r in final.items():
            f0 = first.get(k)
            if f0:
                ratio = safe_div(r["ppmax_ticks"], f0["ppmax_ticks"])
                dev.append((abs(ratio - 1.0), r["tag"], ratio))
        if dev:
            d, tag, ratio = max(dev)
            print(f"\n== 重复性：最后一遍对第 0 遍（含编译的那一遍）的 ppmax ticks ==")
            print(f"最大偏离 {d * 100:.1f}%（{tag}，比值 {ratio:.3f}）")
            if d > REPEAT_NOTE_TH:
                print("偏离超过 10%：编译间隔或频率漂移影响了含编译的那一遍；结论只看最后一遍。")
    by = {}
    for x in rates:
        if x.get("op") == "load":
            by.setdefault(x["grid"], []).append(x)
    drift = [f"g{g}: {v[0]['rate_med']:.1f}→{v[-1]['rate_med']:.1f}" for g, v in sorted(by.items()) if len(v) > 1]
    if drift:
        print("load 标频（第 0 遍前 → 最后一遍前，tick/us）：" + "  ".join(drift))


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="S5 grid 并发"))
    ap.add_argument("--mode", nargs="+", choices=["simd", "simt"], default=["simd", "simt"])
    ap.add_argument("--op", nargs="+", choices=["load", "store"], default=["load", "store"])
    ap.add_argument("--grids", type=int, nargs="+", default=[1, 2, 4, 8, 16, 28, 56],
                    help=f"要测的 grid，都取 1~{H.NUM_VECTOR_CORES}；1 是比值基准，缺了会自动补上")
    args = ap.parse_args()
    grids = norm_grids(args.grids)
    modes, ops = list(dict.fromkeys(args.mode)), list(dict.fromkeys(args.op))
    ctx = H.begin(args, EXP)
    dry, passes = ctx["dry_run"], ctx["passes"]
    configs = build_configs(args, grids, modes, ops)
    print(f"变体 {len(configs)} 个；测量 {passes} 遍", flush=True)

    rows, rates = [], []
    for p in range(passes):
        rate = calibrate_all(grids, p, args) if "simt" in modes else {}
        rates += list(rate.values())
        for c in configs:
            rl = rate.get(("load", c["grid"]))      # 两个 op 都用 load 标出来的 rate 换算（README 的约定）
            if c["mode"] == "simt" and rl is None and not dry:
                row = dict(status="error", error=f"g{c['grid']} 的 load 标频失败，simt 时间无法换算",
                           tag=tag_of(c), pass_idx=p, mode="simt", grid=c["grid"], num_warps=c["W"],
                           op=c["op"], bytes=c["bytes"], elements=c["bytes"] // 4, I=c["I"])
            else:
                row = measure(c, p, args, rl)
            rows.append(row)

    if dry:
        n = {}
        for r in rows:
            n[r["status"]] = n.get(r["status"], 0) + 1
        print(f"\n== 只编译，没有启动：{n} ==", flush=True)
        return H.finish(ctx, rows, rates)
    analyze(H.best_rows(rows, passes), configs, grids, rates, passes)
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
