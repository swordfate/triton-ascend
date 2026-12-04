"""S4 simt：num_warps 与 superblock factor 是不是只通过"每核驻留 warp 数"R = num_warps × factor 起作用。

问题：把同一个 tile 分给更多 warp（num_warps），和让一个物理程序同时带上更多逻辑程序
（superblock factor），先验上都只是增加"在飞的访存数"（FINDINGS §2.2 的 P6）。如果 (R, I) 相同
的配置时间也相同，这两个因子就可以合并成一个 R。
I = 每线程元素数 = E / (32 × num_warps)，E 是一个逻辑程序处理的 fp32 元素数。
factor 在 grid=1 下不起作用，所以只在满波下研究：逻辑 grid = 56 × factor，启动时被截到 56 个
物理程序，每个物理程序带上 factor 个逻辑程序。

每个配置先过自检，任何一项不符都记成 skipped_precheck，不参与结论：
  * pid_probe（每一遍都做，便宜）：56×F 个逻辑程序各有自己的 program_id、TIME 槽都写到了
    （superblock 下的运行时语义）。探针只在第一次编译，那一遍同时核对它的编译记录：
    带 --enable-auto-blockify-loop，F>1 时带 --super-block-factor=F；
  * 被测 kernel 自己的编译记录：纯 simt、时钟占位符换成了 clock64、带 --enable-auto-blockify-loop，
    F>1 时带 --super-block-factor=F（F=1 时不带）。编译标志由 ldst_common 按变体登记，每一遍都核对。
F>1 的配置在最后一遍之后另外做一次聚合诊断：同一个物理程序里 F 个逻辑程序的 t0 应当几乎相同
（它们是同时跑的，不是被循环一个接一个执行的）。不过的组不按窗口下结论，只给"一个物理程序最早的
t0 到最晚的 t1"的跨度作参考。
stack_bytes > 0 的行是寄存器溢出（SPILL）：标出来，照常参与组内比较（溢出也是真实行为）；
编不过或运行出错的变体记成 error 行并跳过。

结论取组内 ppmax ticks 的 (max-min)/mean：< 5% 说明 num_warps 与 factor 可以合并成 R。
测量遍数由通用参数 --passes 决定（默认 2）：第 0 遍边编译边测，只作参考；结论取最后一遍。

用法：
  python s04_simt_warps_factor.py [--quick] [--dry-run] [--blacklist-override]
"""
# 变体表（三元组 = num_warps, factor, E；E = 每个逻辑程序的 fp32 元素数；逻辑 grid = 56 × factor）
# 同一组里 R = W×F、I = E/(32W)、每核元素数 I×32×R 都相同，唯一差别是 (num_warps, factor, E) 怎么拆。
# | 组  | num_warps | factor |    E | R = W×F | I = E/(32W) | 每核元素 I×32×R |
# |-----|-----------|--------|------|---------|-------------|----------------|
# | R4  |         1 |      4 |   32 |       4 |           1 |             128 |
# | R4  |         2 |      2 |   64 |       4 |           1 |             128 |
# | R4  |         4 |      1 |  128 |       4 |           1 |             128 |
# | R8  |         2 |      4 |  128 |       8 |           2 |             512 |
# | R8  |         4 |      2 |  256 |       8 |           2 |             512 |
# | R8  |         8 |      1 |  512 |       8 |           2 |             512 |
# | R16 |         4 |      4 |  512 |      16 |           4 |            2048 |
# | R16 |         8 |      2 | 1024 |      16 |           4 |            2048 |
# | R16 |        16 |      1 | 2048 |      16 |           4 |            2048 |
# | R32 |         8 |      4 | 2048 |      32 |           8 |            8192 |
# | R32 |        16 |      2 | 4096 |      32 |           8 |            8192 |
# | R32 |        32 |      1 | 8192 |      32 |           8 |            8192 |
# --quick 只跑 R16 这一组。
# 四组沿对角线取 I = 1、2、4、8（每核元素数 128、512、2048、8192）。脚本一律现算 I，不写死标签。

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
import ldst_common as H  # noqa: E402
from ldst_common import clk  # noqa: E402

EXP = "s04"
NCORE = H.NUM_VECTOR_CORES
# 每组 (R, [(num_warps, factor, E), ...])，与文件头的变体表一一对应
GROUPS = [
    (4, [(1, 4, 32), (2, 2, 64), (4, 1, 128)]),
    (8, [(2, 4, 128), (4, 2, 256), (8, 1, 512)]),
    (16, [(4, 4, 512), (8, 2, 1024), (16, 1, 2048)]),
    (32, [(8, 4, 2048), (16, 2, 4096), (32, 1, 8192)]),
]
QUICK_R = 16            # --quick 只跑这一组
SPREAD_TH = 0.05        # 组内 (max-min)/mean < 5% → 可以合并
AGG_TH = 0.5            # 聚合诊断：同组 t0（或窗口）的相对极差 < 0.5 才算"并在一起同时跑"
REPEAT_NOTE_TH = 0.10   # 两遍之间 ppmax ticks 的偏离超过 10% 就提示


@triton.jit
def s04_copy_window(X, OUT, TIME, BLOCK: tl.constexpr):
    # 窗口内只有一条 load，sink store 在窗口外。窗口里没有由运行时量算出来的操作数，不需要 anchor。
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


def safe_div(a, b):
    return a / b if b else float("nan")


def fmt_int(v, width):
    return f"{v:>{width}d}" if v is not None else f"{'-':>{width}s}"


def spilled(r):
    return False      # 溢出但能跑的行照常参与比较；私栈大小仍显示在表里（spill_text）


def spill_text(r):
    s = r.get("stack_bytes")
    if s is None:
        return "?"
    return "SPILL" if s > 0 else "ok"


def build_configs(args):
    out = []
    for R, triples in GROUPS:
        if args.quick and R != QUICK_R:
            continue
        same = set()
        for W, F, E in triples:
            I, rem = divmod(E, 32 * W)
            if rem or I > 8 or W * F != R:
                raise SystemExit(f"变体表自相矛盾：W={W} F={F} E={E} R={R}")
            same.add((I, I * 32 * R))
            out.append({"tag": f"R{R}/W{W}_F{F}_E{E}", "group": R, "W": W, "F": F, "E": E,
                        "I": I, "elems_per_core": I * 32 * R})
        if len(same) != 1:
            raise SystemExit(f"R={R} 这一组里 I 或每核元素数不一致：{sorted(same)}")
    return out


def row_base(cfg, p):
    """结果行里描述这个变体的字段；手写的 skipped / error 行与 Runner 产生的行用同一套。"""
    return {"tag": cfg["tag"], "pass_idx": p, "mode": "simt", "grid": NCORE * cfg["F"], "num_warps": cfg["W"],
            "factor": cfg["F"], "group": cfg["group"], "W": cfg["W"], "F": cfg["F"], "E": cfg["E"],
            "I": cfg["I"], "elems_per_core": cfg["elems_per_core"]}


def probe(cfg, prev):
    """上机自检，每一遍、每个配置之前都做一次。

    1. H.check_program_ids：56×F 个逻辑程序各有自己的 program_id，并且每个程序的 TIME 槽都写到了。
       superblock 把多个逻辑程序并进一个物理程序；如果 program_id 不再是逻辑程序号，计时槽会互相覆盖。
    2. 看 pid_probe 这次调用新产生的编译记录（H.last_compiles 返回的是进程内全部记录，所以只取差集）：
       必须带 --enable-auto-blockify-loop，F>1 时 --super-block-factor 必须等于 F。
       探针只编译一次，之后的遍命中缓存、没有新记录，这时沿用第一次（prev）核对过的标志。
    --dry-run 下 check_program_ids 只编译探针，返回 ok=True、info 以 "dry-run" 开头。
    """
    W, F = cfg["W"], cfg["F"]
    grid = NCORE * F
    n0 = len(H.last_compiles("pid_probe"))
    ok, info = H.check_program_ids(grid, H.launch_kwargs("simt", grid, W, F))
    new = H.last_compiles("pid_probe")[n0:]
    if new:
        abl = all(c["auto_blockify_loop"] for c in new)
        sbf = sorted({c["super_block_factor"] for c in new})
    elif prev is not None:
        abl, sbf = prev["probe_abl"], prev["probe_sbf"]
    else:
        abl, sbf = None, []
    why = []
    if not ok:
        why.append(f"pid_probe 自检不过：{info}")
    if not new and prev is None:
        why.append("pid_probe 没有产生新的编译记录，无法核对编译标志")
    elif new:
        if not abl:
            why.append("pid_probe 编译没带 --enable-auto-blockify-loop")
        if F > 1 and sbf != [str(F)]:
            why.append(f"pid_probe 的 --super-block-factor={sbf}，应为 {F}")
    return {"probe_ok": ok, "probe_info": info, "probe_abl": abl, "probe_sbf": sbf,
            "probe_compiled": bool(new), "probe_pass": not why, "probe_reason": "; ".join(why)}


def flags_ok(row, cfg):
    """被测 kernel 自己的编译记录（Runner 从编译记录带进结果行的字段）。返回不符的原因，空串 = 通过。"""
    want = str(cfg["F"]) if cfg["F"] > 1 else ""
    why = []
    if not row["pure_simt"]:
        why.append("不是 --pure-simt 编译")
    if row["clock_patched"] <= 0:
        why.append("时钟占位符没有被换成 clock64")
    if not row["auto_blockify_loop"]:
        why.append("编译没带 --enable-auto-blockify-loop")
    if row["super_block_factor"] != want:
        why.append(f"--super-block-factor={row['super_block_factor']!r}，应为 {want!r}")
    return "; ".join(why)


def measure(cfg, p, pre, args, rate):
    """一个变体的一遍测量，返回 Runner 给的结果行。"""
    grid = NCORE * cfg["F"]
    ne = grid * cfg["E"]
    run = H.Runner("simt", grid, num_warps=cfg["W"], factor=cfg["F"], n_launch=args.n_launch,
                   warmup=args.warmup, residency=args.residency, rate=rate, exp=EXP)
    meta = {k: v for k, v in row_base(cfg, p).items() if k not in ("tag", "mode", "grid")}
    return run.run(s04_copy_window, lambda tb, sl: (sl.get(ne, torch.float32), sl.get(ne, torch.float32), tb),
                   tag=cfg["tag"], constexpr={"BLOCK": cfg["E"]}, rate=rate, **meta, **pre)


def t0_diag(cfg, args):
    """聚合诊断：superblock 在运行时有没有真的把 F 个逻辑程序并进同一个物理程序同时跑。

    把同一个 kernel 再启动若干次，读出每个逻辑程序的 t0、t1。如果 F 个逻辑程序是同时跑的，它们的
    t0 应当几乎相同、窗口也几乎相同；如果只是被 AutoBlockify 的循环一个接一个执行，同组 t0 会相差
    好几个窗口。后一种情况下每个逻辑程序的窗口只覆盖 E 个元素，"窗口 = 一个物理程序的工作量"
    这个前提就不成立，按窗口做的组内比较也就不成立——而且那时组内窗口会因为 I 相同而碰巧接近，
    所以必须有这个诊断。
    物理程序与逻辑程序的对应关系有两种可能（连块 [b·F, b·F+F)、跨步 b, b+56, ...），都算出来，
    取更像聚合的那一个（不同核的 clock64 读数不能直接比，所以只比同组内的差值）。
    另外记下每个物理程序的"跨度"（组内最大的 t1 减最小的 t0）：它是这个核搬完 E×F 个元素的
    实际用时，不管 F 个逻辑程序是同时跑还是一个接一个跑都成立。
    """
    F, W, E = cfg["F"], cfg["W"], cfg["E"]
    grid = NCORE * F
    ne = grid * E
    tb = H.time_buffer(grid)
    H.set_tag(f"{EXP}/diag/{cfg['tag']}")
    runs = []                                  # 每次 launch 的 (t0 列表, t1 列表)
    try:
        for _ in range(max(1, args.n_launch)):
            H.clear_time(tb)
            sl = H.Slicer(args.residency)
            s04_copy_window[(grid,)](sl.get(ne, torch.float32), sl.get(ne, torch.float32), tb,
                                     BLOCK=E, **H.launch_kwargs("simt", grid, W, F))
            torch.npu.synchronize()
            t = tb.cpu().tolist()
            if H.unwritten_slots(t, grid):
                return {"diag_error": "诊断 launch 没有写全 TIME"}
            runs.append((t[0::H.TIME_SLOTS], t[1::H.TIME_SLOTS]))
    except Exception as e:
        return {"diag_error": H.err_text(e)}
    out = {}
    for name, key in (("chunk", lambda i: i // F), ("stride", lambda i: i % NCORE)):
        grp = {}
        for i in range(grid):
            grp.setdefault(key(i), []).append(i)
        t0r, winr, spans = [], [], []
        for ids in grp.values():                # 一个组 = 假设的一个物理程序
            wm = [statistics.median([b[i] - a[i] for a, b in runs]) for i in ids]      # 每程序窗口的中位
            m = statistics.median(wm)
            if m <= 0:
                continue
            t0r.append(statistics.median([max(a[i] for i in ids) - min(a[i] for i in ids) for a, b in runs]) / m)
            winr.append((max(wm) - min(wm)) / m)
            spans.append(statistics.median([max(b[i] for i in ids) - min(a[i] for i in ids) for a, b in runs]))
        out[f"t0_ratio_{name}"] = statistics.median(t0r) if t0r else None
        out[f"win_ratio_{name}"] = statistics.median(winr) if winr else None
        out[f"span_ticks_{name}"] = max(spans) if spans else None
    return out


def calibrate(op, p, args):
    """每一遍开始时标一次频（grid=1、num_warps=4；load、store 各自标）。失败返回 None。

    2026-11-27 更正：原来在 grid=56 上标。56 个 vector 里取中位的那一个，它的窗口比 profiler 记的
    （最慢的 vector）短，窗口/profiler 只有 0.63~0.72，容易被判成不可信（第 4 轮里前两遍因此全军覆没）。
    各变体换算用的本来就是 rate_med（逐 vec 的 rate 数组和逻辑 grid 对不上时不使用），核钟各核相同，
    所以改在 grid=1 上标：那里窗口/profiler 是 0.86~0.89，稳定。"""
    try:
        rt = H.calibrate_rate(op, 1, num_warps=4, residency=args.residency)
    except Exception as e:
        print(f"[FAIL] rate {op} g=1: {H.err_text(e)}", flush=True)
        return None
    rt["pass_idx"] = p
    if not rt.get("dry_run"):
        print(f"  [rate pass={p}] {op}: med={rt['rate_med']:.1f} min={rt['rate_min']:.1f} max={rt['rate_max']:.1f} "
              f"win/prof={rt['win_over_prof']:.3f}", flush=True)
    return rt


def agg_value(r, name):
    a, b = r.get(f"t0_ratio_{name}"), r.get(f"win_ratio_{name}")
    return None if a is None or b is None else max(a, b)


def best_mapping(r):
    """两种对应假设里更像聚合的那一个，返回 (名字, t0/窗口的相对极差)；都没有数据返回 None。"""
    vals = [(name, agg_value(r, name)) for name in ("chunk", "stride")]
    vals = [(n, v) for n, v in vals if v is not None]
    return min(vals, key=lambda x: x[1]) if vals else None


def agg_text(r):
    """聚合诊断的文字：更像聚合的那种对应关系的比值，加 [ok] / [NG]。"""
    if r.get("diag_error"):
        return "诊断失败"
    best = best_mapping(r)
    if best is None:
        return "无数据"
    mark = "ok" if best[1] < AGG_TH else "NG"
    return f"{best[1]:.2f}({best[0]}) [{mark}]"


def aggregate_ok(r):
    best = best_mapping(r)
    return best is not None and best[1] < AGG_TH


def span_ticks(r):
    """一个物理程序的跨度（最早的 t0 到最晚的 t1）在各物理程序里的最大值，取更像聚合的那种对应关系。"""
    best = best_mapping(r)
    return r.get(f"span_ticks_{best[0]}") if best else None


def analyze(rows, configs, rates, passes):
    last = passes - 1
    okrows = [r for r in rows if r.get("status") == "ok"]
    final = [r for r in okrows if r["pass_idx"] == last]
    if not final:
        print("\n最后一遍没有测量成功的变体（见上面的 [FAIL] / [SKIP] 行）。", flush=True)
        return
    first = {r["tag"]: r for r in okrows if r["pass_idx"] == 0}

    print(f"\n== 组内对比（第 {last} 遍；ticks = 每个逻辑程序窗口的 ppmax；每核元素 = I × 32 × R）==")
    print(f"{'group':<6s}{'W':>3s}{'F':>3s}{'E':>7s}{'I':>3s}{'elems/core':>11s}{'ppmax_ticks':>13s}{'span':>9s}"
          f"{'ns':>10s}{'elems/tick':>11s}{'regs':>6s}{'stack':>7s}  spill  aggregate")
    groups_run = sorted({c["group"] for c in configs})
    decided, partial, all_good = [], [], True
    for R, _ in GROUPS:
        if R not in groups_run:
            continue
        want = [c for c in configs if c["group"] == R]
        grp = sorted((r for r in final if r["group"] == R), key=lambda r: r["W"])     # 与变体表同序
        for r in grp:
            agg, sp_txt = "-", "-"
            if r["F"] > 1:
                agg = agg_text(r)
                sp = span_ticks(r)
                sp_txt = f"{sp:.1f}" if sp else "无"
            print(f"{'R%d' % R:<6s}{r['W']:>3d}{r['F']:>3d}{r['E']:>7d}{r['I']:>3d}{r['elems_per_core']:>11d}"
                  f"{r['ppmax_ticks']:>13.1f}{sp_txt:>9s}{r['ppmax_ns_rate_med']:>10.1f}"
                  f"{safe_div(r['elems_per_core'], r['ppmax_ticks']):>11.3f}"
                  f"{fmt_int(r.get('used_regs'), 6)}{fmt_int(r.get('stack_bytes'), 7)}"
                  f"  {spill_text(r):<5s}  {agg}")
        if len(grp) != len(want):
            print(f"  R{R}: 变体不全（{len(grp)}/{len(want)}），这一组不下结论")
            continue
        sp = [r["tag"] for r in grp if spilled(r)]
        clean = [r for r in grp if not spilled(r)]
        if sp:
            print(f"  R{R}: SPILL（stack_bytes > 0，寄存器溢出，测到的不是纯 load 代价，不计入组内比较）：{', '.join(sp)}")
        if any(r.get("stack_bytes") is None for r in clean):
            print(f"  R{R}: 有变体读不到 bishengir 的私栈/寄存器报告（stack=?），溢出情况未知")
        bad = [r["tag"] for r in clean if r["F"] > 1 and not aggregate_ok(r)]
        if bad:
            print(f"  R{R}: 聚合诊断不过（{', '.join(bad)}）：每个逻辑程序的窗口不等于一个物理程序的工作量，"
                  f"按窗口的组内比较不成立，这一组不下结论")
            te = [(span_ticks(r) if r["F"] > 1 else r["ppmax_ticks"]) for r in clean]
            if all(te):
                s2 = (max(te) - min(te)) / statistics.mean(te)
                print(f"    参考（不作结论）：改按「一个物理程序最早的 t0 到最晚的 t1」的跨度来比，组内 "
                      f"(max-min)/mean = {s2 * 100:.1f}%。跨度大的拆法说明 factor 没有让同一个核同时搬更多数据")
            continue
        if len(clean) < 2:
            print(f"  R{R}: 没有溢出的变体不足 2 个，这一组不下结论")
            continue
        ts = [r["ppmax_ticks"] for r in clean]
        spread = (max(ts) - min(ts)) / statistics.mean(ts)
        good = spread < SPREAD_TH
        decided.append(R)
        all_good = all_good and good
        if len(clean) < len(grp):
            partial.append(R)
        note = "" if len(clean) == len(grp) else f"（只比较了 {len(clean)}/{len(grp)} 个无溢出的变体）"
        print(f"  R{R}: 组内 (max-min)/mean = {spread * 100:.1f}%{note}  → "
              f"{'< 5%，组内一致' if good else '>= 5%，组内不一致'}")

    if partial:
        print(f"注意：{'、'.join('R%d' % r for r in partial)} 组里有变体溢出，只比较了剩下的变体，结论比整组弱。")
    if sorted(decided) != groups_run:
        print("\n结论：数据不足，不能下结论（见上）。")
    elif all_good:
        print("\n结论：每一组的组内极差都 < 5% → num_warps 与 factor 可以合并成 R = num_warps × factor。")
    else:
        print("\n结论：有组的组内极差 >= 5% → 不能合并成 R（见上是哪一组）。")

    if last > 0:
        dev = []
        for r in final:
            f0 = first.get(r["tag"])
            if f0:
                ratio = safe_div(r["ppmax_ticks"], f0["ppmax_ticks"])
                dev.append((abs(ratio - 1.0), r["tag"], ratio))
        if dev:
            d, tag, ratio = max(dev)
            print(f"\n== 重复性：最后一遍对第 0 遍（含编译的那一遍）的 ppmax ticks ==")
            print(f"最大偏离 {d * 100:.1f}%（{tag}，比值 {ratio:.3f}）")
            if d > REPEAT_NOTE_TH:
                print("偏离超过 10%：编译间隔或频率漂移影响了含编译的那一遍；结论只看最后一遍。")
    rl = [x for x in rates if x.get("op") == "load"]
    if len(rl) > 1:
        drift = safe_div(rl[-1]["rate_med"], rl[0]["rate_med"]) - 1.0
        print(f"load 标频：第 {rl[0]['pass_idx']} 遍前 {rl[0]['rate_med']:.1f}，第 {rl[-1]['pass_idx']} 遍前 "
              f"{rl[-1]['rate_med']:.1f} tick/us，漂移 {drift * 100:+.1f}%")


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="S4 simt：num_warps × superblock factor"))
    ap.add_argument("--blacklist-override", action="store_true",
                    help="兜底：H.begin(args, 's04', superblock_clock=True)，让带时钟占位符的 kernel 不被 "
                         "AutoBlockify 黑名单拦下。默认不开——工具链上确认过，显式 simt_only 下默认就带着 "
                         "--enable-auto-blockify-loop 和 --super-block-factor")
    args = ap.parse_args()
    ctx = H.begin(args, EXP, superblock_clock=args.blacklist_override)
    dry, passes = ctx["dry_run"], ctx["passes"]
    configs = build_configs(args)
    print(f"变体 {len(configs)} 个，每个编译 pid_probe 与 s04_copy_window 各一次；测量 {passes} 遍", flush=True)

    rows, rates, admitted = [], [], {}      # 第 0 遍过了全部检查的变体：tag -> 那一遍的自检记录
    for p in range(passes):
        rate_l, rate_s = calibrate("load", p, args), calibrate("store", p, args)
        rates += [r for r in (rate_l, rate_s) if r]
        for cfg in configs:
            tag = cfg["tag"]
            if p > 0 and tag not in admitted:
                continue                      # 第 0 遍没过自检的变体不再测
            pre = probe(cfg, admitted.get(tag))
            if not pre["probe_pass"]:
                rows.append(dict(status="skipped_precheck", reason=pre["probe_reason"], **row_base(cfg, p), **pre))
                print(f"  [SKIP] {tag}（第 {p} 遍）: {pre['probe_reason']}", flush=True)
                continue
            if rate_l is None and not dry:
                row = dict(status="error", error="load 标频失败，simt 时间无法换算", **row_base(cfg, p), **pre)
            else:
                row = measure(cfg, p, pre, args, rate_l)
                if row.get("status") in ("ok", "compiled"):
                    # 编译标志由 ldst_common 按变体登记（flags_for），命中缓存的遍也带着同一份
                    why = flags_ok(row, cfg)
                    if why:
                        row["status"] = "skipped_precheck"
                        row["reason"] = why + "（可以加 --blacklist-override 重跑）"
                        print(f"  [SKIP] {tag}: {row['reason']}", flush=True)
            # 准入只看自检（编译标志、程序号与计时槽对应）过没过，不看这一遍的测量成功与否：
            # 第 0 遍的标频失败时所有行都记成 error，不能因此把变体全部挡在后面的遍之外
            if p == 0 and pre["probe_pass"]:
                admitted[tag] = pre
            if row["status"] == "ok" and cfg["F"] > 1 and p > 0:
                # 每一遍（不含含编译的第 0 遍）都做：分析用的是各遍中位的那一行，只在最后一遍做的话
                # 选中的行上可能没有诊断字段
                row.update(t0_diag(cfg, args))
            rows.append(row)

    if dry:
        n = {}
        for r in rows:
            n[r["status"]] = n.get(r["status"], 0) + 1
        print(f"\n== 只编译，没有启动：{n} ==", flush=True)
        return H.finish(ctx, rows, rates)
    analyze(H.best_rows(rows, passes), configs, rates, passes)
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
