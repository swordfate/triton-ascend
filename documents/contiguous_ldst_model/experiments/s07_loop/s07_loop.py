"""S7 循环：同一批 load，迭代次数 k、有无循环携带依赖、普通 / grid-stride 寻址，
会不会改变 load 的行为。

每个迭代读一段连续的 E 个 fp32：simd 取 E=1024（4KB）；simt 取 E = 8*32*num_warps
（每线程 8 个元素；num_warps ≤ 32 时按构造不溢出，更大的 num_warps 不跑）。
窗口包住整个循环；acc（[E]，窗口前清零）或 s（标量，窗口前初始化）在窗口之后作为
sink 存出去。循环骨架（所有变体逐字相同）：

    for i in range(k):
        base = <addressing>
        p = X + base * E + tl.arange(0, E)
        <变体语句>

变体表（同一个 kernel，VARIANT / ADDR 是 constexpr 开关；switch 之外的代码逐字共用）：
| 变体   | 与对照的唯一差别（p 之后的那一条语句）                              | 说明 |
|--------|---------------------------------------------------------------------|------|
| xor    | acc ^= bitcast_int32(tl.load(p))                                    | 对照：各轮 load 互相独立，结果全部用到（携带的只是一条异或） |
| carry  | acc += tl.load(p)                                                   | 累加型循环携带依赖（线上最常见） |
| nomem  | acc = acc * (1.0 - acc)，初值 0.5；带一条 mask 永不成立的 store        | 不访存：循环自身开销（折叠不掉、不会被挪出窗口） |
| store  | x = tl.load(p); tl.store(Y + base * E + tl.arange(0, E), x + 1.0)  | 每轮独立的 load → 算 → store |
| scalar | x = tl.load(p); s = tl.maximum(s, tl.max(x, axis=0))                | 携带的是标量（running max，归约式） |

寻址（ADDR，constexpr）：plain = pid * k + i；stride = i * tl.num_programs(0) + pid。
grid=1 时两者相同，只跑 plain；grid≠1 时只给 store、carry 两种变体加跑 stride。

固定量：fp32、grid（默认 1）、simt 的 num_warps（默认 4）、冷数据（--residency 可改）、
每个变体每遍 warmup + n_launch 次 launch、X/Y/OUT 的切片大小与顺序。k 是运行时标量
（do_not_specialize），换 k 不重新编译。

测量遍数（--passes，默认 2）：每一遍开头重新标频，所有变体带 pass_idx 再跑一遍。
第 1 遍边编译边测，只作参考；结论只用最后一遍（没有编译间隔）。

分析：每个 (mode, num_warps, 变体, 寻址) 用 k >= 4 的点做最小二乘 window = a + b*k，
打印 a、b、每个 k 的 window/k、私栈 / 寄存器数；组内比较 b（plain 相对 xor，
stride 相对同名变体的 plain）；b 的差别不到 5% 记为无差别。
stack_bytes > 0（寄存器溢出到私栈）但能跑的变体照常进拟合和比较，表里标出私栈大小；编不过或运行出错的变体记成 error 行并跳过。

用法：python s07_loop.py [--quick] [--grids 1 56] [--num-warps 1 4 16]
                         [--modes simd simt] [--k 1 2 4 8 16 32 64] [--passes 2] [--dry-run]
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

EXP = "s07_loop"
# (名字, VARIANT 的 constexpr 取值)，顺序即运行顺序
VARIANTS = [("xor", 0), ("carry", 2), ("nomem", 3), ("store", 4), ("scalar", 5)]
ADDRS = [("plain", 0), ("stride", 1)]
STRIDE_VARIANTS = ("store", "carry")     # grid≠1 时加跑 stride 寻址的变体
KS_FULL = [1, 2, 4, 8, 16, 32, 64]
KS_QUICK = [1, 4, 16]
K_FIT_MIN = 4                            # 拟合只用 k >= 4 的点
SIMD_E = 1024                            # simd：每次迭代 1024 个 fp32 = 4KB
SIMT_I = 8                               # simt：每线程 8 个元素（E = SIMT_I * 32 * num_warps）
MAX_WARPS = 32                           # simt：I = 8 时只有 num_warps ≤ 32 才保证不溢出（README 检查单第 5 条）
PROD_RATE_MIN = 1000.0                   # 生产档的核钟走速约 1600 tick/us；明显低于此说明卡在深闲频态
THRESH = 0.05                            # b 的相对差不到 5% 记为无差别


# 变体（VARIANT，constexpr；循环体里 p 之后的那一条语句）。
#   2026-11-27 更正：原来的 pure（acc = tl.load(p)，每轮覆盖）和 use（acc = tl.load(p) + 1.0）里，
#   只有最后一轮的结果被用到，simt 下编译器把前面各轮的 load 当死代码删掉了（窗口不随 k 增长）；
#   nomem 的 acc * 1.0 被折叠成 0（改成 acc * a + b 这种线性递推后 simt 下仍被求了闭式）。
#   现在每个变体的每一轮都必须留下可观察的结果，循环体里不含编译器能折叠或求闭式的表达式。
#   0 xor    : acc ^= bitcast_int32(tl.load(p))                              各轮 load 互相独立，结果全部用到（携带的只是一条异或）
#   2 carry  : acc += tl.load(p)                                             累加型携带依赖
#   3 nomem  : acc = acc * (1.0 - acc)，初值 0.5；再跟一条 mask 永不成立的 store  不访存（循环自身的开销）
#   4 store  : x = tl.load(p); tl.store(Y + base * E + lane, x + 1.0)        load → 算 → store
#   5 scalar : x = tl.load(p); s = tl.maximum(s, tl.max(x, axis=0))          标量携带
# 寻址（ADDR，constexpr）：0 plain = pid * k + i；1 stride = i * tl.num_programs(0) + pid
@triton.jit(do_not_specialize=["k"])
def s07_loop_kernel(X, Y, OUT, TIME, k, E: tl.constexpr, VARIANT: tl.constexpr, ADDR: tl.constexpr,
                    PIN: tl.constexpr):
    """窗口包住整个循环。两个开关都是 constexpr，编译出来的每个变体等同于一份手写的 kernel。

    acc 与 s 都在窗口前初始化：各变体里用不到的那个是常量，不产生代码。
    窗口内唯一由运行时量算出来的操作数是地址（base、p），它依赖循环变量 i，只能在循环里算；
    其中不依赖 i 的部分（pid * k）是循环不变量，会被编译器提到循环外面，但仍在窗口之内，
    计入截距 a 而不是斜率 b，六个变体都一样。
    """
    pid = tl.program_id(0)
    lane = tl.arange(0, E)
    if VARIANT == 0:
        acc = tl.zeros([E], dtype=tl.int32)       # xor：按位异或累加
    elif VARIANT == 3:
        acc = tl.full([E], 0.5, dtype=tl.float32)   # nomem：初值不能是 0（否则非线性递推的结果恒为 0）
    else:
        acc = tl.zeros([E], dtype=tl.float32)
    s = -1.0e30
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    for i in range(k):
        if ADDR == 0:
            base = pid * k + i
        else:
            base = i * tl.num_programs(0) + pid
        p = X + base * E + lane
        if VARIANT == 0:
            acc ^= tl.load(p).to(tl.int32, bitcast=True)
        elif VARIANT == 2:
            acc += tl.load(p)
        elif VARIANT == 3:
            acc = acc * (1.0 - acc)         # 非线性：线性递推（acc * a + b）会被编译器求闭式
            if PIN:
                # mask 永远不成立（acc 在 (0, 1) 里），没有访存；只是让这一轮留在窗口里：
                # simt 下纯计算的循环会被编译器挪到窗口之后。只在 simt 下加（PIN=1）：
                # simd 下不加也不会被挪出去，而加了之后后端编译失败
                # （hivmc-a5："cannot find any bitcode files for host"，2026-11-27 在 37 上确认）。
                tl.store(OUT + lane, acc, mask=acc < -1.0)
        elif VARIANT == 4:
            x = tl.load(p)
            tl.store(Y + base * E + lane, x + 1.0)
        else:
            x = tl.load(p)
            s = tl.maximum(s, tl.max(x, axis=0))
    tl.debug_barrier()
    t1 = clk()
    if VARIANT == 5:
        tl.store(OUT + pid, s)
    else:
        tl.store(OUT + pid * E + lane, acc.to(tl.float32))
    tl.store(TIME + pid * 16 + 1, t1)


def addr_list(g, vname):
    """grid=1 时 plain 与 stride 相同，只跑 plain；grid≠1 时只给 store、carry 加跑 stride。"""
    if g != 1 and vname in STRIDE_VARIANTS:
        return ADDRS
    return ADDRS[:1]


def make_args(nxy, nout, k):
    """X、Y 各取 nxy 个元素，OUT 取 nout 个，最后是 trip count。

    不写 Y 的变体也照样取 Y 的切片：这样每个变体每次 launch 从数据池里取走的段数、
    长度、顺序完全一样，X 的落点不会因为变体而不同。
    """
    def f(tb, sl):
        return (sl.get(nxy, torch.float32), sl.get(nxy, torch.float32), sl.get(nout, torch.float32), tb, k)
    return f


def calibrate(g, args, rates, p):
    """给这个 grid 标频：load、store 各一次（同一进程内，每一遍开头各标一次）。
    返回 load 的 rate（simt 换算用），标不出来返回 None；两个 rate 都记进 rates。"""
    got = None
    for op in ("load", "store"):
        try:
            r = H.calibrate_rate(op, g, num_warps=4, residency=args.residency)
        except Exception as e:  # 标频失败不能让脚本停下：这个 grid 的 simt 变体记成 error
            print(f"[FAIL] calibrate_rate({op}, grid={g}): {H.err_text(e)}", flush=True)
            continue
        r["pass_idx"] = p
        rates.append(r)
        low = not args.dry_run and r["rate_med"] < PROD_RATE_MIN
        print(f"  [rate g={g}] {op}: med={r['rate_med']:.1f} min={r['rate_min']:.1f} max={r['rate_max']:.1f} tick/us"
              + ("  [注意] 核钟走速不在生产档，simt 的绝对时间只对该频态成立" if low else ""), flush=True)
        if op == "load":
            got = r
    return got


def fit_line(pts):
    """最小二乘拟合 y = a + b*x，返回 (a, b, 最大残差)；不同的 x 不足两个时返回 None。"""
    xs = [x for x, _ in pts]
    if len(set(xs)) < 2:
        return None
    n = len(pts)
    sx = sum(xs)
    sy = sum(y for _, y in pts)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in pts)
    b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    a = (sy - b * sx) / n
    return a, b, max(abs(y - (a + b * x)) for x, y in pts)


def rel_diff(x, ref):
    """相对差 (x - ref) / ref；ref 缺失或为 0 时返回 None。"""
    if x is None or not ref:
        return None
    return (x - ref) / ref


def verdict(rel):
    """|rel| < 5% 记为无差别。"""
    if rel is None:
        return "-"
    if abs(rel) < THRESH:
        return "无差别(<5%)"
    return "更慢" if rel > 0 else "更快"


def slope(fits, vname, aname):
    f = fits.get((vname, aname))
    return None if f is None else f[1]


def res_text(res):
    """私栈 / 寄存器数；没有报告（simd）时画横线。"""
    if res is None:
        return "stack=- regs=-"
    return f"stack={res[0]} regs={res[1]}"


def analyze(rows, last):
    """只用最后一遍（pass_idx == last）里 status == "ok" 的行。
    data[(mode, grid, W)][addr][variant][k] = ppmax_ns；
    res[(mode, grid, W, addr, variant)] = (最大私栈, 最大寄存器数)；spill[...] = 私栈字节数（> 0 即溢出）。"""
    data, res, spill = {}, {}, {}
    no_stack = 0
    for r in rows:
        if r.get("status") != "ok" or r.get("pass_idx") != last:
            continue
        if r["mode"] == "simt" and r.get("stack_bytes") is None:
            no_stack += 1                   # 没有私栈报告：溢出检查对这一行没有生效
        w = int(r["num_warps"]) if r["mode"] == "simt" else 0
        cell = (r["mode"], r["grid"], w, r["addr"], r["variant"])
        data.setdefault(cell[:3], {}).setdefault(r["addr"], {}).setdefault(r["variant"], {})[r["k"]] = r["ppmax_ns"]
        if r.get("stack_bytes") is not None:
            old = res.get(cell, (0, 0))
            res[cell] = (max(old[0], r["stack_bytes"]), max(old[1], r["used_regs"] or 0))
    for cell in spill:                 # 同一个编译产物只要有一行溢出，这个变体的所有 k 都不算
        data.get(cell[:3], {}).get(cell[3], {}).pop(cell[4], None)
    print(f"\n== S7 分析：只用第 {last + 1} 遍、status=ok 的行。window(k) = a + b·k，最小二乘，"
          f"只用 k >= 4 的点；单位 ns，取 ppmax_ns ==")
    if last == 0:
        print("   注意：只跑了 1 遍，这些数据是边编译边测出来的，按设计只能作参考。")
    if no_stack:
        print(f"   [WARN] 有 {no_stack} 行 simt 结果没有私栈报告（stack_bytes 为空），溢出检查对它们没有生效；"
              f"下结论前先确认 bishengir 的输出被解析到了。")
    print("   w/k：每个 k 的 window/k。b/ref：plain 行相对 xor，stride 行相对同名变体的 plain。")
    print("   b-b_nomem：扣掉循环自身开销之后，每次迭代的访存代价（含地址运算）。")
    for key in sorted(data):
        mode, g, w = key
        fits = {}
        for aname, variants in data[key].items():
            for vname, pts in variants.items():
                fits[(vname, aname)] = fit_line([(k, y) for k, y in pts.items() if k >= K_FIT_MIN])
        print(f"\n[{mode} grid={g}" + (f" W={w}]" if mode == "simt" else "]"))
        b_pure = slope(fits, "xor", "plain")
        b_nomem = slope(fits, "nomem", "plain")
        for aname, _ in ADDRS:
            for vname, _ in VARIANTS:
                cell = key + (aname, vname)
                name = vname + "/" + aname
                if vname not in data[key].get(aname, {}):
                    continue
                pts = data[key][aname][vname]
                wk = "  ".join(f"{k}:{pts[k] / k:.1f}" for k in sorted(pts))
                fit = fits[(vname, aname)]
                if fit is None:
                    print(f"  {name:<14s} {res_text(res.get(cell))}   （k >= 4 的点不足两个，拟合不了）  w/k: {wk}")
                    continue
                a, b, rmax = fit
                is_ref = aname == "plain" and vname == "xor"
                rel = None if is_ref else rel_diff(b, b_pure if aname == "plain" else slope(fits, vname, "plain"))
                rel_s = "     -" if rel is None else f"{rel * 100:+6.1f}%"
                net = None if b_nomem is None else b - b_nomem
                net_s = "-" if net is None else f"{net:.1f}"
                print(f"  {name:<14s} a={a:>10.1f} b={b:>9.1f} 最大残差={rmax:>8.1f}  {res_text(res.get(cell))}  "
                      f"b/ref={rel_s}  b-b_nomem={net_s}  {verdict(rel)}")
                print(f"  {'':<14s} w/k: {wk}")
        if b_nomem is None:
            print("  小结：nomem 没拟合出来，下界判不了")
        else:
            below = [v + "/" + a for (v, a), f in fits.items() if f is not None and f[1] < b_nomem * (1 - THRESH)]
            msg = ("所有变体的 b 都不低于 b_nomem（下界成立）" if not below
                   else "b 比 nomem 还低 5% 以上（下界不成立）：" + "、".join(below))
            print(f"  小结：b_nomem={b_nomem:.1f}，{msg}")


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="S7 循环：迭代次数、携带依赖、普通/grid-stride 寻址"))
    ap.add_argument("--modes", nargs="+", choices=["simd", "simt"], default=["simd", "simt"], help="要跑的模式")
    ap.add_argument("--num-warps", type=int, nargs="+", default=[4],
                    help="simt 的 num_warps 列表，不超过 32（E = 8*32*num_warps，I 恒为 8）；simd 不看这个参数")
    ap.add_argument("--grids", type=int, nargs="+", default=[1], help="grid≠1 时给 store、carry 加跑 stride 寻址")
    ap.add_argument("--k", type=int, nargs="+", default=None,
                    help="迭代次数列表；默认 1 2 4 8 16 32 64（--quick 为 1 4 16）")
    args = ap.parse_args()
    nws_all = sorted(set(args.num_warps))
    if min(nws_all) < 1 or max(nws_all) > 64 or any(w & (w - 1) for w in nws_all):
        ap.error("--num-warps 必须是 1~64 之间的 2 的幂（tl.arange 的长度必须是 2 的幂）")
    if min(args.grids) < 1:
        ap.error("--grids 必须都是正整数")
    ks = sorted(set(args.k)) if args.k else list(KS_QUICK if args.quick else KS_FULL)
    if min(ks) < 1:
        ap.error("--k 必须都是正整数")
    grids = sorted(set(args.grids))
    modes = list(dict.fromkeys(args.modes))
    # README 检查单第 5 条：num_warps ≤ 32 时 I 取到 8 才保证不溢出，更大的值不跑
    nws = [w for w in nws_all if w <= MAX_WARPS]
    if "simt" in modes and len(nws) != len(nws_all):
        for w in nws_all:
            if w > MAX_WARPS:
                print(f"  [SKIP] simt num_warps={w}：超过 {MAX_WARPS}（I=8 时不能保证不溢出），不跑", flush=True)
    if "simt" in modes and not nws:
        ap.error(f"simt 的 num_warps 全都超过了 {MAX_WARPS}")
    ctx = H.begin(args, EXP)
    n_pass = ctx["passes"]
    if args.dry_run and len(ks) > 1:
        ks = [max(ks)]
        print(f"  [dry-run] k 是运行时标量，换 k 不重新编译：每个变体只按 k={ks[0]} 编译一次", flush=True)

    # 取值网格：grid → mode → num_warps → 变体 → 寻址 → k
    configs = []
    for g in grids:
        for mode in modes:
            for nw in (nws if mode == "simt" else [4]):
                elems_i = SIMT_I if mode == "simt" else None
                e = SIMT_I * 32 * nw if mode == "simt" else SIMD_E
                for vname, vid in VARIANTS:
                    for aname, aid in addr_list(g, vname):
                        tag = f"{mode}/W{nw}/g{g}/{vname}/{aname}" if mode == "simt" else f"{mode}/g{g}/{vname}/{aname}"
                        for k in ks:
                            configs.append(dict(tag=tag, mode=mode, grid=g, nw=nw, e=e, i=elems_i,
                                                variant=vname, vid=vid, addr=aname, aid=aid, k=k))
    calib_grids = sorted({c["grid"] for c in configs if c["mode"] == "simt"})

    rows, rates = [], []
    for p in range(n_pass):           # 每一遍开头重新标频；第 1 遍边编译边测，之后各遍没有编译间隔
        rate_of = {g: calibrate(g, args, rates, p) for g in calib_grids}
        runners = {}
        for c in configs:
            key = (c["mode"], c["grid"], c["nw"])
            if key not in runners:
                rate = rate_of.get(c["grid"]) if c["mode"] == "simt" else None
                runners[key] = None
                if c["mode"] == "simt" and rate is None:
                    print(f"[FAIL] grid={c['grid']} 的 simt 变体：没有可用的 rate（标频失败），不运行", flush=True)
                else:
                    runners[key] = H.Runner(c["mode"], c["grid"], num_warps=c["nw"], n_launch=args.n_launch,
                                            warmup=args.warmup, residency=args.residency, rate=rate, exp=EXP)
            meta = dict(pass_idx=p, k=c["k"], variant=c["variant"], addr=c["addr"], elements=c["e"], bytes=4 * c["e"])
            if c["i"] is not None:
                meta["I"] = c["i"]
            if runners[key] is None:   # 标频失败：照记一行 error，让 JSONL 里看得出这个点没跑
                row = dict(status="error", error="没有可用的 rate（标频失败），未运行", tag=c["tag"],
                           mode=c["mode"], grid=c["grid"], num_warps=c["nw"])
                row.update(meta)
                rows.append(row)
                continue
            runners[key].run(s07_loop_kernel, make_args(c["grid"] * c["k"] * c["e"], c["grid"] * c["e"], c["k"]),
                             tag=c["tag"], constexpr={"E": c["e"], "VARIANT": c["vid"], "ADDR": c["aid"],
                                              "PIN": 1 if c["mode"] == "simt" else 0}, **meta)
        for run in runners.values():
            if run is not None:
                rows += run.rows

    if ctx["dry_run"]:
        return H.finish(ctx, rows, rates)
    analyze(H.best_rows(rows, n_pass), n_pass - 1)
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
