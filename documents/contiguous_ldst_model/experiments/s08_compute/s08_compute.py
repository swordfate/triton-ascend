"""S8 计算与访存的叠加规则：循环体里的 load 和计算是相加（additive）还是重叠（overlap）。

三个 kernel 的循环骨架逐句相同：同一个 runtime 循环（k = 16，do_not_specialize）、
同一个逐元素累加器（循环里 acc += y；窗口之后归约一次存出去）。
**只有 y 的来源不同**：

| kernel       | y 的来源（唯一的差别）                         | 说明 |
|--------------|-----------------------------------------------|------|
| compute_only | y = chain(y0 + 0.001 * i, C)，y0 在窗口外读入  | 窗口里只有计算 |
| load_only    | y = tl.load(p)                                | 只读；只会以 C = 0 运行 |
| full         | y = chain(tl.load(p), C)                      | 读 + 算 |

    chain(y, C)：for _ in tl.static_range(C): y = y * (1.0 - y)    （非线性，折叠不掉）

2026-11-27 更正（上机后）：原来的写法有 两处会被编译器优化掉。(1) 计算链是系数为常量的线性递推，
compute_only 的输入又只由下标算出，simt 下整个被折叠（16 轮只要 48 ns），没有基准可比；
(2) 循环体里每轮一次 tl.sum，simt 下带 barrier，把各轮的 load 和计算串死，只能量出"相加"。
第 1、3、4 轮（chain_20261127_1016 / _1115 / _1250）里 S8 的数据因此不能用来下结论；
第 4 轮之后用修正后的脚本重跑。

C ∈ {0, 1, 4, 16, 64}（--quick：{0, 4, 16}），是 constexpr，每个 C 单独编译。
每次迭代一段连续的 E 个 fp32：simd 取 E=1024（4KB）；simt 取 E = 8*32*num_warps
（每线程 8 个元素；num_warps ≤ 32 时按构造不溢出，更大的 num_warps 不跑）。
grid 固定为 1。

**本实验故意没有 store**（窗口里多一条 store 就多出一个没被控制的访存），
所以结论只覆盖"load 与计算怎样叠加"，不含 store。

分析（只用最后一遍、status=ok、没有溢出的行，单位 ns，取 ppmax_ns）：对每个 C 把 T_full
与两个预测比
    可加：P_add = T_load_only + (T_compute_only[C] - T_compute_only[0])
    重叠：P_ovl = max(T_load_only, T_compute_only[C])
相对误差 err = (T_full - P) / T_full；|err| <= 5% 算吻合。两个预测相差不到 5% 的 C 记为
分不清。C = 0 时 full 与 load_only 是同一段代码，相对差必须 <= 5%（自检）。
stack_bytes > 0（寄存器溢出到私栈）但能跑的行照常参与判定，表里标出私栈大小；编不过或运行出错的行记成 error 行并跳过。

测量遍数（--passes，默认 2）：每一遍开头重新标频，所有变体带 pass_idx 再跑一遍；
结论只用最后一遍（没有编译间隔）。

用法：python s08_compute.py [--quick] [--modes simd simt] [--num-warps 1 4 16]
                            [--c 0 1 4 16 64] [--passes 2] [--dry-run]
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

EXP = "s08_compute"
CS_FULL = [0, 1, 4, 16, 64]
CS_QUICK = [0, 4, 16]
K_ITER = 16                              # 循环次数：运行时标量，每次都用 16 启动
GRID = 1
SIMD_E = 1024                            # simd：每次迭代 1024 个 fp32 = 4KB
SIMT_I = 8                               # simt：每线程 8 个元素（E = SIMT_I * 32 * num_warps）
MAX_WARPS = 32                           # simt：I = 8 时只有 num_warps ≤ 32 才保证不溢出（README 检查单第 5 条）
PROD_RATE_MIN = 1000.0                   # 生产档的核钟走速约 1600 tick/us；明显低于此说明卡在深闲频态
THRESH = 0.05


@triton.jit
def s08_chain(y, C: tl.constexpr):
    """计算链 f_C：C 步逐元素非线性递推 y = y * (1 - y)，每步一次减法、一次乘法，后一步依赖前一步。
    y 取值在 (0, 1) 里时结果也在 (0, 1) 里（向 0 收敛得很慢，不会掉进次正规数）。
    它不是 y 的线性函数，编译器折叠不掉。C 是 constexpr；C = 0 时原样返回。
    （2026-11-27 更正：原来是 y = y * (1 + 0.001 s) + 0.001 s，系数都是常量的线性递推，可以被折叠。）"""
    for _ in tl.static_range(C):
        y = y * (1.0 - y)
    return y


# 三个 kernel 的签名、语句顺序完全相同（pid → lane → 累加器清零 → barrier → t0 → 循环 → barrier
# → t1 → 归约一次 → 存 OUT → 存 TIME），只有循环体里给 y 赋值的那一行不同。
# 2026-11-27 更正：(1) 原来循环体里每轮做一次 tl.sum，simt 下它带 barrier，会把各轮的 load 和计算
# 串死，只能量出"相加"；现在循环里只做逐元素累加，归约放到窗口之后。(2) compute_only 的 y 原来只由
# 下标算出，simt 下被编译器整个折叠掉（16 轮只要 48 ns）；现在它的输入是窗口外读进来的运行时数据，
# 并且随轮次变化（否则整条链会被提到循环外面）。
@triton.jit(do_not_specialize=["k"])
def s08_compute_only(X, OUT, TIME, k, E: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, E)
    y0 = tl.load(X + lane)                     # 窗口外：计算的输入来自运行时数据
    acc = tl.zeros([E], dtype=tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    for i in range(k):
        acc += s08_chain(y0 + 0.001 * i, C)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + pid, tl.sum(acc, axis=0))   # 归约只做一次，在窗口之外
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit(do_not_specialize=["k"])
def s08_load_only(X, OUT, TIME, k, E: tl.constexpr, C: tl.constexpr):
    """只读。参数 C 只是为了与另外两个 kernel 的签名一致，函数体里不用；只会以 C = 0 运行。"""
    pid = tl.program_id(0)
    lane = tl.arange(0, E)
    acc = tl.zeros([E], dtype=tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    for i in range(k):
        p = X + (pid * k + i) * E + lane
        acc += tl.load(p)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + pid, tl.sum(acc, axis=0))   # 归约只做一次，在窗口之外
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit(do_not_specialize=["k"])
def s08_full(X, OUT, TIME, k, E: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, E)
    acc = tl.zeros([E], dtype=tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    for i in range(k):
        p = X + (pid * k + i) * E + lane
        acc += s08_chain(tl.load(p), C)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + pid, tl.sum(acc, axis=0))   # 归约只做一次，在窗口之外
    tl.store(TIME + pid * 16 + 1, t1)


# (名字, kernel, 是否每个 C 都跑)；load_only 只跑 C = 0
KERNELS = [("compute_only", s08_compute_only, True), ("load_only", s08_load_only, False),
           ("full", s08_full, True)]


def make_args(nx, nout):
    """X 取 nx 个元素，OUT 取 nout 个（每个程序存一个标量），最后是 trip count（恒为 16）。
    三个 kernel 拿到的是同样的参数：compute_only 不读 X，但照样取它的切片，切片顺序就一致了。"""
    def f(tb, sl):
        return (sl.get(nx, torch.float32), sl.get(nout, torch.float32), tb, K_ITER)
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


def res_text(res):
    """私栈 / 寄存器数；没有报告（simd）时画横线。"""
    if res is None:
        return "-                "
    return f"{res[0]}B/{res[1]}r".ljust(16)


def classify(full, p_add, p_ovl):
    """返回 (判定的文字, 投给谁："add" / "ovl" / None)。"""
    if abs(p_add - p_ovl) / full < THRESH:
        return "两种预测相差不到 5%，分不清", None
    ok_add, ok_ovl = abs(full - p_add) <= THRESH * full, abs(full - p_ovl) <= THRESH * full
    if ok_add and not ok_ovl:
        return "像可加", "add"
    if ok_ovl and not ok_add:
        return "像重叠", "ovl"
    if ok_add and ok_ovl:
        return "两种预测都落在 5% 内，分不清", None
    return "两种都偏 5% 以上", None


def analyze(rows, last, cs):
    """只用最后一遍（pass_idx == last）里 status == "ok" 的行。
    t[(mode, grid, W)][kind][C] = ppmax_ns；res[...] = (私栈, 寄存器数)；spill[...] = 私栈字节数（> 0 即溢出）。"""
    t, res, spill = {}, {}, {}
    no_stack = 0
    for r in rows:
        if r.get("status") != "ok" or r.get("pass_idx") != last:
            continue
        if r["mode"] == "simt" and r.get("stack_bytes") is None:
            no_stack += 1                   # 没有私栈报告：溢出检查对这一行没有生效
        w = int(r["num_warps"]) if r["mode"] == "simt" else 0
        key = (r["mode"], r["grid"], w)
        cell = key + (r["kind"], r["C"])          # 与下面的 key + (kind, C) 是同一种扁平的键
        t.setdefault(key, {}).setdefault(r["kind"], {})[r["C"]] = r["ppmax_ns"]
        if r.get("stack_bytes") is not None:
            res[cell] = (r["stack_bytes"], r["used_regs"])
    print(f"\n== S8 分析：只用第 {last + 1} 遍、status=ok 的行；单位 ns，取 ppmax_ns；循环 k={K_ITER} ==")
    if last == 0:
        print("   注意：只跑了 1 遍，这些数据是边编译边测出来的，按设计只能作参考。")
    if no_stack:
        print(f"   [WARN] 有 {no_stack} 行 simt 结果没有私栈报告（stack_bytes 为空），溢出检查对它们没有生效；"
              f"下结论前先确认 bishengir 的输出被解析到了。")
    print("   P_add = T_load + (T_comp - T_comp[C=0])；P_ovl = max(T_load, T_comp)；err = (T_full - P) / T_full")
    print("   私栈/寄存器一列是 full 这个 kernel 的（0B 表示没有溢出）。")
    for key in sorted(t):
        mode, g, w = key
        lo, co, fu = t[key].get("load_only", {}), t[key].get("compute_only", {}), t[key].get("full", {})
        print(f"\n[{mode} grid={g}" + (f" W={w}]" if mode == "simt" else "]"))
        want0 = [("full", 0), ("load_only", 0)]
        if 0 in fu and 0 in lo and lo[0] > 0:
            rel = (fu[0] - lo[0]) / lo[0]
            print(f"  自检 C=0：T_full={fu[0]:.1f}  T_load_only={lo[0]:.1f}  相对差 {rel * 100:+.1f}%  "
                  + ("通过（<=5%）" if abs(rel) <= THRESH else "未通过（>5%）：C=0 的 full 与 load_only 是同一段代码，本应相同"))
        else:
            print("  自检 C=0：full 或 load_only 在 C=0 缺数据或窗口不是正数，做不了")
        print(f"  {'C':>3s} {'T_full':>11s} {'T_load':>11s} {'T_comp':>11s} {'P_add':>11s} {'P_ovl':>11s} "
              f"{'err_add':>8s} {'err_ovl':>8s}  {'私栈/寄存器':<16s} 判定")
        n_add, n_ovl = 0, 0
        for C in cs:
            want = [("full", C), ("compute_only", C), ("compute_only", 0), ("load_only", 0)]
            if any(c not in t[key].get(k, {}) for k, c in want):
                print(f"  {C:>3d}   （这一行有变体失败或缺数据，见上面的 [FAIL] 行）")
                continue
            if fu[C] <= 0 or lo[0] <= 0:
                print(f"  {C:>3d}   窗口不是正数（T_full={fu[C]:.1f}，T_load={lo[0]:.1f}），这一行不参与判定")
                continue
            full, p_add, p_ovl = fu[C], lo[0] + (co[C] - co[0]), max(lo[0], co[C])
            label, vote = classify(full, p_add, p_ovl)
            if vote == "add":
                n_add += 1
            elif vote == "ovl":
                n_ovl += 1
            print(f"  {C:>3d} {full:>11.1f} {lo[0]:>11.1f} {co[C]:>11.1f} {p_add:>11.1f} {p_ovl:>11.1f} "
                  f"{(full - p_add) / full * 100:>+7.1f}% {(full - p_ovl) / full * 100:>+7.1f}%  "
                  f"{res_text(res.get(key + ('full', C)))}  {label}")
        if n_add > n_ovl:
            overall = f"看起来像可加（可加 {n_add} 个 C，重叠 {n_ovl} 个 C）"
        elif n_ovl > n_add:
            overall = f"看起来像重叠（可加 {n_add} 个 C，重叠 {n_ovl} 个 C）"
        else:
            overall = f"分不清（可加 {n_add} 个 C，重叠 {n_ovl} 个 C，其余分不清）"
        print(f"  结论：{mode}" + (f" W={w}" if mode == "simt" else "") + f" {overall}")


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="S8 计算与访存的叠加规则：可加还是重叠"))
    ap.add_argument("--modes", nargs="+", choices=["simd", "simt"], default=["simd", "simt"], help="要跑的模式")
    ap.add_argument("--num-warps", type=int, nargs="+", default=[4],
                    help="simt 的 num_warps 列表，不超过 32（E = 8*32*num_warps，I 恒为 8）；simd 不看这个参数")
    ap.add_argument("--c", type=int, nargs="+", default=None,
                    help="计算链长度列表；默认 0 1 4 16 64（--quick 为 0 4 16）。0 是基线，缺了会自动补上")
    args = ap.parse_args()
    nws_all = sorted(set(args.num_warps))
    if min(nws_all) < 1 or max(nws_all) > 64 or any(w & (w - 1) for w in nws_all):
        ap.error("--num-warps 必须是 1~64 之间的 2 的幂（tl.arange 的长度必须是 2 的幂）")
    cs = sorted(set(args.c)) if args.c else list(CS_QUICK if args.quick else CS_FULL)
    if min(cs) < 0:
        ap.error("--c 不能是负数")
    if 0 not in cs:                      # 可加预测要用 compute_only[C=0] 作基线
        cs = [0] + cs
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

    # 取值网格：mode → num_warps → kernel → C（grid 固定为 1）
    configs = []
    for mode in modes:
        for nw in (nws if mode == "simt" else [4]):
            elems_i = SIMT_I if mode == "simt" else None
            e = SIMT_I * 32 * nw if mode == "simt" else SIMD_E
            for kname, kfn, all_c in KERNELS:
                for C in (cs if all_c else [0]):
                    tag = f"{mode}/W{nw}/g{GRID}/{kname}/C{C}" if mode == "simt" else f"{mode}/g{GRID}/{kname}/C{C}"
                    configs.append(dict(tag=tag, mode=mode, nw=nw, e=e, i=elems_i, kname=kname, kfn=kfn, C=C))
    simt = "simt" in modes

    rows, rates = [], []
    for p in range(n_pass):           # 每一遍开头重新标频；第 1 遍边编译边测，之后各遍没有编译间隔
        rate = calibrate(GRID, args, rates, p) if simt else None
        runners = {}
        for c in configs:
            key = (c["mode"], c["nw"])
            if key not in runners:
                runners[key] = None
                if c["mode"] == "simt" and rate is None:
                    print("[FAIL] simt 变体：没有可用的 rate（标频失败），不运行", flush=True)
                else:
                    runners[key] = H.Runner(c["mode"], GRID, num_warps=c["nw"], n_launch=args.n_launch,
                                            warmup=args.warmup, residency=args.residency,
                                            rate=rate if c["mode"] == "simt" else None, exp=EXP)
            # kind 是这个 kernel 的名字；不能叫 kernel（会与 Runner.run 的同名参数撞车）
            meta = dict(pass_idx=p, C=c["C"], kind=c["kname"], k=K_ITER, elements=c["e"], bytes=4 * c["e"])
            if c["i"] is not None:
                meta["I"] = c["i"]
            if runners[key] is None:   # 标频失败：照记一行 error，让 JSONL 里看得出这个点没跑
                row = dict(status="error", error="没有可用的 rate（标频失败），未运行", tag=c["tag"],
                           mode=c["mode"], grid=GRID, num_warps=c["nw"])
                row.update(meta)
                rows.append(row)
                continue
            runners[key].run(c["kfn"], make_args(K_ITER * c["e"], GRID), tag=c["tag"],
                             constexpr={"E": c["e"], "C": c["C"]}, **meta)
        for run in runners.values():
            if run is not None:
                rows += run.rows

    if ctx["dry_run"]:
        return H.finish(ctx, rows, rates)
    analyze(H.best_rows(rows, n_pass), n_pass - 1, cs)
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
