"""诊断（上机，计时）：窗口里的 load 会不会被编译器提到读钟之前——用数据依赖把它钉死来对照。

背景：2026-11-27 第 3 轮 S6 里，simt 的"2 条 load + 1 条 store"窗口（269 ns）比单条 load（476 ns）
还短。TTIR 里 load 在两个 barrier 之间，所以如果 load 真的提前发出了，是后端排的。
这里给 load 的地址加一个对 t0 的依赖：addr = X + offs + (t0 & 1) * n，n 是运行时标量（宿主传 0，
do_not_specialize，编译器不知道它是 0）。这样 load 不可能早于读钟发出。加与不加依赖的窗口：

    两者相同      → 原来 load 就在 t0 之后发出，S6 的现象另有原因
    加依赖后变长  → 原来有 load 被提前发出，窗口被截短了

simd 下读钟是带 ~{memory} 的内联汇编，访存本来就挪不过去，作为对照。

用法：python common/diag_load_order.py [--modes simt simd] [--bytes 1024 4096] [--n-launch 20]
"""
import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
import ldst_common as H  # noqa: E402
from ldst_common import clk  # noqa: E402


@triton.jit(do_not_specialize=["n"])
def ld_plain(X, OUT, TIME, n, BLOCK: tl.constexpr, PIN: tl.constexpr):
    """一条 load。PIN=1 时地址依赖 t0。"""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.debug_barrier()
    t0 = clk()
    if PIN:
        x = tl.load(X + offs + (t0 & 1).to(tl.int32) * (n * 16))
    else:
        x = tl.load(X + offs)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)
    tl.store(TIME + pid * 2, t0)
    tl.store(TIME + pid * 2 + 1, t1)


@triton.jit
def ld_chain(IDX, X, OUT, TIME, BLOCK: tl.constexpr):
    """两条串行的 load：先读 1 个元素当下标，再按它读整块。窗口若完整，应约为 2 次访存延迟。"""
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    tl.debug_barrier()
    t0 = clk()
    i = tl.load(IDX + pid)
    x = tl.load(X + i * BLOCK + lane)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + lane, x)
    tl.store(TIME + pid * 2, t0)
    tl.store(TIME + pid * 2 + 1, t1)


@triton.jit(do_not_specialize=["n"])
def multi(X0, X1, Y0, OUT, TIME, n, BLOCK: tl.constexpr, NL: tl.constexpr, NS: tl.constexpr, PIN: tl.constexpr):
    """与 S6 同构：窗口内 NL 条 load 累加，再 NS 条（0 或 1）store；窗口后 sink。PIN=1 时 load 地址依赖 t0。"""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    s = tl.zeros([BLOCK], dtype=tl.float32)
    tl.debug_barrier()
    t0 = clk()
    if PIN:
        p0 = (t0 & 1).to(tl.int32) * (n * 16)
    else:
        p0 = 0
    if NL >= 1:
        s += tl.load(X0 + offs + p0)
    if NL >= 2:
        s += tl.load(X1 + offs + p0)
    if NS >= 1:
        tl.store(Y0 + offs, s + 0.5)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, s)
    tl.store(TIME + pid * 2, t0)
    tl.store(TIME + pid * 2 + 1, t1)


@triton.jit(do_not_specialize=["n"])
def ld_t0first(X, OUT, TIME, n, BLOCK: tl.constexpr):
    """一条 load；读完 t0 立刻存进 TIME（拟采用的修法），地址不再依赖 t0。"""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 2, t0)
    x = tl.load(X + offs)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)
    tl.store(TIME + pid * 2 + 1, t1)


@triton.jit(do_not_specialize=["n"])
def multi_t0first(X0, X1, Y0, OUT, TIME, n, BLOCK: tl.constexpr, NL: tl.constexpr, NS: tl.constexpr, PIN: tl.constexpr):
    """与 S6 同构，但读完 t0 立刻存进 TIME。PIN=1 时地址另外依赖 t0（两种办法叠加，作对照）。"""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    s = tl.zeros([BLOCK], dtype=tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 2, t0)
    if PIN:
        p0 = (t0 & 1).to(tl.int32) * (n * 16)
    else:
        p0 = 0
    if NL >= 1:
        s += tl.load(X0 + offs + p0)
    if NL >= 2:
        s += tl.load(X1 + offs + p0)
    if NS >= 1:
        tl.store(Y0 + offs + p0, s + 0.5)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, s)
    tl.store(TIME + pid * 2 + 1, t1)


def measure(fn, make_args, cexpr, kw, grid, n, warm, rate_med=None, residency="cold"):
    tb = H.time_buffer(grid)
    per = []
    for i in range(warm + n):
        H.clear_time(tb)
        ret = fn[(grid,)](*make_args(tb, H.Slicer(residency)), **cexpr, **kw)
        torch.npu.synchronize()
        t = tb.cpu().tolist()
        if H.unwritten_slots(t, grid):
            raise RuntimeError("unwritten TIME slots")
        if i >= warm:
            per.append(max(t[2 * p + 1] - t[2 * p] for p in range(grid)))
    f = (1000.0 / rate_med) if rate_med else 1.0
    s = sorted(x * f for x in per)
    return statistics.median(s), s[0], s[-1]


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="are loads issued before the clock read?"))
    ap.add_argument("--modes", nargs="+", choices=["simd", "simt"], default=["simt", "simd"])
    ap.add_argument("--bytes", type=int, nargs="+", default=[1024, 4096])
    args = ap.parse_args()
    ctx = H.begin(args, "diag_load_order")
    idx = torch.zeros(16, dtype=torch.int32, device="npu")
    grid = 1
    rows = []
    for mode in args.modes:
        for nb in args.bytes:
            ne = nb // 4
            kw = H.launch_kwargs(mode, grid, 4)
            rate_med = None
            if mode == "simt":
                rate_med = H.calibrate_rate("load", grid, num_warps=4, residency="cold")["rate_med"]
            mk = lambda tb, sl: (sl.get(grid * ne, torch.float32), sl.get(grid * ne, torch.float32), tb, 0)
            mk3 = lambda tb, sl: (sl.get(grid * ne, torch.float32), sl.get(grid * ne, torch.float32),
                                  sl.get(grid * ne, torch.float32), sl.get(grid * ne, torch.float32), tb, 0)
            mkc = lambda tb, sl: (idx, sl.get(grid * ne, torch.float32), sl.get(grid * ne, torch.float32), tb)
            cases = [
                ("load/plain", ld_plain, mk, {"BLOCK": ne, "PIN": 0}),
                ("load/pinned-to-t0", ld_plain, mk, {"BLOCK": ne, "PIN": 1}),
                ("load/t0-stored-first", ld_t0first, mk, {"BLOCK": ne}),
                ("load/chain(idx->block)", ld_chain, mkc, {"BLOCK": ne}),
            ]
            for nl, ns in ((1, 0), (2, 0), (0, 1), (1, 1), (2, 1)):
                cases.append(("multi_L%dS%d/plain" % (nl, ns), multi, mk3, {"BLOCK": ne, "NL": nl, "NS": ns, "PIN": 0}))
                cases.append(("multi_L%dS%d/pinned" % (nl, ns), multi, mk3, {"BLOCK": ne, "NL": nl, "NS": ns, "PIN": 1}))
                cases.append(("multi_L%dS%d/t0-stored-first" % (nl, ns), multi_t0first, mk3,
                              {"BLOCK": ne, "NL": nl, "NS": ns, "PIN": 0}))
                cases.append(("multi_L%dS%d/t0first+pinned" % (nl, ns), multi_t0first, mk3,
                              {"BLOCK": ne, "NL": nl, "NS": ns, "PIN": 1}))
            print("\n== %s %dB（每程序；ns；冷：中位 [最小, 最大]；热：中位）==" % (mode, nb), flush=True)
            for name, fn, mk_args, cexpr in cases:
                H.set_tag("%s/%dB/%s" % (mode, nb, name))
                med, lo, hi = measure(fn, mk_args, cexpr, kw, grid, args.n_launch, args.warmup, rate_med, "cold")
                # 热数据对照：同一段数据反复读（L2 命中）。加依赖的 kernel 如果热的时候不比不加依赖的慢，
                # 说明它的访存指令没有退化；那么冷数据下的差别只能来自 load 的发出时机。
                med_h = measure(fn, mk_args, cexpr, kw, grid, max(5, args.n_launch // 2), args.warmup, rate_med, "hot")[0]
                rows.append(dict(status="ok", mode=mode, bytes=nb, name=name, med_ns=med, min_ns=lo, max_ns=hi,
                                 hot_med_ns=med_h, rate_med=rate_med, num_warps=4))
                print("   %-26s %9.1f  [%7.1f, %7.1f]   热 %9.1f" % (name, med, lo, hi, med_h), flush=True)
    return H.finish(ctx, rows, rates=[])


if __name__ == "__main__":
    sys.exit(main())
