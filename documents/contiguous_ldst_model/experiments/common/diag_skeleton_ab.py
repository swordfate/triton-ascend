"""诊断（上机，计时）：旧的 store / 动态 mask 骨架对新的，量化"归约落在计时窗口里"这个假象有多大。

背景：2026-11-27 之前，凡是窗口里要用的操作数由运行时量算出来的变体，读钟写成
t0 = clk() + anchor(x)（anchor 对整个张量做归约）。TTIR 显示编译出来是先读钟、后归约，
归约整个落在窗口里；而且整数 dtype 下这个归约被折叠掉，只有 fp32/fp16/bf16 受影响。
这里把旧写法（原样保留，见 old_anchor）和新写法（操作数在第一个 barrier 之前算好，t0 = clk()）
在同一个进程里交错测量。结论只是"两种骨架差多少"，不是 load/store 本身的标定值。

每个变体都打印它的 TTIR 里两个 barrier 之间的操作（window），旧写法的应当能看到 tt.reduce。

用法：python common/diag_skeleton_ab.py [--modes simd simt] [--bytes 1024 4096 16384 65536]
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


@triton.jit
def old_anchor(x):
    """旧共享模块里的 anchor()，原样抄录，只为对照。"""
    if x.dtype == tl.int1:
        s = tl.max(x.to(tl.int32), axis=0)
    else:
        s = tl.max(x, axis=0)
    return (s.to(tl.float32) == -1.0e30).to(tl.int64)


@triton.jit
def st_old(D, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = (offs + 1).to(tl.float32)
    tl.debug_barrier()
    t0 = clk() + old_anchor(v)
    tl.store(D + offs, v)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 2, t0)
    tl.store(TIME + pid * 2 + 1, t1)


@triton.jit
def st_new(D, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = (offs + 1).to(tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(D + offs, v)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 2, t0)
    tl.store(TIME + pid * 2 + 1, t1)


@triton.jit(do_not_specialize=["cut"])
def ld_old(X, OUT, TIME, cut, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs_local = tl.arange(0, BLOCK)
    offs = pid * BLOCK + offs_local
    m = offs_local < cut
    tl.debug_barrier()
    t0 = clk() + old_anchor(m)
    x = tl.load(X + offs, mask=m)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)
    tl.store(TIME + pid * 2, t0)
    tl.store(TIME + pid * 2 + 1, t1)


@triton.jit(do_not_specialize=["cut"])
def ld_new(X, OUT, TIME, cut, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs_local = tl.arange(0, BLOCK)
    offs = pid * BLOCK + offs_local
    m = offs_local < cut
    tl.debug_barrier()
    t0 = clk()
    x = tl.load(X + offs, mask=m)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)
    tl.store(TIME + pid * 2, t0)
    tl.store(TIME + pid * 2 + 1, t1)


@triton.jit
def ld_none(X, OUT, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.debug_barrier()
    t0 = clk()
    x = tl.load(X + offs)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)
    tl.store(TIME + pid * 2, t0)
    tl.store(TIME + pid * 2 + 1, t1)


def warps_for(nb):
    """simt 的 num_warps：让每线程元素数 I = nb/4/(32*W) 不超过 8。"""
    return 4 if nb <= 4096 else 16


def measure(fn, make_args, cexpr, kw, grid, n, warm, rate_med=None):
    """和 Runner.run 相同的测量循环（新旧写法走同一个循环），返回 (ppmax ns, 窗口内的操作)。"""
    tb = H.time_buffer(grid)
    per, wops = [], None
    for i in range(warm + n):
        H.clear_time(tb)
        ret = fn[(grid,)](*make_args(tb, H.Slicer("cold")), **cexpr, **kw)
        torch.npu.synchronize()
        t = tb.cpu().tolist()
        miss = H.unwritten_slots(t, grid)
        if miss:
            raise RuntimeError("unwritten TIME slots %s" % miss[:8])
        if i == 0:
            wops = H.window_ops(H._as_text(ret.asm.get("ttir")))[0]
        if i >= warm:
            per.append(H.read_time(t, grid))
    med = [statistics.median(c) for c in zip(*per)]
    ticks = max(med)
    per_launch = sorted(max(x) for x in per)
    return (ticks / rate_med * 1000.0 if rate_med else float(ticks)), wops, \
        [round(x / rate_med * 1000.0 if rate_med else x) for x in per_launch]


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="A/B: old anchor skeleton vs new skeleton"))
    ap.add_argument("--modes", nargs="+", choices=["simd", "simt"], default=["simd", "simt"])
    ap.add_argument("--bytes", type=int, nargs="+", default=[1024, 4096, 16384, 65536])
    args = ap.parse_args()
    ctx = H.begin(args, "diag_skeleton_ab")
    grid = 1
    rows = []
    for mode in args.modes:
        rate_med = None
        done_w = None
        for nb in args.bytes:
            if mode == "simt" and nb > 16384:
                continue                                    # 再大就超出 I <= 8（W=16）的范围
            ne = nb // 4
            if mode == "simt":
                w = warps_for(nb)
                if w != done_w:
                    rate_med = H.calibrate_rate("load", grid, num_warps=w, residency="cold")["rate_med"]
                    done_w = w
                kw = H.launch_kwargs("simt", grid, w)
            else:
                kw = H.launch_kwargs("simd", grid)
            mk_st = lambda tb, sl: (sl.get(grid * ne, torch.float32), tb)
            mk_ld = lambda tb, sl: (sl.get(grid * ne, torch.float32), sl.get(grid * ne, torch.float32), tb)
            mk_ldm = lambda tb, sl: (sl.get(grid * ne, torch.float32), sl.get(grid * ne, torch.float32), tb, ne)
            cands = [
                ("store/old(anchor)", st_old, mk_st, {"BLOCK": ne}),
                ("store/new", st_new, mk_st, {"BLOCK": ne}),
                ("load/none", ld_none, mk_ld, {"BLOCK": ne}),
                ("load/dyn-mask/old(anchor)", ld_old, mk_ldm, {"BLOCK": ne}),
                ("load/dyn-mask/new", ld_new, mk_ldm, {"BLOCK": ne}),
            ]
            for name, fn, mk, cexpr in cands:
                H.set_tag("%s/%s/%dB" % (mode, name, nb))
                ns, wops, per_launch = measure(fn, mk, cexpr, kw, grid, args.n_launch, args.warmup, rate_med)
                rows.append(dict(status="ok", mode=mode, name=name, bytes=nb, ppmax_ns=ns, window_ops=wops,
                                 ppmax_ns_per_launch=per_launch, num_warps=kw.get("num_warps", 0), rate_med=rate_med))
                print("%-4s %6dB W=%-2d %-26s ppmax=%9.1f ns  window=%s"
                      % (mode, nb, kw.get("num_warps", 0), name, ns, ",".join(wops or [])), flush=True)
                print("       逐 launch（从小到大）：%s" % per_launch, flush=True)
    return H.finish(ctx, rows, rates=[])


if __name__ == "__main__":
    sys.exit(main())
