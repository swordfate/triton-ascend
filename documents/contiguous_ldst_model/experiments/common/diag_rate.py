"""诊断（上机）：这张卡现在的核钟走速是多少；同一时刻 simd 的窗口有没有被核频状态放大。

背景：2026-11-27 在 37 的卡 1 上，simd 的 256B load / store 窗口量到 3.4 / 2.7 微秒，
比卡 2 上大一个数量级，而且几乎是所有操作都多了一个与字节量无关的常数。
怀疑是核频状态（深闲低频）：窗口里的固定开销按核时钟周期计，核频低时在纳秒上被放大。
simt 的 CLOCK64 走速（rate）直接反映核钟；simd 用的是固定 1 GHz 的 SYS_CNT，看不到核频。

做法：
  1. simt 标频（R1 对 R128 轮数差分，profiler）：load、store 各一次，打印 rate_med。
  2. 同一进程里紧接着测 simd 的 256B load / store 窗口（SYS_CNT）。
  3. 再标一次频，看这期间核钟有没有变。

用法：python common/diag_rate.py [--rounds 3]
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
def rt_load(X, OUT, TIME, BLOCK: tl.constexpr):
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


@triton.jit
def rt_store(D, TIME, BLOCK: tl.constexpr):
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


def simd_window(fn, nbytes, n=10):
    run = H.Runner("simd", 1, n_launch=n, warmup=max(2, n // 2), residency="cold", exp="diag_rate")
    ne = nbytes // 4
    if fn is rt_load:
        mk = lambda tb, sl: (sl.get(ne, torch.float32), sl.get(ne, torch.float32), tb)
    else:
        mk = lambda tb, sl: (sl.get(ne, torch.float32), tb)
    r = run.run(fn, mk, "%s/%dB" % (fn.__name__, nbytes), constexpr={"BLOCK": ne}, op="load" if fn is rt_load else "store",
                bytes=nbytes)
    return r


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="core clock rate and simd window on this card, now"))
    ap.add_argument("--rounds", type=int, default=3, help="标频 → simd 窗口，重复几轮")
    args = ap.parse_args()
    ctx = H.begin(args, "diag_rate")
    rows, rates = [], []
    for rnd in range(args.rounds):
        for op in ("load", "store"):
            try:
                r = H.calibrate_rate(op, 1, num_warps=4, residency="cold")
            except Exception as e:  # noqa: BLE001
                print("[FAIL] calibrate_rate(%s): %s" % (op, H.err_text(e)), flush=True)
                continue
            r["round"] = rnd
            rates.append(r)
            print("第%d轮 simt 标频 %-5s：rate_med=%.0f tick/us（核钟约 %.2f GHz）  窗口/profiler=%.3f  R1=%.2fus R128=%.2fus"
                  % (rnd, op, r["rate_med"], r["rate_med"] / 1000.0, r["win_over_prof"], r["prof_1_us"], r["prof_R_us"]),
                  flush=True)
        for fn in (rt_load, rt_store):
            for nb in (256, 4096):
                r = simd_window(fn, nb)
                rows.append(r)
                if r.get("status") == "ok":
                    print("          simd %-5s %5dB：ppmax=%7.1f ns  逐 launch（排序）=%s"
                          % (r["op"], nb, r["ppmax_ns"], sorted(round(x) for x in r["ppmax_ticks_per_launch"])), flush=True)
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
