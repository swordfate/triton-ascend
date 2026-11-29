"""S0-b 冷热：被测数据在不在 L2 里，对同一条 load / store 的窗口有多大影响。

真实算子里两种情况都有：流式读大张量（KV cache、长序列）不在 L2；上一个算子刚写出来的
激活、被所有程序反复读的权重多半在 L2。这个实验量出两者的差距，决定标定以哪个为准、
要不要补另一条曲线。

变体表（每个配置一对，只差数据驻留）：
| 变体 | 与对照的唯一差别 | 说明 |
|------|------------------|------|
| hot  | —                | 始终读写同一段数据；预热后必在 L2 |
| cold | 数据驻留          | 每次 launch 换一段新数据，在 1GB 池里轮换，必不在 L2 |

固定量：kernel、字节量、dtype（fp32）、grid、num_warps、launch 次数。

取值：
  simd ：字节 {1024, 4096, 16384, 65536, 131072}（--quick {4096, 65536}）
  simt ：W=4 时字节 {1024, 4096}；W=16 时字节 {4096, 16384}（保证每线程元素数 ≤ 8）
  grid ：默认 [1]，--grids 1 56

判读：cold/hot 的比值。接近 1 → 标定不需要区分冷热；明显大于 1 → 以 cold 为主曲线，
并评估是否需要给"小张量、刚被写过"的场景补一条 hot 曲线。

用法：python s00_residency.py [--grids 1 56] [--quick]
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


@triton.jit
def s00b_load(X, OUT, TIME, BLOCK: tl.constexpr):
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
def s00b_store(D, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = (offs + 1).to(tl.float32)    # 要写的值在第一个 barrier 之前算好
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    tl.store(D + offs, v)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


SIMD_BYTES = [1024, 4096, 16384, 65536, 131072]
SIMD_QUICK = [4096, 65536]
SIMT_SETTINGS = [(4, [1024, 4096]), (16, [4096, 16384])]


def run_pair(rows, mode, grid, num_warps, nbytes, op, rate, args):
    ne = nbytes // 4
    n = grid * ne
    out = {}
    for res in ("hot", "cold"):
        r = H.Runner(mode, grid, num_warps=num_warps, n_launch=args.n_launch, residency=res,
                     rate=rate, exp="s00_residency")
        if op == "load":
            r.run(s00b_load, lambda tb, sl: (sl.get(n, torch.float32), sl.get(n, torch.float32), tb),
                  tag=f"{mode}/W{num_warps}/{op}/{nbytes}B/{res}", constexpr={"BLOCK": ne},
                  op=op, bytes=nbytes, residency=res, num_warps=num_warps)
        else:
            r.run(s00b_store, lambda tb, sl: (sl.get(n, torch.float32), tb),
                  tag=f"{mode}/W{num_warps}/{op}/{nbytes}B/{res}", constexpr={"BLOCK": ne},
                  op=op, bytes=nbytes, residency=res, num_warps=num_warps)
        rows += r.rows
        out[res] = r.rows[-1]
    return out


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="S0-b 冷热"))
    ap.add_argument("--grids", type=int, nargs="+", default=[1])
    args = ap.parse_args()
    ctx = H.begin(args, "s00_residency")
    rows, rates, pairs = [], [], []

    for g in args.grids:
        for nbytes in (SIMD_QUICK if args.quick else SIMD_BYTES):
            for op in ("load", "store"):
                pairs.append(("simd", 0, nbytes, op, g, run_pair(rows, "simd", g, 4, nbytes, op, None, args)))

        rate = H.calibrate_rate("load", g, num_warps=4, residency="cold")
        rates.append(rate)
        rates.append(H.calibrate_rate("store", g, num_warps=4, residency="cold"))
        settings = [(4, [4096])] if args.quick else SIMT_SETTINGS
        for w, sizes in settings:
            for nbytes in sizes:
                for op in ("load", "store"):
                    pairs.append(("simt", w, nbytes, op, g, run_pair(rows, "simt", g, w, nbytes, op, rate, args)))

    if ctx["dry_run"]:
        return H.finish(ctx, rows, rates)

    print("\n== cold / hot（ppmax ns）==")
    print(f"{'mode':5s} {'W':>3s} {'op':6s} {'bytes':>7s} {'grid':>5s} {'hot':>11s} {'cold':>11s} {'cold/hot':>9s}")
    for mode, w, nbytes, op, g, d in pairs:
        a, b = d["hot"], d["cold"]
        if a.get("status") != "ok" or b.get("status") != "ok":
            print(f"{mode:5s} {w:>3d} {op:6s} {nbytes:>7d} {g:>5d}   （有变体失败，见上面的 [FAIL] 行）")
            continue
        print(f"{mode:5s} {w:>3d} {op:6s} {nbytes:>7d} {g:>5d} {a['ppmax_ns']:>11.1f} {b['ppmax_ns']:>11.1f} "
              f"{b['ppmax_ns'] / a['ppmax_ns']:>9.2f}")
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
