"""诊断（上机，计时）：simt 下 fp16 与 bf16 的 load 时间差 28%，是 dtype 造成的，还是数据所在的地址造成的？

背景：2026-11-27 第 4 轮 S3 里，simt 的 16KB load（num_warps=16、每线程 16 个元素）fp16 是 843 ns、
bf16 是 1164 ns，两轮五遍都如此。但 --save-temps 导出的最后一层 IR 里，两者的 load 指令形状
完全一样（每线程 4 条 8 字节的向量 load）。共享模块给每种 dtype 各开一个 1GB 的数据池，
fp16 和 bf16 的数据在不同地址上。

设计（2 × 2）：dtype {fp16, bf16} × 数据池 {fp16 的池, bf16 的池}。同一个池里的同一个切片，
既按 fp16 读、也按 bf16 读（view）。
    同址时 fp16 = bf16        → 差别来自地址（池），不是 dtype
    同址时 bf16 仍然更慢      → 是 dtype 造成的
四种组合轮换着测（每轮每个组合 1 次 launch，共 3 轮以上），取各组合的中位数；用 int32 的哨兵槽。
simt，grid=1，冷数据（每次 launch 换一段）。

用法：python common/diag_dtype_pool.py [--bytes 4096 16384] [--num-warps 8 16] [--rounds 12]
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
def dp_load(X, OUT, TIME, BLOCK: tl.constexpr):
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


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="fp16 vs bf16 load: dtype or address?"))
    ap.add_argument("--bytes", type=int, nargs="+", default=[4096, 16384])
    ap.add_argument("--num-warps", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--rounds", type=int, default=12, help="每种组合测几次（各组合轮换）")
    args = ap.parse_args()
    ctx = H.begin(args, "diag_dtype_pool")
    pool16 = H.get_pool(torch.float16)["t"]
    poolbf = H.get_pool(torch.bfloat16)["t"]
    grid = 1
    tb = H.time_buffer(grid)
    rows = []
    for w in args.num_warps:
        rate = H.calibrate_rate("load", grid, num_warps=w, residency="cold")["rate_med"]
        kw = H.launch_kwargs("simt", grid, w)
        for nb in args.bytes:
            ne = nb // 2                       # 每段 fp16 / bf16 的元素数
            out16 = torch.empty(ne, dtype=torch.float16, device="npu")
            outbf = torch.empty(ne, dtype=torch.bfloat16, device="npu")
            # (dtype 名, 池名, 取切片的 Slicer, 输出缓冲)；编译 + 预热各 3 次
            combos = [("fp16", "pool_fp16", H.Slicer("cold"), out16), ("bf16", "pool_fp16", H.Slicer("cold"), outbf),
                      ("fp16", "pool_bf16", H.Slicer("cold"), out16), ("bf16", "pool_bf16", H.Slicer("cold"), outbf)]
            # 同一个池里的两个 dtype 必须读到同一段：给它们共用一个游标，每次 launch 两个 dtype 读同一个切片
            # 实现：按池分成两组，组内每次先取一段，再分别 view 成两种 dtype
            groups = {}
            for dt, pool_name, _, out in combos:
                groups.setdefault(pool_name, []).append((dt, out))
            per = {c[:2]: [] for c in combos}
            for rnd in range(args.rounds + 3):
                for pool_name, members in groups.items():
                    pool = pool16 if pool_name == "pool_fp16" else poolbf
                    sl = H.Slicer("cold")
                    x = sl.get(ne, torch.float16 if pool_name == "pool_fp16" else torch.bfloat16)
                    for dt, out in members:
                        xv = x.view(torch.float16) if dt == "fp16" else x.view(torch.bfloat16)
                        H.set_tag("%s/%s" % (dt, pool_name))
                        H.clear_time(tb)
                        dp_load[(grid,)](xv, out, tb, BLOCK=ne, **kw)
                        torch.npu.synchronize()
                        t = tb.cpu().tolist()
                        if H.unwritten_slots(t, grid):
                            raise RuntimeError("unwritten TIME slots")
                        if rnd >= 3:
                            per[(dt, pool_name)].append((t[1] - t[0]) / rate * 1000.0)
            print("\n[fp16/bf16 simt load，每程序 %dB，num_warps=%d；各组合 %d 次的中位数，ns]" % (nb, w, args.rounds), flush=True)
            for dt, pool_name, _sl, _out in combos:
                v = per[(dt, pool_name)]
                med = statistics.median(v)
                rows.append(dict(status="ok", dtype=dt, pool=pool_name, bytes=nb, num_warps=w, med_ns=med,
                                 min_ns=min(v), max_ns=max(v), n=len(v), rate_med=rate))
                print("   %-5s 读 %-10s  中位 %7.1f   [最小 %7.1f，最大 %7.1f]" % (dt, pool_name, med, min(v), max(v)), flush=True)
            a = statistics.median(per[("fp16", "pool_fp16")])
            b = statistics.median(per[("bf16", "pool_fp16")])
            c = statistics.median(per[("fp16", "pool_bf16")])
            d = statistics.median(per[("bf16", "pool_bf16")])
            print("   同一段内存：fp16/bf16 = %.3f（fp16 池）、%.3f（bf16 池）；同一个 dtype 换池：fp16 %.3f、bf16 %.3f"
                  % (a / b, c / d, a / c, b / d), flush=True)
    return H.finish(ctx, rows, rates=[])


if __name__ == "__main__":
    sys.exit(main())
