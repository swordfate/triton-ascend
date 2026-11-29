"""诊断（不计时、不出结论）：多程序 launch 之后，TIME 槽是不是每个程序都写到了；读数长什么样。

背景：2026-11-27 在 37 上，S4 的 grid=56 标频、S5 的所有 simt grid>1 变体都报
"did not write TIME"。原因是共享模块曾用 min(t) < 0 判断"没写"，而 CLOCK64 的读数
高位因核而异，有的核读成 int64 是负数。kernel 其实都写了。
这里把启动参数的几种写法并排列出来，按哨兵判断哪些程序写了，并打印读数的范围。

用法：python common/diag_launch.py [--device N] [--grids 1 2 4 56]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
import ldst_common as H  # noqa: E402
from ldst_common import clk  # noqa: E402


@triton.jit
def dg_pid(TIME, BLOCK: tl.constexpr):
    """不读钟：每个程序把自己的 program_id 写进自己的两个槽。"""
    pid = tl.program_id(0)
    tl.store(TIME + pid * 2, pid.to(tl.int64))
    tl.store(TIME + pid * 2 + 1, (pid * 10).to(tl.int64))


@triton.jit
def dg_load(X, OUT, TIME, BLOCK: tl.constexpr):
    """读钟 + 一条 load（与各实验的 load 骨架相同）。"""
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


def options(g):
    """(名字, launch 用的 grid 元组, kernel 关键字)。前三种是 simt。"""
    simt = {"compile_mode": "simt_only", "num_warps": 4}
    hint = {"logical_program_count_hint": g, "physical_vector_core_count_hint": H.NUM_VECTOR_CORES}
    return [
        ("simt hint grid=(g)", (g,), dict(simt, **hint)),
        ("simt hint grid=(1)", (1,), dict(simt, **hint)),
        ("simt nohint grid=(g)", (g,), dict(simt)),
        ("simd grid=(g)", (g,), {"compile_mode": "simd"}),
    ]


def show(t, g):
    """每程序一格：写到了显示程序号，仍是哨兵显示 U。"""
    miss = set(H.unwritten_slots(t))
    s = "".join("U" if (2 * p in miss or 2 * p + 1 in miss) else str(p) for p in range(g))
    n_u = s.count("U")
    return "%d/%d written%s" % (g - n_u, g, "" if n_u == 0 else "  unwritten programs: " + s)


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="diagnose multi-program simt launches"))
    ap.add_argument("--grids", type=int, nargs="+", default=[1, 2, 4, 56])
    args = ap.parse_args()
    ctx = H.begin(args, "diag_launch")
    blk = 256
    for g in args.grids:
        x = torch.ones(g * blk, dtype=torch.float32, device="npu")
        o = torch.zeros(g * blk, dtype=torch.float32, device="npu")
        time_buf = H.time_buffer(g)
        for fn, extra in ((dg_pid, ()), (dg_load, (x, o))):
            for rep in range(3):
                for name, lgrid, kw in options(g):
                    H.set_tag("%s|%s" % (fn.__name__, name))
                    try:
                        H.clear_time(time_buf)
                        fn[lgrid](*extra, time_buf, BLOCK=blk, **kw)
                        torch.npu.synchronize()
                        t = time_buf.cpu().tolist()
                        print("grid=%-2d %-9s %-22s -> %s" % (g, fn.__name__, name, show(t, g)), flush=True)
                        if fn is dg_load and rep == 0:
                            # 读数的样子：按 int64 读的最大/最小值、负数的个数、各程序窗口 ticks 的范围
                            win = [t[2 * p + 1] - t[2 * p] for p in range(g)
                                   if 2 * p not in H.unwritten_slots(t) and 2 * p + 1 not in H.unwritten_slots(t)]
                            print("      读数 max=%d min=%d 负数 %d 个；窗口 ticks min=%s max=%s"
                                  % (max(t), min(t), sum(1 for v in t if v < 0),
                                     min(win) if win else None, max(win) if win else None), flush=True)
                    except Exception as e:  # noqa: BLE001
                        print("grid=%-2d %-9s %-22s -> EXC %s: %s"
                              % (g, fn.__name__, name, type(e).__name__, H.err_text(e)[:300]), flush=True)
    print("\n== compile records（去重后每次编译一行）==")
    seen = set()
    for c in H._STATE["compiles"]:
        key = (c["tag"], c["pure_simt"], c["patched"], c["auto_blockify_loop"], c["super_block_factor"])
        if key in seen:
            continue
        seen.add(key)
        print("  %-34s pure_simt=%s patched=%d auto_blockify_loop=%s super_block_factor=%r"
              % (c["tag"], c["pure_simt"], c["patched"], c["auto_blockify_loop"], c["super_block_factor"]), flush=True)
    return H.finish(ctx, rows=[], rates=[])


if __name__ == "__main__":
    sys.exit(main())
