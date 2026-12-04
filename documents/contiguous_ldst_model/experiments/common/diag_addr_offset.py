"""诊断（上机，计时）：同一条 load / store 的窗口随地址偏移怎么变。

背景：2026-11-27 第 1 轮里，256B 的 load 在两个状态之间跳（约 225 与约 350 ns，同一变体的
10 次 launch 一致，不同变体不同），256B 的 store 按 launch 奇偶严格交替（约 95 与约 205 ns）。
共享模块取"冷"切片时每次前进一个字节量并按 512B 对齐，所以 256B 的切片起点是 0, 512, 1024, ...
——相邻两次 launch 的地址模 1KB 不同。这个探针直接控制地址，把"时间随地址怎么变"量出来。

做法：一个大池子（fp32，1GB），第 r 遍用第 r 个 4MB 区域，在区域内的偏移 o 处做一次 launch
（这一段数据之前没被碰过 → 冷；不做同址预热，预热在另一段上做）。所有偏移轮换着测，
时间漂移对各偏移的影响相同。每个偏移取各遍的中位数。
两种扫描：细（0 ~ 8KB，步长 128B）看小周期；粗（0 ~ 2MB，步长 32KB）看大周期。
分析：把各偏移的中位数按"模 m"分组，算组间方差占比 eta²；eta² 接近 1 的 m 就是周期。

用法：python common/diag_addr_offset.py [--modes simd simt] [--bytes 256 1024 4096] [--reps 7]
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

REGION_ELEMS = 4 * 1024 * 1024 // 4            # 每遍一个 4MB 区域
SWEEPS = {"fine": (0, 8192, 128), "coarse": (0, 2 * 1024 * 1024, 32 * 1024)}
MODS = (64, 128, 256, 512, 1024, 2048, 4096, 8192)


@triton.jit
def ad_load(X, OUT, TIME, BLOCK: tl.constexpr):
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
def ad_store(D, TIME, BLOCK: tl.constexpr):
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


def eta_sq(vals_by_offset, m):
    """按偏移模 m 分组后的组间方差占比：1 表示时间完全由"模 m"决定，0 表示无关。"""
    groups = {}
    for o, v in vals_by_offset.items():
        groups.setdefault(o % m, []).append(v)
    allv = [v for vs in groups.values() for v in vs]
    if len(allv) < 2:
        return float("nan")
    mean = sum(allv) / len(allv)
    tot = sum((v - mean) ** 2 for v in allv)
    if tot <= 0:
        return float("nan")
    between = sum(len(vs) * (sum(vs) / len(vs) - mean) ** 2 for vs in groups.values())
    return between / tot


def run_sweep(pool, fn, kw, nb, lo, hi, step, reps, first_region, scratch_out, tick_to_ns):
    """返回 {偏移字节: 各遍窗口(ns)的中位数}，以及每个 (遍, 偏移) 的原始值。

    第 r 遍用第 first_region + r 个 4MB 区域：每次扫描都换没用过的区域，保证是冷的
    （扫描之间不共用区域，否则前一次扫描读过的数据还在 L2 里）。"""
    ne = nb // 4
    tb = H.time_buffer(1)
    per = {}
    raw = []
    cexpr = {"BLOCK": ne}
    for r in range(reps):
        base = (first_region + r) * REGION_ELEMS
        for o in range(lo, hi, step):
            e = o // 4
            H.clear_time(tb)
            if fn is ad_load:
                fn[(1,)](pool[base + e:base + e + ne], scratch_out, tb, **cexpr, **kw)
            else:
                fn[(1,)](pool[base + e:base + e + ne], tb, **cexpr, **kw)
            torch.npu.synchronize()
            t = tb.cpu().tolist()
            if H.unwritten_slots(t, grid):
                raise RuntimeError("unwritten TIME slots")
            ns = tick_to_ns(H.read_time(t, 1)[0])
            per.setdefault(o, []).append(ns)
            raw.append((r, o, ns))
    return {o: statistics.median(v) for o, v in per.items()}, raw


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="does the window depend on the address offset"))
    ap.add_argument("--modes", nargs="+", choices=["simd", "simt"], default=["simd"])
    ap.add_argument("--bytes", type=int, nargs="+", default=[256, 1024, 4096])
    ap.add_argument("--reps", type=int, default=7, help="每个偏移测几遍（每遍换一个 4MB 区域，冷）")
    ap.add_argument("--ops", nargs="+", choices=["load", "store"], default=["load", "store"])
    args = ap.parse_args()
    ctx = H.begin(args, "diag_addr_offset")
    pool = H.get_pool(torch.float32)["t"]
    n_sweeps = len(args.modes) * len(args.bytes) * len(args.ops) * len(SWEEPS)
    n_regions = n_sweeps * args.reps + 1
    assert n_regions * REGION_ELEMS + 65536 // 4 <= pool.numel(), \
        "%d regions x 4MB exceed the 1GB pool; reduce --reps" % n_regions
    scratch = pool[n_regions * REGION_ELEMS:]               # 预热用的另一段数据（不参与扫描）
    scratch_out = torch.zeros(16384, dtype=torch.float32, device="npu")
    tb = H.time_buffer(1)
    rows = []
    region = 0
    for mode in args.modes:
        for nb in args.bytes:
            kw = H.launch_kwargs(mode, 1, 4)
            rate_med = None
            if mode == "simt":
                rate_med = H.calibrate_rate("load", 1, num_warps=4, residency="cold")["rate_med"]
                tick_to_ns = lambda t, r=rate_med: t / r * 1000.0
            else:
                tick_to_ns = lambda t: float(t)
            for op in args.ops:
                fn = ad_load if op == "load" else ad_store
                H.set_tag("%s/%s/%dB" % (mode, op, nb))
                for _ in range(args.warmup):            # 编译 + 预热都在 scratch 上做
                    H.clear_time(tb)
                    if fn is ad_load:
                        fn[(1,)](scratch[:nb // 4], scratch_out, tb, BLOCK=nb // 4, **kw)
                    else:
                        fn[(1,)](scratch[:nb // 4], tb, BLOCK=nb // 4, **kw)
                    torch.npu.synchronize()
                for sname, (lo, hi, step) in SWEEPS.items():
                    med, raw = run_sweep(pool, fn, kw, nb, lo, hi, step, args.reps, region, scratch_out, tick_to_ns)
                    region += args.reps
                    vals = list(med.values())
                    # eta² 只在"模 m 的每个余数类里至少有两个偏移"时有意义（m <= step * 个数/2），
                    # 否则每组一个点，组间占比恒等于 1。粗扫描（步长 32KB）在 8KB 以内没有这样的模数。
                    etas = {m: eta_sq(med, m) for m in MODS if m > step and m <= step * len(med) // 2}
                    best = max(etas, key=lambda m: etas[m]) if etas else None
                    print("\n[%s %s %dB %s] 偏移 %d~%dB 步长 %dB，%d 个偏移 × %d 遍：中位数 min=%.1f med=%.1f max=%.1f ns"
                          % (mode, op, nb, sname, lo, hi, step, len(med), args.reps, min(vals), statistics.median(vals), max(vals)),
                          flush=True)
                    if etas:
                        print("   eta²（按模 m 分组的组间方差占比，越接近 1 越由 模 m 决定）：" + "  ".join("%d:%.2f" % (m, etas[m]) for m in etas)
                              + "   → 最大：%d" % best, flush=True)
                    else:
                        print("   eta²：步长 %dB 大于 8KB，模 8KB 以内的分组不可比，不计算" % step, flush=True)
                    if sname == "fine":
                        by = {}
                        for o, v in med.items():
                            by.setdefault(o % 1024, []).append(v)
                        print("   按模 1KB 的均值：" + "  ".join("%d:%.0f" % (k, sum(v) / len(v)) for k, v in sorted(by.items())), flush=True)
                    else:
                        print("   各偏移的中位数：" + " ".join("%.0f" % med[o] for o in sorted(med)), flush=True)
                    rows.append(dict(status="ok", mode=mode, op=op, bytes=nb, sweep=sname,
                                     median_by_offset={str(o): v for o, v in med.items()},
                                     eta_sq={str(m): e for m, e in etas.items()}, best_mod=best if best else "", rate_med=rate_med if mode == "simt" else None))
                    print("   逐遍原始值（前 24 个）：" + " ".join("r%d@%d=%.0f" % x for x in raw[:24]), flush=True)
    return H.finish(ctx, rows, rates=[])


if __name__ == "__main__":
    sys.exit(main())
