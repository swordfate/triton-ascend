"""诊断（上机，计时）：冷读 / 冷写的时间有多少取决于"数据在内存的什么地方"。

背景：2026-11-27 第 1 轮里，256B 的 load 在两个状态之间跳（约 230 与约 350 ns）：同一变体的
10 次 launch 一致，不同变体不同，两遍之间翻转；粗略的地址扫描（每 32KB 取一个点）里冷读的
时间在 250~1100 ns 之间起伏。那次扫描每一遍用的是不同的区域，分不清时间是"地址的属性"
还是"当时状态的属性"。

做法：在 1GB 的池子里等距取 64 个区域（相隔 16MB）。每一遍按固定顺序测遍所有区域；
第 r 遍在每个区域里用第 r 个 4KB 页（之前没碰过 → 冷）。同一遍里时间漂移对所有区域相同。
每个格子（区域 × 遍）一次 launch。之后做两因素方差分解：区域间、遍间、残差各占多少。
   区域间占比高 → 时间由地址决定（标定时要对地址取平均或取保守值）
   遍间占比高   → 时间由当时状态决定（别的进程、频率……），与地址无关

用法：python common/diag_addr_map.py [--modes simd simt] [--bytes 256 1024 4096] [--ops load store]
                                      [--regions 64] [--rounds 8]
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

REGION_BYTES = 16 * 1024 * 1024
PAGE_BYTES = 4096


@triton.jit
def am_load(X, OUT, TIME, BLOCK: tl.constexpr):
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
def am_store(D, TIME, BLOCK: tl.constexpr):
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


def decompose(table):
    """两因素（不加交互）方差分解。table[round][region] = ns。返回 (区域间, 遍间, 残流) 占比。"""
    R, S = len(table), len(table[0])
    gm = sum(sum(row) for row in table) / (R * S)
    rmean = [sum(row) / S for row in table]
    smean = [sum(table[r][s] for r in range(R)) / R for s in range(S)]
    ss_r = S * sum((m - gm) ** 2 for m in rmean)
    ss_s = R * sum((m - gm) ** 2 for m in smean)
    ss_t = sum((table[r][s] - gm) ** 2 for r in range(R) for s in range(S))
    if ss_t <= 0:
        return float("nan"), float("nan"), float("nan")
    return ss_s / ss_t, ss_r / ss_t, (ss_t - ss_r - ss_s) / ss_t


def run(pool, fn, kw, nb, n_regions, n_rounds, page0, scratch_out, tick_to_ns):
    """每个 (区域, 遍) 一次 launch。区域 s 的起点是 s × 16MB；第 r 遍用区域里第 (page0 + r) 个 4KB 页。
    各配置的 page0 不同，所以每次 launch 读写的都是之前没碰过的数据。"""
    ne = nb // 4
    tb = H.time_buffer(1)
    table = []
    for r in range(n_rounds):
        row = []
        for s in range(n_regions):
            base = s * (REGION_BYTES // 4) + (page0 + r) * (PAGE_BYTES // 4)
            H.clear_time(tb)
            if fn is am_load:
                fn[(1,)](pool[base:base + ne], scratch_out, tb, BLOCK=ne, **kw)
            else:
                fn[(1,)](pool[base:base + ne], tb, BLOCK=ne, **kw)
            torch.npu.synchronize()
            t = tb.cpu().tolist()
            if H.unwritten_slots(t, grid):
                raise RuntimeError("unwritten TIME slots")
            row.append(tick_to_ns(t[1] - t[0]))
        table.append(row)
    return table


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="is cold access time a property of the address?"))
    ap.add_argument("--modes", nargs="+", choices=["simd", "simt"], default=["simd"])
    ap.add_argument("--bytes", type=int, nargs="+", default=[256, 1024, 4096])
    ap.add_argument("--ops", nargs="+", choices=["load", "store"], default=["load", "store"])
    ap.add_argument("--regions", type=int, default=64, help="等距取多少个区域（相隔 16MB）")
    ap.add_argument("--rounds", type=int, default=8, help="每个区域测几遍（每遍换一个 4KB 页）")
    args = ap.parse_args()
    ctx = H.begin(args, "diag_addr_map")
    pool = H.get_pool(torch.float32)["t"]
    n_configs = len(args.modes) * len(args.bytes) * len(args.ops)
    # 所有配置共用这 64 个区域（起点 s × 16MB）；每个配置每个区域用 args.rounds 个 4KB 页，
    # 必须落在下一个区域的起点之前
    assert n_configs * args.rounds * PAGE_BYTES <= REGION_BYTES, "区域里放不下这么多页，减小 --rounds 或取值"
    assert args.regions * REGION_BYTES <= pool.numel() * 4, "池子不够大，减小 --regions"
    scratch = pool[-16384:]                                     # 预热用的另一小段数据
    scratch_out = torch.zeros(16384, dtype=torch.float32, device="npu")
    tb = H.time_buffer(1)
    rows, cfg = [], 0
    for mode in args.modes:
        for nb in args.bytes:
            kw = H.launch_kwargs(mode, 1, 4)
            if mode == "simt":
                rate_med = H.calibrate_rate("load", 1, num_warps=4, residency="cold")["rate_med"]
                tick_to_ns = lambda t, r=rate_med: t / r * 1000.0
            else:
                rate_med = None
                tick_to_ns = lambda t: float(t)
            for op in args.ops:
                fn = am_load if op == "load" else am_store
                H.set_tag("%s/%s/%dB" % (mode, op, nb))
                for _ in range(args.warmup):
                    H.clear_time(tb)
                    if fn is am_load:
                        fn[(1,)](scratch[:nb // 4], scratch_out, tb, BLOCK=nb // 4, **kw)
                    else:
                        fn[(1,)](scratch[:nb // 4], tb, BLOCK=nb // 4, **kw)
                    torch.npu.synchronize()
                table = run(pool, fn, kw, nb, args.regions, args.rounds, cfg * args.rounds, scratch_out, tick_to_ns)
                cfg += 1
                f_region, f_round, f_res = decompose(table)
                med = [statistics.median(table[r][s] for r in range(args.rounds)) for s in range(args.regions)]
                allv = sorted(v for row in table for v in row)
                q = lambda p: allv[int(p * (len(allv) - 1))]
                print("\n[%s %s %dB] %d 个区域（相隔 16MB）× %d 遍；所有单次 launch：q10=%.0f 中位=%.0f q90=%.0f  min=%.0f max=%.0f ns"
                      % (mode, op, nb, args.regions, args.rounds, q(0.1), q(0.5), q(0.9), allv[0], allv[-1]), flush=True)
                print("   方差分解：区域间 %.0f%%   遍间 %.0f%%   残差 %.0f%%"
                      % (100 * f_region, 100 * f_round, 100 * f_res), flush=True)
                print("   各区域的中位数（区域 0 → %d）：" % (args.regions - 1)
                      + " ".join("%.0f" % m for m in med), flush=True)
                print("   各遍的中位数：" + " ".join("%.0f" % statistics.median(row) for row in table), flush=True)
                rows.append(dict(status="ok", mode=mode, op=op, bytes=nb, ns_by_round_and_region=table,
                                 frac_region=f_region, frac_round=f_round, frac_resid=f_res,
                                 rate_med=rate_med))
    return H.finish(ctx, rows, rates=[])


if __name__ == "__main__":
    sys.exit(main())
