"""S0-a 冒烟与噪声：先确认测量链路可信，再给出噪声地板。

本实验不是为了对比，而是验证 + 标定噪声。所有其它实验的判据阈值都要参考这里的离散度。

变体表：
| 变体           | 内容                            | 验证点 |
|----------------|---------------------------------|--------|
| simd/load      | simd, 单条 load 4KB             | SYS_CNT 窗口读得到，ticks 为正，时钟没被补丁 |
| simd/store     | simd, 单条 store 4KB            | 要写的值在窗口前算好，窗口内只有一条 store |
| simt/load      | simt_only, W=4, 单条 load 4KB   | clock64 补丁生效，标频可用，窗口/prof 合理 |
| simt/store     | simt_only, W=4, 单条 store 4KB  | 同上；store 也标一次频，核对与 load 的 rate 是否一致 |

固定量：fp32、每次访问 4096 字节、W=4（simt）、默认各 30 次 launch。
每个配置报告 ppmax ticks 的 min / 中位 / max 和离散度 (max-min)/中位。

用法：python s00_smoke.py [--grids 1 56] [--residency cold|hot]
通过条件见文末的"检查项"；任何一项不过，退出码为 2。
"""
import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
import ldst_common as H  # noqa: E402
from ldst_common import clk  # noqa: E402

BYTES = 4096


@triton.jit
def s00_load(X, OUT, TIME, BLOCK: tl.constexpr):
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
def s00_store(D, TIME, BLOCK: tl.constexpr):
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


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="S0-a 冒烟与噪声"))
    ap.add_argument("--grids", type=int, nargs="+", default=[1])
    args = ap.parse_args()
    if not args.quick:
        args.n_launch = max(args.n_launch, 30)
    ctx = H.begin(args, "s00_smoke")
    ne = BYTES // 4
    rows, rates, problems = [], [], []

    for g in args.grids:
        n = g * ne
        rs = H.Runner("simd", g, n_launch=args.n_launch, residency=args.residency, exp="s00_smoke")
        rs.run(s00_load, lambda tb, sl: (sl.get(n, torch.float32), sl.get(n, torch.float32), tb),
               tag=f"simd/load/g{g}", constexpr={"BLOCK": ne}, op="load", bytes=BYTES)
        rs.run(s00_store, lambda tb, sl: (sl.get(n, torch.float32), tb),
               tag=f"simd/store/g{g}", constexpr={"BLOCK": ne}, op="store", bytes=BYTES)
        rows += rs.rows

        rl = H.calibrate_rate("load", g, num_warps=4, residency=args.residency)
        rk = H.calibrate_rate("store", g, num_warps=4, residency=args.residency)
        rates += [rl, rk]
        print(f"  [rate g={g}] load: med={rl['rate_med']:.1f} min={rl['rate_min']:.1f} max={rl['rate_max']:.1f} "
              f"win/prof={rl['win_over_prof']:.3f} | store: med={rk['rate_med']:.1f} win/prof={rk['win_over_prof']:.3f}",
              flush=True)
        rt = H.Runner("simt", g, num_warps=4, n_launch=args.n_launch, residency=args.residency,
                      rate=rl, exp="s00_smoke")
        rt.run(s00_load, lambda tb, sl: (sl.get(n, torch.float32), sl.get(n, torch.float32), tb),
               tag=f"simt/load/g{g}", constexpr={"BLOCK": ne}, op="load", bytes=BYTES)
        rt.run(s00_store, lambda tb, sl: (sl.get(n, torch.float32), tb),
               tag=f"simt/store/g{g}", constexpr={"BLOCK": ne}, op="store", bytes=BYTES)
        rows += rt.rows

    if ctx["dry_run"]:
        return H.finish(ctx, rows, rates)

    print("\n== 检查项 ==")
    for r in rows:
        if r.get("status") != "ok":
            problems.append(f"{r['tag']}: 变体失败 {r.get('error')}")
            continue
        tag = r["tag"]
        if r["ppmax_ticks"] <= 0:
            problems.append(f"{tag}: ppmax ticks 不是正数 ({r['ppmax_ticks']})")
        if r["mode"] == "simt":
            if not (r["pure_simt"] and r["clock_patched"] > 0):
                problems.append(f"{tag}: simt 下时钟补丁没有生效（pure_simt={r['pure_simt']} patched={r['clock_patched']}）")
        else:
            if r["clock_patched"] != 0:
                problems.append(f"{tag}: simd 下时钟不应该被补丁（patched={r['clock_patched']}）")
        pl = sorted(r["ppmax_ticks_per_launch"])
        med = statistics.median(pl)
        # 噪声地板用四分位距 / 中位：对偶发的离群 launch（编译后紧接着的一两次、地址相关的慢读）不敏感，
        # 各实验的结论本来就取中位数。(max - min) / 中位 只作为"极端值"一并打印。
        q25 = pl[int(0.25 * (len(pl) - 1))]
        q75 = pl[int(0.75 * (len(pl) - 1))]
        iqr = (q75 - q25) / med
        extreme = (pl[-1] - pl[0]) / med
        r["launch_iqr_over_med"] = iqr
        r["launch_extreme_over_med"] = extreme
        print(f"  {tag:<18s} ppmax={r['ppmax_ns']:9.1f} ns  launch间 ticks: min={pl[0]:.1f} q25={q25:.1f} "
              f"med={med:.1f} q75={q75:.1f} max={pl[-1]:.1f}  噪声地板(IQR/中位)={iqr * 100:5.1f}%  "
              f"极端值(max-min)/中位={extreme * 100:.0f}%")
        if iqr > 0.25:
            problems.append(f"{tag}: launch 间噪声地板（IQR/中位）{iqr * 100:.0f}% 超过 25%")
    for rt in rates:
        if not 0.75 <= rt["win_over_prof"] <= 1.02:
            problems.append(f"rate({rt['op']}, g={rt['grid']}): 窗口/prof={rt['win_over_prof']:.3f} 不在 0.75~1.02，标频可能不准")
    loads = [x for x in rates if x["op"] == "load"]
    stores = [x for x in rates if x["op"] == "store"]
    for a, b in zip(loads, stores):
        gap = abs(a["rate_med"] - b["rate_med"]) / a["rate_med"]
        print(f"  load 标频与 store 标频的中位差：{gap * 100:.1f}%（g={a['grid']}）")
        if gap > 0.05:
            problems.append(f"load/store 两次标频相差 {gap * 100:.1f}%（g={a['grid']}），同进程内核钟应当一致")

    rc = H.finish(ctx, rows, rates)
    if problems:
        print("\n未通过：", flush=True)
        for p in problems:
            print("  - " + p)
        return 2
    print("\n全部检查通过。各实验判据用的噪声地板 = 上面各变体'噪声地板(IQR/中位)'的最大值"
          "（阈值取它的 2 倍与 5% 中较大者）。", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
