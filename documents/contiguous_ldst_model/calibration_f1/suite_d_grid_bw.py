"""Suite D (F=1): 多核并发与 HBM 共享带宽屋顶线标定（grid ∈ {1,2,4,8,16,28,56,112}，含 W=64）。

测试内容：
  - grid ∈ {1, 2, 4, 8, 16, 28, 56, 112}（112 检验 56 核 2-wave 行为）
  - SIMD：bytes ∈ {4KB, 16KB, 64KB} × {carry(纯读), store_only(纯写), store_dep(读写混合)}
  - SIMT F=1：(W=16, 16KB) & (W=64, 32KB) × {carry(纯读), store_dep(读写混合)}
  - 同时测单次直线 (k=1) 与稳态循环 (k=16，64KB@g>=56 用 k=8 保证 100% 冷数据不绕池)
  - 统一在 g=1, W=4 标频，彻底消除多核标频偏差。

用法：
  python calibration_f1/suite_d_grid_bw.py [--passes 3] [--quick] [--dry-run]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cal_common as C  # noqa: E402
from cal_common import H, clk  # noqa: E402
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

EXP = "cal_f1_d_grid_bw"
GRIDS_FULL = [1, 2, 4, 8, 16, 28, 56, 112]
GRIDS_QUICK = [1, 4, 56]


@triton.jit(do_not_specialize=["k"])
def d_grid_kernel(X, Y, OUT, TIME, k, E: tl.constexpr, VARIANT: tl.constexpr):
    """VARIANT: 0=carry(纯读), 1=store_only(纯写), 2=store_dep(读写混合)。"""
    pid = tl.program_id(0)
    lane = tl.arange(0, E)
    v = (lane + 1).to(tl.float32) * 0.01
    acc = tl.zeros([E], dtype=tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    for i in range(k):
        base = (pid * k + i) * E + lane
        if VARIANT == 0:
            acc += tl.load(X + base)
        elif VARIANT == 1:
            tl.store(Y + base, v + i * 0.01)
        else:
            x = tl.load(X + base)
            tl.store(Y + base, x + 1.0)
    tl.debug_barrier()
    t1 = clk()
    if VARIANT == 0:
        tl.store(OUT + pid * E + lane, acc)
    tl.store(TIME + pid * 16 + 1, t1)


def analyze(rows, last):
    ok = [r for r in rows if r.get("status") == "ok" and r.get("pass_idx") == last]
    print(f"\n== Suite D: 多核并发与共享 HBM 带宽屋顶线（pass={last}，单位 ns / GB/s）==")
    by = {}
    for r in ok:
        w = int(r["num_warps"]) if r["mode"] == "simt" else 0
        by.setdefault((r["mode"], w, r["bytes"], r["variant"], r["grid"]), {})[r["k"]] = r["ppmax_ns"]

    groups = sorted({(m, w, nb, var) for (m, w, nb, var, _) in by})
    for m, w, nb, var in groups:
        rw_mult = 2 if var == "store_dep" else 1
        print(f"\n  [{m} W={w} {nb}B {var}] (每核每轮 HBM={nb*rw_mult}B)")
        print(f"  {'grid':>4s} | {'T(k=1)':>9s} {'T(k_hi)':>10s} {'k_hi':>4s} | {'b_steady':>9s} {'BW_steady(GB/s)':>15s} {'BW_k1(GB/s)':>11s}")
        for g in sorted({gg for (mm, ww, nnb, vv, gg) in by if (mm, ww, nnb, vv) == (m, w, nb, var)}):
            pts = by[(m, w, nb, var, g)]
            t1 = pts.get(1)
            k_hi = max(k for k in pts if k > 1) if any(k > 1 for k in pts) else None
            t_hi = pts.get(k_hi) if k_hi else None
            b = (t_hi - t1) / (k_hi - 1) if (t1 is not None and t_hi is not None and k_hi) else None
            active_g = min(g, 56)
            bw_st = (active_g * nb * rw_mult / b) if (b and b > 0) else None
            bw_1 = (active_g * nb * rw_mult / t1) if (t1 and t1 > 0) else None
            f9 = lambda x: f"{x:>9.1f}" if x is not None else f"{'-':>9s}"
            s_thi = f"{t_hi:>10.1f}" if t_hi is not None else f"{'-':>10s}"
            s_bwst = f"{bw_st:>15.1f}" if bw_st is not None else f"{'-':>15s}"
            s_bw1 = f"{bw_1:>11.1f}" if bw_1 is not None else f"{'-':>11s}"
            print(f"  {g:>4d} | {f9(t1)} {s_thi} {k_hi if k_hi else 0:>4d} | "
                  f"{f9(b)} {s_bwst} {s_bw1}")


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="Suite D: 多核并发带宽屋顶线"))
    args = ap.parse_args()
    ctx = H.begin(args, EXP)
    grids = GRIDS_QUICK if args.quick else GRIDS_FULL
    simd_sizes = [16384, 65536] if args.quick else [4096, 16384, 65536]
    simt_targets = [(16, 16384), (64, 32768)]

    rows, rates, health = [], [], []
    for p in range(ctx["passes"]):
        h_pre, rate = C.canary_check(need_simt_rate=True, pass_idx=p, where="pre")
        health.append(h_pre)
        if isinstance(rate, dict) and "rate_med" in rate:
            rates.append(rate)

        for g in grids:
            # SIMD
            run_s = H.Runner("simd", g, n_launch=args.n_launch, warmup=args.warmup, residency="cold", exp=EXP)
            for nb in simd_sizes:
                e = nb // 4
                k_hi = 8 if (nb >= 65536 and g >= 56) else 16
                ks = [k_hi] if args.dry_run else [1, k_hi]
                for vname, vid in (("carry", 0), ("store_only", 1), ("store_dep", 2)):
                    for k in ks:
                        run_s.run(
                            d_grid_kernel,
                            lambda tb, sl, nxy=g * k * e, no=g * e, k_=k: (
                                sl.get(nxy, torch.float32), sl.get(nxy, torch.float32), sl.get(no, torch.float32), tb, k_
                            ),
                            tag=f"simd/g{g}/b{nb}/{vname}",
                            constexpr={"E": e, "VARIANT": vid},
                            pass_idx=p, bytes=nb, elements=e, variant=vname, k=k,
                        )
            rows += run_s.rows

            # SIMT (W=16 16KB, W=64 32KB)
            for w, nb in simt_targets:
                e = nb // 4
                k_hi = 8 if (nb >= 32768 and g >= 56) else 16
                ks = [k_hi] if args.dry_run else [1, k_hi]
                run_t = H.Runner("simt", g, num_warps=w, n_launch=args.n_launch, warmup=args.warmup,
                                 residency="cold", rate=rate, exp=EXP)
                for vname, vid in (("carry", 0), ("store_dep", 2)):
                    for k in ks:
                        run_t.run(
                            d_grid_kernel,
                            lambda tb, sl, nxy=g * k * e, no=g * e, k_=k: (
                                sl.get(nxy, torch.float32), sl.get(nxy, torch.float32), sl.get(no, torch.float32), tb, k_
                            ),
                            tag=f"simt/W{w}/g{g}/b{nb}/{vname}",
                            constexpr={"E": e, "VARIANT": vid},
                            pass_idx=p, bytes=nb, elements=e, W=w, I=e // (32 * w), variant=vname, k=k,
                        )
                rows += run_t.rows

        h_post, _ = C.canary_check(need_simt_rate=False, pass_idx=p, where="post")
        health.append(h_post)

    if not ctx["dry_run"]:
        C.report_repeatability(rows, ctx["passes"])
        analyze(H.best_rows(rows, ctx["passes"]), ctx["passes"] - 1)
    ctx["health"] = health
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
