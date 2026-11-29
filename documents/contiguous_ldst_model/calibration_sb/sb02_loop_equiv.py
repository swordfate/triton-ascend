"""SB02 (F > 1): Superblock Factor 循环域等价性与 reduction barrier 拆解（grid = 56 * F，含 R=64）。

核心科学问题：
  1. 在循环域（k ∈ {1, 2, 4, 8, 16}，do_not_specialize=["k"]）下，carry / store_dep / store_only / dyn_mask_100
     在 (W, F) 与 (W'=W*F, F'=1) 之间是否等价（即 R = W*F 能否直接折叠）？
  2. red_max（循环内 reduction）：tl.max 只在单个逻辑块的 W 个 warp 之间同步，而不跨 F 个逻辑块同步！
     检验 (W=4, F=4) 是否比 (W=16, F=1) 明显更快（更小的 barrier 域 + 跨逻辑块异步重叠）！
  3. 检验 Hot 循环与 2-wave (grid = 2 * 56 * F) 下的 Superblock 缩放律。

用法：
  python calibration_sb/sb02_loop_equiv.py [--passes 3] [--quick] [--dry-run]
"""
import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE.parent / "calibration_f1", _HERE.parent / "experiments" / "common", _HERE.parent / "common"):
    if _cand.is_dir():
        sys.path.insert(0, str(_cand))

import cal_common as C  # noqa: E402
from cal_common import H, clk  # noqa: E402
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

EXP = "cal_sb02_loop"
NCORE = H.NUM_VECTOR_CORES

GROUPS_FULL = [
    (8,  4, [(2, 4), (4, 2), (8, 1)]),        # 4KB/core
    (16, 2, [(4, 4), (8, 2), (16, 1)]),       # 4KB/core
    (16, 8, [(4, 4), (8, 2), (16, 1)]),       # 16KB/core
    (32, 4, [(8, 4), (16, 2), (32, 1)]),      # 16KB/core
    (64, 2, [(16, 4), (32, 2), (64, 1)]),     # 16KB/core
    (64, 4, [(16, 4), (32, 2), (64, 1)]),     # 32KB/core
]
GROUPS_QUICK = [
    (16, 8, [(4, 4), (16, 1)]),
    (64, 4, [(16, 4), (64, 1)]),
]


@triton.jit(do_not_specialize=["k", "cut"])
def sb_loop_core(X, Y, OUT, TIME, k, cut, E: tl.constexpr, VARIANT: tl.constexpr):
    """VARIANT: 0=carry, 1=store_dep, 2=store_only, 3=red_max, 4=dyn_mask_100."""
    pid = tl.program_id(0)
    lane = tl.arange(0, E)
    v = (lane + 1).to(tl.float32) * 0.01
    acc = tl.zeros([E], dtype=tl.float32)
    s = -1.0e30
    if VARIANT == 4:
        m = lane < cut
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    for i in range(k):
        base = (pid * k + i) * E + lane
        if VARIANT == 0:
            acc += tl.load(X + base)
        elif VARIANT == 1:
            x = tl.load(X + base)
            tl.store(Y + base, x + 1.0)
        elif VARIANT == 2:
            tl.store(Y + base, v + i * 0.01)
        elif VARIANT == 3:
            x = tl.load(X + base)
            s = tl.maximum(s, tl.max(x, axis=0))
        else:
            acc += tl.load(X + base, mask=m, other=0.0)
    tl.debug_barrier()
    t1 = clk()
    if VARIANT == 0 or VARIANT == 4:
        tl.store(OUT + pid * E + lane, acc)
    elif VARIANT == 3:
        tl.store(OUT + pid, s)
    tl.store(TIME + pid * 16 + 1, t1)


def precheck_wf(w, f, grid, cache):
    key = (w, f, grid)
    if key in cache:
        return cache[key]
    kw = H.launch_kwargs("simt", grid, num_warps=w, factor=f)
    n0 = len(H.last_compiles("pid_probe"))
    ok, info = H.check_program_ids(grid, kw)
    new = H.last_compiles("pid_probe")[n0:]
    sbf = sorted({c["super_block_factor"] for c in new})
    abl = all(c["auto_blockify_loop"] for c in new) if new else True
    want_ok = ok and abl and (f == 1 or sbf == [str(f)])
    res = (want_ok, f"{info} sbf={sbf}")
    cache[key] = res
    if not want_ok:
        print(f"  [PRECHECK FAIL] W={w} F={f} g={grid}: {res[1]}", flush=True)
    return res


def analyze(rows, last):
    ok = [r for r in rows if r.get("status") == "ok" and r.get("pass_idx") == last]
    print(f"\n== SB02: Superblock Factor 循环域稳态斜率 b(k>=4) 等价性汇总（pass={last}，单位 ns/iter）==")
    pts_map, regs = {}, {}
    for r in ok:
        key = (r["residency"], r["group"], r["R"], r["I"], r["variant"], r["W"], r["F"])
        pts_map.setdefault(key, {})[r["k"]] = r["ppmax_ns"]
        if r.get("used_regs") is not None:
            regs[key] = (r["used_regs"], r.get("stack_bytes"))

    by_grp = {}
    for key, pts in pts_map.items():
        res, grp, R, iv, var, w, f = key
        fit = C.fit_line([(k, y) for k, y in pts.items() if k >= 4])
        if fit:
            by_grp.setdefault((res, grp, R, iv, var), {})[(w, f)] = (fit[1], fit[0], regs.get(key, (None, None)))

    for (res, grp, R, iv) in sorted({k[:4] for k in by_grp}):
        nb_core = 4 * 32 * R * iv
        print(f"\n  [{res} {grp} | R={R:<2d} I={iv} 每核 {nb_core:>5d}B]")
        for var in ("carry", "store_dep", "store_only", "red_max", "dyn_mask_100"):
            m = by_grp.get((res, grp, R, iv, var))
            if not m:
                continue
            ref = m.get((R, 1))
            ref_b = ref[0] if ref else None
            parts = []
            for (w, f) in sorted(m, key=lambda x: x[1]):
                b, a, (rg, st) = m[(w, f)]
                rat = f"({b/ref_b:.2f}x)" if (ref_b and ref_b > 0) else ""
                sp = f"!{st}B" if (st and st > 0) else "0B"
                parts.append(f"W{w}F{f}:b={b:.1f}{rat}[{rg}r/{sp}]")
            print(f"    {var:<13s}: " + "  |  ".join(parts))


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="SB02: Superblock Factor 循环域等价性"))
    args = ap.parse_args()
    ctx = H.begin(args, EXP)
    groups = GROUPS_QUICK if args.quick else GROUPS_FULL
    ks_full = [4] if args.dry_run else ([1, 4, 16] if args.quick else [1, 2, 4, 8, 16])

    variants_cold = [
        ("carry", 0), ("store_dep", 1), ("store_only", 2), ("red_max", 3), ("dyn_mask_100", 4),
    ]
    variants_hot = [("carry", 0), ("red_max", 3)]

    rows, rates, health = [], [], []
    pre_cache = {}
    for p in range(ctx["passes"]):
        h_pre, rate = C.canary_check(need_simt_rate=True, pass_idx=p, where="pre")
        health.append(h_pre)
        if isinstance(rate, dict) and "rate_med" in rate:
            rates.append(rate)

        for R, iv, splits in groups:
            for w, f in splits:
                grid = NCORE * f
                ok_pre, pre_info = precheck_wf(w, f, grid, pre_cache)
                if not ok_pre:
                    rows.append(dict(status="skipped_precheck", reason=pre_info, pass_idx=p,
                                     tag=f"R{R}_I{iv}/W{w}_F{f}", R=R, I=iv, W=w, F=f, grid=grid))
                    continue
                e = 32 * w * iv
                nb_core = 4 * e * f
                # 32KB/core × 56 × k=16 = 28MB/launch × 10 = 280MB << 1GB 池，100% 冷数据
                # Cold 1-wave
                run_c = H.Runner("simt", grid, num_warps=w, factor=f, n_launch=args.n_launch, warmup=args.warmup,
                                 residency="cold", rate=rate, exp=EXP)
                for vname, vid in variants_cold:
                    for k in ks_full:
                        run_c.run(
                            sb_loop_core,
                            lambda tb, sl, nxy=grid * k * e, no=grid * e, k_=k, e_=e: (
                                sl.get(nxy, torch.float32), sl.get(nxy, torch.float32), sl.get(no, torch.float32), tb, k_, e_
                            ),
                            tag=f"cold/1w/R{R}_I{iv}/W{w}_F{f}/{vname}",
                            constexpr={"E": e, "VARIANT": vid},
                            pass_idx=p, group="1wave", R=R, I=iv, W=w, F=f, bytes=nb_core, elements=e, variant=vname, k=k,
                        )
                rows += run_c.rows

                # Hot 1-wave (仅在 R=16,I=8 与 R=64,I=4 抽检，确保每核工作集 <= 32MB/56 << L2)
                if (R, iv) in ((16, 8), (64, 4)):
                    run_h = H.Runner("simt", grid, num_warps=w, factor=f, n_launch=args.n_launch, warmup=args.warmup,
                                     residency="hot", rate=rate, exp=EXP)
                    for vname, vid in variants_hot:
                        for k in ks_full:
                            run_h.run(
                                sb_loop_core,
                                lambda tb, sl, nxy=grid * k * e, no=grid * e, k_=k, e_=e: (
                                    sl.get(nxy, torch.float32), sl.get(nxy, torch.float32), sl.get(no, torch.float32), tb, k_, e_
                                ),
                                tag=f"hot/1w/R{R}_I{iv}/W{w}_F{f}/{vname}",
                                constexpr={"E": e, "VARIANT": vid},
                                pass_idx=p, group="1wave", R=R, I=iv, W=w, F=f, bytes=nb_core, elements=e, variant=vname, k=k,
                            )
                    rows += run_h.rows

                # 2-wave (grid = 2 * 56 * F) 抽检 R=16,I=8
                if (R, iv) == (16, 8) and not args.quick:
                    g2 = 2 * grid
                    ok2, _ = precheck_wf(w, f, g2, pre_cache)
                    if ok2:
                        run_2w = H.Runner("simt", g2, num_warps=w, factor=f, n_launch=args.n_launch, warmup=args.warmup,
                                          residency="cold", rate=rate, exp=EXP)
                        for vname, vid in (("carry", 0), ("store_dep", 1)):
                            for k in ks_full:
                                run_2w.run(
                                    sb_loop_core,
                                    lambda tb, sl, nxy=g2 * k * e, no=g2 * e, k_=k, e_=e: (
                                        sl.get(nxy, torch.float32), sl.get(nxy, torch.float32), sl.get(no, torch.float32), tb, k_, e_
                                    ),
                                    tag=f"cold/2w/R{R}_I{iv}/W{w}_F{f}/{vname}",
                                    constexpr={"E": e, "VARIANT": vid},
                                    pass_idx=p, group="2wave", R=R, I=iv, W=w, F=f, bytes=nb_core, elements=e, variant=vname, k=k,
                                )
                        rows += run_2w.rows

        h_post, _ = C.canary_check(need_simt_rate=False, pass_idx=p, where="post")
        health.append(h_post)

    if not ctx["dry_run"]:
        C.report_repeatability(rows, ctx["passes"])
        analyze(H.best_rows(rows, ctx["passes"]), ctx["passes"] - 1)
    ctx["health"] = health
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
