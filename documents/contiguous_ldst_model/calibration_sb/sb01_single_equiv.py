"""SB01 (F > 1): Superblock Factor 单条连续访存等价性验证与标定（覆盖 R = W × F 直到 R=64，F 直到 16）。

核心科学问题：
  在满波（grid = 56 * F，确保每核真正打包 F 个并发逻辑块）下，保持每核驻留 warp 数 R = W * F 与
  每线程元素数 I 不变，不同 (W, F) 拆法在以下维度上是否等价于 F=1 的 (W'=R, F'=1)：
    1. Cold / Hot Load（unmasked & dyn_mask）
    2. Cold Store 双口径：Completion (issue / W=1 readback) & Sustained (runtime loop K=4 vs 16)
    3. R=32 / R=64 的 1024-register 硬上限下：(W=16, F=4) 是按 W=16 分配寄存器还是像 (W=64, F=1) 一样受 16 regs 封顶并溢出？

每个 (W, F) 强制执行：
  - H.check_program_ids(56 * F, kw) 自检（确认每个逻辑块独立 pid 与 TIME 槽）
  - 核对编译标志 auto_blockify_loop=True 且 F>1 时 super_block_factor == str(F)
  - 聚合诊断（同一物理核内 F 个逻辑块的 t0 相对极差，确认真实并发而非串行）

用法：
  python calibration_sb/sb01_single_equiv.py [--passes 3] [--quick] [--dry-run]
"""
import argparse
import statistics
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

EXP = "cal_sb01_single"
NCORE = H.NUM_VECTOR_CORES

# (R, I, [(W, F), ...]) — 每组内 R = W*F、I、每核总字节 = 4 * 32 * R * I 完全相同
GROUPS_FULL = [
    (4,  2, [(1, 4), (2, 2), (4, 1)]),                      # 1KB/core
    (8,  4, [(1, 8), (2, 4), (4, 2), (8, 1)]),              # 4KB/core
    (16, 2, [(1, 16), (2, 8), (4, 4), (8, 2), (16, 1)]),    # 4KB/core
    (16, 8, [(2, 8), (4, 4), (8, 2), (16, 1)]),             # 16KB/core
    (32, 4, [(4, 8), (8, 4), (16, 2), (32, 1)]),            # 16KB/core
    (32, 8, [(8, 4), (16, 2), (32, 1)]),                    # 32KB/core
    (64, 2, [(4, 16), (8, 8), (16, 4), (32, 2), (64, 1)]),  # 16KB/core
    (64, 4, [(8, 8), (16, 4), (32, 2), (64, 1)]),           # 32KB/core
    (64, 8, [(16, 4), (32, 2), (64, 1)]),                   # 64KB/core
]
GROUPS_QUICK = [
    (16, 8, [(4, 4), (16, 1)]),
    (64, 4, [(16, 4), (64, 1)]),
]


@triton.jit(do_not_specialize=["cut"])
def sb_load(X, OUT, TIME, cut, BLOCK: tl.constexpr, MASK_KIND: tl.constexpr):
    pid = tl.program_id(0)
    offs_local = tl.arange(0, BLOCK)
    offs = pid * BLOCK + offs_local
    if MASK_KIND == "dyn":
        m = offs_local < cut
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    if MASK_KIND == "none":
        x = tl.load(X + offs)
    else:
        x = tl.load(X + offs, mask=m, other=0.0)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit(do_not_specialize=["cut"])
def sb_st_comp(D, TIME, cut, BLOCK: tl.constexpr, MASK_KIND: tl.constexpr):
    pid = tl.program_id(0)
    offs_local = tl.arange(0, BLOCK)
    offs = pid * BLOCK + offs_local
    v = (offs + 1).to(tl.float32)
    if MASK_KIND == "dyn":
        m = offs_local < cut
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    if MASK_KIND == "none":
        tl.store(D + offs, v)
    else:
        tl.store(D + offs, v, mask=m)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit(do_not_specialize=["cut", "K"])
def sb_st_sus(D, TIME, cut, K, BLOCK: tl.constexpr, MASK_KIND: tl.constexpr):
    pid = tl.program_id(0)
    offs_local = tl.arange(0, BLOCK)
    base0 = pid * K * BLOCK
    v = (offs_local + 1).to(tl.float32)
    if MASK_KIND == "dyn":
        m = offs_local < cut
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    for j in range(K):
        p = D + base0 + j * BLOCK + offs_local
        if MASK_KIND == "none":
            tl.store(p, v)
        else:
            tl.store(p, v, mask=m)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


def precheck_wf(w, f, cache):
    """对 (W, F) 做一次 pid_probe 自检并核对 super_block_factor 编译标志。"""
    key = (w, f)
    if key in cache:
        return cache[key]
    grid = NCORE * f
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
        print(f"  [PRECHECK FAIL] W={w} F={f}: {res[1]}", flush=True)
    return res


def check_row_sbf(row, f):
    want = str(f) if f > 1 else ""
    if row.get("status") in ("ok", "compiled"):
        got = row.get("super_block_factor", "")
        if got != want:
            print(f"  [WARN SBF MISMATCH] {row.get('tag')}: got sbf={got!r}, want {want!r}", flush=True)


def analyze(rows, last):
    ok = [r for r in rows if r.get("status") == "ok" and r.get("pass_idx") == last]
    print(f"\n== SB01: Superblock Factor 单条访存 R=W*F 等价性汇总（pass={last}，grid=56*F，单位 ns）==")

    # 按 (group_label, variant) 分组展示各 (W, F) 与 (W=R, F=1) 基线的比值
    by = {}
    sus = {}
    for r in ok:
        gkey = (r["R"], r["I"])
        wf = (r["W"], r["F"])
        var = r["variant"]
        if var == "st_sus":
            sus.setdefault((gkey, wf), {})[r["K"]] = (r["ppmax_ns"], r.get("used_regs"), r.get("stack_bytes"))
        else:
            by.setdefault((gkey, var), {})[wf] = (r["ppmax_ns"], r.get("used_regs"), r.get("stack_bytes"), r.get("super_block_factor", ""))

    # 将 st_sus 折算为 per-op slope 合并进 by（兼容 [4, 8] 与 [4, 16]）
    for (gkey, wf), km in sus.items():
        ks = sorted(km)
        if len(ks) >= 2:
            k0, k1 = ks[0], ks[-1]
            slope = (km[k1][0] - km[k0][0]) / (k1 - k0)
            by.setdefault((gkey, "st_sus_cold"), {})[wf] = (slope, km[k1][1], km[k1][2], str(wf[1]) if wf[1] > 1 else "")

    var_order = ["ld_cold_none", "ld_cold_dyn", "ld_hot_none", "st_comp_cold", "st_sus_cold"]
    for R, iv in sorted({k[0] for k in by}):
        nb_core = 4 * 32 * R * iv
        print(f"\n  [R={R:<2d} I={iv}  每核 {nb_core:>5d}B]")
        for var in var_order:
            m = by.get(((R, iv), var))
            if not m:
                continue
            ref = m.get((R, 1))
            ref_v = ref[0] if ref else None
            parts = []
            for (w, f) in sorted(m, key=lambda x: x[1]):
                v, rg, st, sbf = m[(w, f)]
                rat = f"({v/ref_v:.2f}x)" if (ref_v and ref_v > 0) else ""
                sp = f"!{st}B" if (st and st > 0) else "0B"
                parts.append(f"W{w}F{f}={v:.1f}{rat}[{rg}r/{sp}]")
            print(f"    {var:<13s}: " + "  |  ".join(parts))


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="SB01: Superblock Factor 单条等价性标定"))
    args = ap.parse_args()
    ctx = H.begin(args, EXP)
    groups = GROUPS_QUICK if args.quick else GROUPS_FULL
    ks_sus = [4] if args.dry_run else [4, 16]

    rows, rates, health = [], [], []
    pre_cache = {}
    for p in range(ctx["passes"]):
        h_pre, rate = C.canary_check(need_simt_rate=True, pass_idx=p, where="pre")
        health.append(h_pre)
        if isinstance(rate, dict) and "rate_med" in rate:
            rates.append(rate)

        for R, iv, splits in groups:
            for w, f in splits:
                ok_pre, pre_info = precheck_wf(w, f, pre_cache)
                grid = NCORE * f
                blk = 32 * w * iv
                nb_prog = 4 * blk
                nb_core = nb_prog * f
                if not ok_pre:
                    rows.append(dict(status="skipped_precheck", reason=pre_info, pass_idx=p,
                                     tag=f"R{R}_I{iv}/W{w}_F{f}", R=R, I=iv, W=w, F=f, grid=grid))
                    continue

                # 1. Cold load (none + dyn), Cold store comp & sus
                run_c = H.Runner("simt", grid, num_warps=w, factor=f, n_launch=args.n_launch, warmup=args.warmup,
                                 residency="cold", rate=rate, exp=EXP)
                for mk, vname in (("none", "ld_cold_none"), ("dyn", "ld_cold_dyn")):
                    r = run_c.run(
                        sb_load,
                        lambda tb, sl, n=grid * blk, b=blk: (sl.get(n, torch.float32), sl.get(n, torch.float32), tb, b),
                        tag=f"R{R}_I{iv}/W{w}_F{f}/{vname}",
                        constexpr={"BLOCK": blk, "MASK_KIND": mk},
                        pass_idx=p, R=R, I=iv, W=w, F=f, bytes=nb_core, elements=blk, op="load", mask=mk, variant=vname,
                    )
                    check_row_sbf(r, f)

                r = run_c.run(
                    sb_st_comp,
                    lambda tb, sl, n=grid * blk, b=blk: (sl.get(n, torch.float32), tb, b),
                    tag=f"R{R}_I{iv}/W{w}_F{f}/st_comp_cold",
                    constexpr={"BLOCK": blk, "MASK_KIND": "none"},
                    pass_idx=p, R=R, I=iv, W=w, F=f, bytes=nb_core, elements=blk, op="store", mask="none", variant="st_comp_cold",
                )
                check_row_sbf(r, f)

                # Sustained store (K=4 vs K=16，当 R*I*16*56 过大时用 K=4 vs 8 保证 100% 冷不绕池)
                k_list = [4] if args.dry_run else ([4, 8] if nb_core >= 65536 else [4, 16])
                for kk in k_list:
                    r = run_c.run(
                        sb_st_sus,
                        lambda tb, sl, n=grid * kk * blk, b=blk, k_=kk: (sl.get(n, torch.float32), tb, b, k_),
                        tag=f"R{R}_I{iv}/W{w}_F{f}/st_sus",
                        constexpr={"BLOCK": blk, "MASK_KIND": "none"},
                        pass_idx=p, R=R, I=iv, W=w, F=f, bytes=nb_core, elements=blk, op="store", mask="none", variant="st_sus", K=kk,
                    )
                    check_row_sbf(r, f)
                rows += run_c.rows

                # 2. Hot load (none)
                run_h = H.Runner("simt", grid, num_warps=w, factor=f, n_launch=args.n_launch, warmup=args.warmup,
                                 residency="hot", rate=rate, exp=EXP)
                r = run_h.run(
                    sb_load,
                    lambda tb, sl, n=grid * blk, b=blk: (sl.get(n, torch.float32), sl.get(n, torch.float32), tb, b),
                    tag=f"R{R}_I{iv}/W{w}_F{f}/ld_hot_none",
                    constexpr={"BLOCK": blk, "MASK_KIND": "none"},
                    pass_idx=p, R=R, I=iv, W=w, F=f, bytes=nb_core, elements=blk, op="load", mask="none", variant="ld_hot_none",
                )
                check_row_sbf(r, f)
                rows += run_h.rows

        h_post, _ = C.canary_check(need_simt_rate=False, pass_idx=p, where="post")
        health.append(h_post)

    if not ctx["dry_run"]:
        C.report_repeatability(rows, ctx["passes"])
        analyze(H.best_rows(rows, ctx["passes"]), ctx["passes"] - 1)
    ctx["health"] = health
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
