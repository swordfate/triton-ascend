"""Suite A1 (F=1): SIMD 单条连续访存基准（Cold + Hot 全标，128B ~ 128KB）+ 静态/动态 mask 附表。

配置：
  - 主表 (44 点)：op ∈ {load, store} × residency ∈ {cold, hot} × 11 档字节 (128B ~ 128KB)，fp32 无 mask。
  - 静态部分 mask 附表 (12 点，cold)：load (other=0.0)，BLOCK ∈ {1KB, 4KB, 16KB, 64KB} × ratio ∈ {25%, 50%, 75%}。
  - 动态 mask 附表 (8 点，cold)：load (other=0.0)，BLOCK ∈ {1KB, 4KB, 16KB, 64KB} × cut ∈ {100%, 50%}，
    验证动态全 true 带 other=0.0 是否触发 linalg.fill(0.0)。

用法：
  python calibration_f1/suite_a1_simd_single.py [--passes 3] [--quick] [--dry-run]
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

EXP = "cal_f1_a1_simd"
BYTES_FULL = [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]
BYTES_QUICK = [1024, 4096, 16384]
MASK_BYTES_FULL = [1024, 4096, 16384, 65536]
MASK_BYTES_QUICK = [4096]


@triton.jit(do_not_specialize=["cut"])
def a1_simd_load(X, OUT, TIME, cut, BLOCK: tl.constexpr, N_VALID: tl.constexpr, MASK_KIND: tl.constexpr):
    pid = tl.program_id(0)
    offs_local = tl.arange(0, BLOCK)
    offs = pid * BLOCK + offs_local
    if MASK_KIND == "dyn":
        m = offs_local < cut
    elif MASK_KIND == "stat":
        m = offs_local < N_VALID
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


@triton.jit
def a1_simd_store(D, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = (offs + 1).to(tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    tl.store(D + offs, v)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


def analyze(rows, last):
    ok = [r for r in rows if r.get("status") == "ok" and r.get("pass_idx") == last]
    print(f"\n== Suite A1: SIMD 单条基准表（pass={last}，g=1，4KB 对齐，单位 ns）==")
    main_t = {}
    for r in ok:
        if r.get("group") == "main":
            main_t.setdefault(r["bytes"], {})[(r["op"], r["residency"])] = r["ppmax_ns"]
    print(f"  {'bytes':>7s} | {'ld_cold':>9s} {'ld_hot':>9s} {'c/h':>6s} | {'st_cold':>9s} {'st_hot':>9s} {'c/h':>6s} | {'ld_BW(GB/s)':>11s}")
    for nb in sorted(main_t):
        m = main_t[nb]
        lc, lh = m.get(("load", "cold")), m.get(("load", "hot"))
        sc, sh = m.get(("store", "cold")), m.get(("store", "hot"))
        f9 = lambda x: f"{x:>9.1f}" if x is not None else f"{'-':>9s}"
        r1 = f"{lc/lh:>6.2f}" if (lc and lh) else f"{'-':>6s}"
        r2 = f"{sc/sh:>6.2f}" if (sc and sh) else f"{'-':>6s}"
        bw = f"{nb/lc:>11.1f}" if (lc and lc > 0) else f"{'-':>11s}"
        print(f"  {nb:>7d} | {f9(lc)} {f9(lh)} {r1} | {f9(sc)} {f9(sh)} {r2} | {bw}")

    print(f"\n== Suite A1: SIMD Mask Load (other=0.0, cold) vs 等有效字节无 mask（单位 ns）==")
    mt = {}
    for r in ok:
        if r.get("group") == "mask_load":
            mt.setdefault(r["bytes"], {})[r["variant"]] = r["ppmax_ns"]
    cols = ["stat_25", "stat_50", "stat_75", "dyn_100", "dyn_50"]
    print(f"  {'BLOCK_B':>7s} | {'ref_100%':>8s} {'ref_50%':>8s} | " + " ".join(f"{c:>8s}" for c in cols))
    for nb in sorted(mt):
        m = mt[nb]
        r100 = main_t.get(nb, {}).get(("load", "cold"))
        r50 = main_t.get(nb // 2, {}).get(("load", "cold"))
        f8 = lambda x: f"{x:>8.1f}" if x is not None else f"{'-':>8s}"
        vals = " ".join(f8(m.get(c)) for c in cols)
        print(f"  {nb:>7d} | {f8(r100)} {f8(r50)} | {vals}")


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="Suite A1: SIMD 单条基准"))
    args = ap.parse_args()
    ctx = H.begin(args, EXP)
    sizes = BYTES_QUICK if args.quick else BYTES_FULL
    msizes = MASK_BYTES_QUICK if args.quick else MASK_BYTES_FULL

    rows, health = [], []
    for p in range(ctx["passes"]):
        h_pre, _ = C.canary_check(need_simt_rate=False, pass_idx=p, where="pre")
        health.append(h_pre)

        for res in ("cold", "hot"):
            run = H.Runner("simd", 1, n_launch=args.n_launch, warmup=args.warmup, residency=res, exp=EXP)
            for nb in sizes:
                blk = nb // 4
                run.run(a1_simd_load, lambda tb, sl, b=blk: (sl.get(b, torch.float32), sl.get(b, torch.float32), tb, b),
                        tag=f"main/load/{res}/b{nb}",
                        constexpr={"BLOCK": blk, "N_VALID": 0, "MASK_KIND": "none"},
                        pass_idx=p, group="main", op="load", bytes=nb, elements=blk, variant="none")
                run.run(a1_simd_store, lambda tb, sl, b=blk: (sl.get(b, torch.float32), tb),
                        tag=f"main/store/{res}/b{nb}",
                        constexpr={"BLOCK": blk},
                        pass_idx=p, group="main", op="store", bytes=nb, elements=blk, variant="none")
            rows += run.rows

        # Mask load table (cold)
        run_m = H.Runner("simd", 1, n_launch=args.n_launch, warmup=args.warmup, residency="cold", exp=EXP)
        for nb in msizes:
            blk = nb // 4
            for vname, mkind, nv, cut in (
                ("stat_25", "stat", blk // 4, blk),
                ("stat_50", "stat", blk // 2, blk),
                ("stat_75", "stat", blk * 3 // 4, blk),
                ("dyn_100", "dyn", 0, blk),
                ("dyn_50", "dyn", 0, blk // 2),
            ):
                run_m.run(a1_simd_load, lambda tb, sl, b=blk, c_=cut: (sl.get(b, torch.float32), sl.get(b, torch.float32), tb, c_),
                          tag=f"mask/load/cold/b{nb}/{vname}",
                          constexpr={"BLOCK": blk, "N_VALID": nv, "MASK_KIND": mkind},
                          pass_idx=p, group="mask_load", op="load", bytes=nb, elements=blk, variant=vname, n_valid=nv)
        rows += run_m.rows

        h_post, _ = C.canary_check(need_simt_rate=False, pass_idx=p, where="post")
        health.append(h_post)

    if not ctx["dry_run"]:
        C.report_repeatability(rows, ctx["passes"])
        analyze(H.best_rows(rows, ctx["passes"]), ctx["passes"] - 1)
    ctx["health"] = health
    return H.finish(ctx, rows, rates=[])


if __name__ == "__main__":
    sys.exit(main())
