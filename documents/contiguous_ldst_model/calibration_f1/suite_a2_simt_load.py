"""Suite A2 (F=1): SIMT Load 完整基准（Cold + Hot，W ∈ {1,2,4,8,16,32,64} × I ∈ {1,2,4,8} × {none, dyn}）
+ dtype 抽检（fp16/bf16/int8/int64）+ 2D runtime-stride (c2) 抽检 + W=1 profiler 复核。

配置：
  - 主网格 (112 点)：residency ∈ {cold, hot} × W ∈ {1,2,4,8,16,32,64} × I ∈ {1,2,4,8} × mask ∈ {none, dyn}
    （fp32，覆盖 128B ~ 64KB；W=64, I=8 照常跑并记录 used_regs / stack_bytes）
  - dtype 抽检 (12 点，cold, none)：(4KB@W4), (16KB@W16), (32KB@W64) 下测 fp16, bf16, int8, int64 对照 fp32
  - 2D runtime-stride 抽检 (12 点，cold, none)：W ∈ {4, 16, 64} 测 row2d_adj (stride_m=N) 与 row2d_gap (stride_m=N+128)
  - 附测：profiler rounds 差分校验 W=1 load 在 I ∈ {2, 8} 下的真实端到端耗时（防止 W=1 debug_barrier 影响）

用法：
  python calibration_f1/suite_a2_simt_load.py [--passes 3] [--quick] [--dry-run]
"""
import argparse
import csv
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cal_common as C  # noqa: E402
from cal_common import H, clk  # noqa: E402
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

EXP = "cal_f1_a2_simt_load"
WS_FULL = [1, 2, 4, 8, 16, 32, 64]
WS_QUICK = [1, 4, 64]
IS_FULL = [1, 2, 4, 8]
IS_QUICK = [2, 8]


@triton.jit(do_not_specialize=["cut"])
def a2_simt_load(X, OUT, TIME, cut, BLOCK: tl.constexpr, MASK_KIND: tl.constexpr):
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


@triton.jit(do_not_specialize=["stride_m"])
def a2_simt_load_2d(X, OUT, TIME, stride_m, M: tl.constexpr, N: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, M)[:, None]
    rn = tl.arange(0, N)[None, :]
    offs = pid * M * stride_m + rm * stride_m + rn
    out_offs = pid * M * N + rm * N + rn
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    x = tl.load(X + offs)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + out_offs, x)
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit(do_not_specialize=["rounds"])
def a2_prof_load_rounds(X, OUT, rounds, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for r in range(rounds):
        acc += tl.load(X + (pid * rounds + r) * BLOCK + lane)
    tl.store(OUT + pid * BLOCK + lane, acc)


def run_w1_prof_verify(dry_run):
    if dry_run:
        return
    import torch_npu.profiler as np_prof
    from torch_npu.profiler import ProfilerActivity
    print("\n== Suite A2 附测：Profiler 轮次差分校验 W=1 vs W=4 冷 load 每轮耗时 ==")
    for w, blk in ((1, 64), (1, 256), (4, 256)):
        kw = H.launch_kwargs("simt", 1, num_warps=w)
        H.set_tag(f"a2_prof_ld/W{w}/E{blk}")
        sl = H.Slicer("cold")
        for _ in range(3):
            for r in (1, 32):
                a2_prof_load_rounds[(1,)](sl.get(r * blk, torch.float32), sl.get(blk, torch.float32), r, BLOCK=blk, **kw)
            torch.npu.synchronize()
        trace = Path(tempfile.mkdtemp(prefix="a2_prof_"))
        with np_prof.profile(activities=[ProfilerActivity.NPU],
                             on_trace_ready=np_prof.tensorboard_trace_handler(str(trace))):
            for _ in range(8):
                for r in (1, 32):
                    a2_prof_load_rounds[(1,)](sl.get(r * blk, torch.float32), sl.get(blk, torch.float32), r, BLOCK=blk, **kw)
                torch.npu.synchronize()
        durs = []
        for f in sorted(trace.rglob("kernel_details.csv")):
            with open(f) as fh:
                durs += [float(row["Duration(us)"]) for row in csv.DictReader(fh)
                         if (row.get("Name") or "").startswith("a2_prof_load_rounds")]
        shutil.rmtree(trace, ignore_errors=True)
        if len(durs) == 16:
            d1, d32 = statistics.median(durs[0::2]), statistics.median(durs[1::2])
            per_ns = (d32 - d1) * 1000.0 / 31.0
            print(f"  W={w} bytes={blk*4:>4d}B (I={blk//(32*w)}): prof(r=1)={d1:.2f}us  prof(r=32)={d32:.2f}us  -> {per_ns:.1f} ns/iter", flush=True)


def analyze(rows, last):
    ok = [r for r in rows if r.get("status") == "ok" and r.get("pass_idx") == last]
    print(f"\n== Suite A2: SIMT F=1 Load 主网格（pass={last}，fp32，g=1，单位 ns）==")
    for res in ("cold", "hot"):
        for mk in ("none", "dyn"):
            grid = {}
            regs = {}
            for r in ok:
                if r.get("group") == "main" and r["residency"] == res and r["mask"] == mk:
                    grid.setdefault(r["W"], {})[r["I"]] = r["ppmax_ns"]
                    regs[(r["W"], r["I"])] = (r.get("used_regs"), r.get("stack_bytes"))
            if not grid:
                continue
            print(f"\n  [{res} | mask={mk}]")
            print(f"  {'W':>3s} | " + "  ".join(f"{'I='+str(iv)+' (ns/regs/stk)':>22s}" for iv in IS_FULL))
            for w in sorted(grid):
                cells = []
                for iv in IS_FULL:
                    v = grid[w].get(iv)
                    rg, st = regs.get((w, iv), (None, None))
                    if v is None:
                        cells.append(f"{'-':>22s}")
                    else:
                        sp = f"!{st}B" if (st and st > 0) else "0B"
                        cells.append(f"{v:>7.1f} ({rg}r/{sp})".rjust(22))
                print(f"  {w:>3d} | " + "  ".join(cells))

    dt_rows = [r for r in ok if r.get("group") == "dtype"]
    if dt_rows:
        print("\n== Suite A2: SIMT Load dtype 对照（cold, unmasked, 同字节）==")
        by_dt = {}
        ref = {(r["W"], r["bytes"]): r["ppmax_ns"] for r in ok if r.get("group") == "main" and r["residency"] == "cold" and r["mask"] == "none"}
        for r in dt_rows:
            by_dt.setdefault((r["W"], r["bytes"]), {})[r["dtype"]] = (r["ppmax_ns"], r.get("used_regs"), r.get("stack_bytes"))
        for (w, nb), m in sorted(by_dt.items()):
            r32 = ref.get((w, nb))
            parts = [f"fp32={r32:.1f}" if r32 else "fp32=-"]
            for dname in ("int8", "fp16", "bf16", "int64"):
                if dname in m:
                    v, rg, st = m[dname]
                    rat = f"({v/r32:.2f}x)" if r32 else ""
                    parts.append(f"{dname}={v:.1f}{rat}[{rg}r/{st}B]")
            print(f"  W={w:>2d} {nb:>5d}B: " + "  ".join(parts))

    r2d = [r for r in ok if r.get("group") == "stride2d"]
    if r2d:
        print("\n== Suite A2: SIMT Load 2D runtime-stride (c2) 对照 1D（cold, unmasked）==")
        ref = {(r["W"], r["bytes"]): r["ppmax_ns"] for r in ok if r.get("group") == "main" and r["residency"] == "cold" and r["mask"] == "none"}
        by2 = {}
        for r in r2d:
            by2.setdefault((r["W"], r["shape_2d"], r["bytes"]), {})[r["stride_kind"]] = (r["ppmax_ns"], r.get("used_regs"))
        for (w, sh, nb), m in sorted(by2.items()):
            r1 = ref.get((w, nb))
            adj = m.get("row2d_adj")
            gap = m.get("row2d_gap")
            s_adj = f"{adj[0]:.1f}({adj[0]/r1:.2f}x,{adj[1]}r)" if (adj and r1) else "-"
            s_gap = f"{gap[0]:.1f}({gap[0]/r1:.2f}x,{gap[1]}r)" if (gap and r1) else "-"
            print(f"  W={w:>2d} {sh:<7s} ({nb:>5d}B): 1D={r1 if r1 else 0:>7.1f}  2d_adj={s_adj:<20s}  2d_gap={s_gap}")


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="Suite A2: SIMT F=1 Load 基准"))
    args = ap.parse_args()
    ctx = H.begin(args, EXP)
    ws = WS_QUICK if args.quick else WS_FULL
    is_list = IS_QUICK if args.quick else IS_FULL

    dt_specs = [(4, 4096), (64, 32768)] if args.quick else [(4, 4096), (16, 16384), (64, 32768)]
    s2d_specs = [(4, 16, 64), (64, 64, 64)] if args.quick else [
        (4, 16, 16), (4, 16, 64), (4, 64, 16), (16, 64, 64), (64, 64, 64), (64, 128, 64),
    ]

    rows, rates, health = [], [], []
    for p in range(ctx["passes"]):
        h_pre, rate = C.canary_check(need_simt_rate=True, pass_idx=p, where="pre")
        health.append(h_pre)
        if isinstance(rate, dict) and "rate_med" in rate:
            rates.append(rate)

        # 主网格
        for res in ("cold", "hot"):
            for w in ws:
                run = H.Runner("simt", 1, num_warps=w, n_launch=args.n_launch, warmup=args.warmup,
                               residency=res, rate=rate, exp=EXP)
                for iv in is_list:
                    blk = 32 * w * iv
                    nb = blk * 4
                    for mk in ("none", "dyn"):
                        run.run(
                            a2_simt_load,
                            lambda tb, sl, b=blk: (sl.get(b, torch.float32), sl.get(b, torch.float32), tb, b),
                            tag=f"main/{res}/W{w}/I{iv}/{mk}",
                            constexpr={"BLOCK": blk, "MASK_KIND": mk},
                            pass_idx=p, group="main", op="load", dtype="fp32",
                            bytes=nb, elements=blk, W=w, I=iv, mask=mk,
                        )
                rows += run.rows

        # dtype 抽检 (cold, unmasked)
        for w, nb in dt_specs:
            run = H.Runner("simt", 1, num_warps=w, n_launch=args.n_launch, warmup=args.warmup,
                           residency="cold", rate=rate, exp=EXP)
            for dname in ("int8", "fp16", "bf16", "int64"):
                dt = H.dtype_of(dname)
                es = torch.tensor([], dtype=dt).element_size()
                blk = nb // es
                run.run(
                    a2_simt_load,
                    lambda tb, sl, b=blk, d_=dt: (sl.get(b, d_), sl.get(b, d_), tb, b),
                    tag=f"dtype/W{w}/b{nb}/{dname}",
                    constexpr={"BLOCK": blk, "MASK_KIND": "none"},
                    pass_idx=p, group="dtype", op="load", dtype=dname,
                    bytes=nb, elements=blk, W=w, I=blk // (32 * w), mask="none",
                )
            rows += run.rows

        # 2D runtime-stride 抽检 (cold, unmasked)
        for w, md, nd in s2d_specs:
            ne = md * nd
            nb = ne * 4
            sh = f"{md}x{nd}"
            run = H.Runner("simt", 1, num_warps=w, n_launch=args.n_launch, warmup=args.warmup,
                           residency="cold", rate=rate, exp=EXP)
            for skind, sm in (("row2d_adj", nd), ("row2d_gap", nd + 128)):
                run.run(
                    a2_simt_load_2d,
                    lambda tb, sl, ns=md * sm, no=ne, s_=sm: (sl.get(ns, torch.float32), sl.get(no, torch.float32), tb, s_),
                    tag=f"2d/W{w}/{sh}/{skind}",
                    constexpr={"M": md, "N": nd},
                    pass_idx=p, group="stride2d", op="load", dtype="fp32",
                    bytes=nb, elements=ne, W=w, I=ne // (32 * w), shape_2d=sh, stride_kind=skind,
                )
            rows += run.rows

        h_post, _ = C.canary_check(need_simt_rate=False, pass_idx=p, where="post")
        health.append(h_post)

    run_w1_prof_verify(ctx["dry_run"])
    if not ctx["dry_run"]:
        C.report_repeatability(rows, ctx["passes"])
        analyze(H.best_rows(rows, ctx["passes"]), ctx["passes"] - 1)
    ctx["health"] = health
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
