"""Suite C (F=1): 循环域完整子场景稳态斜率与截距标定（Cold + Hot，含 W=64 + AutoBlockify 阈值核对）。

覆盖的循环域子场景：
  1. carry        : acc += tl.load(p)                          （纯 load 流水循环，等价独立循环）
  2. store_dep    : x = tl.load(p); tl.store(Y+p, x + 1.0)     （load + 依赖 store）
  3. store_only   : tl.store(Y+p, v + i*0.01)                  （纯 store 循环，无 load）
  4. red_max      : x = tl.load(p); s = max(s, tl.max(x))      （load + reduction，不预读 X[0]，i=0 也 100% 冷）
  5. dyn_mask_100 : x = tl.load(p, mask=lane<cut, other=0.0)   （循环内动态全 true mask，检查是否打断双缓冲/触发 fill）
  6. dyn_mask_50  : 同上但 cut = E//2                          （循环内动态半有效 mask）
  7. multi_ld2/4  : 每轮 2 条 / 4 条独立流 load                （各自独立分配 k*E，零别名）
  8. l1s2_diff/sm : 每轮 1 load + 2 store（异指针 Y0,Y1 vs 同指针 Y）
  9. loop_2d_c2   : 循环内 2D runtime-stride 行连续 load        （do_not_specialize=["k", "stride_m"]）

另附 Profiler (AutoBlockify=True) 核对：SIMD 16KB / 32KB / 64KB 的 carry & store_dep，
精确定位生产态 UB 双缓冲关闭阈值。

用法：
  python calibration_f1/suite_c_loop.py [--passes 3] [--quick] [--dry-run]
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

EXP = "cal_f1_c_loop"
KS_FULL = [1, 2, 4, 8, 16, 32]
KS_QUICK = [1, 2, 4, 16]


@triton.jit(do_not_specialize=["k", "cut"])
def c_loop_core(X, Y, OUT, TIME, k, cut, E: tl.constexpr, VARIANT: tl.constexpr):
    """VARIANT: 0=carry, 1=store_dep, 2=store_only, 3=red_max, 4=dyn_mask."""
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


@triton.jit(do_not_specialize=["k"])
def c_loop_multistream(X0, X1, X2, X3, OUT, TIME, k, E: tl.constexpr, NL: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, E)
    acc = tl.zeros([E], dtype=tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    for i in range(k):
        base = (pid * k + i) * E + lane
        if NL >= 1:
            acc += tl.load(X0 + base)
        if NL >= 2:
            acc += tl.load(X1 + base)
        if NL >= 3:
            acc += tl.load(X2 + base)
        if NL >= 4:
            acc += tl.load(X3 + base)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + pid * E + lane, acc)
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit(do_not_specialize=["k"])
def c_loop_l1s2(X, Y0, Y1, TIME, k, E: tl.constexpr, SAME_PTR: tl.constexpr):
    """每轮 1 load + 2 store：SAME_PTR=0 写异指针 Y0/Y1，SAME_PTR=1 写同指针 Y0 相邻块。"""
    pid = tl.program_id(0)
    lane = tl.arange(0, E)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    for i in range(k):
        base = (pid * k + i) * E + lane
        x = tl.load(X + base)
        if SAME_PTR == 0:
            tl.store(Y0 + base, x + 0.5)
            tl.store(Y1 + base, x + 1.5)
        else:
            b2 = (pid * k + i) * 2 * E + lane
            tl.store(Y0 + b2, x + 0.5)
            tl.store(Y0 + b2 + E, x + 1.5)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit(do_not_specialize=["k", "stride_m"])
def c_loop_2d_c2(X, OUT, TIME, k, stride_m, M: tl.constexpr, N: tl.constexpr):
    """循环内 2D runtime-stride 行连续 load（c2 类）。"""
    pid = tl.program_id(0)
    rm = tl.arange(0, M)[:, None]
    rn = tl.arange(0, N)[None, :]
    acc = tl.zeros([M, N], dtype=tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    for i in range(k):
        offs = (pid * k + i) * M * stride_m + rm * stride_m + rn
        acc += tl.load(X + offs)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + pid * M * N + rm * N + rn, acc)
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit(do_not_specialize=["k"])
def c_simd_noclk_prof(X, Y, OUT, k, E: tl.constexpr, DO_STORE: tl.constexpr):
    """不含 SYS_CNT 的生产态 SIMD 循环（AutoBlockify=True），用 profiler 核对 16/32/64KB 双缓冲阈值。"""
    pid = tl.program_id(0)
    lane = tl.arange(0, E)
    acc = tl.zeros([E], dtype=tl.float32)
    for i in range(k):
        base = (pid * k + i) * E + lane
        x = tl.load(X + base)
        if DO_STORE:
            tl.store(Y + base, x + 1.0)
        else:
            acc += x
    if not DO_STORE:
        tl.store(OUT + pid * E + lane, acc)


def run_simd_ub_cutoff_prof(dry_run, quick):
    print("\n== Suite C 附测：Profiler (AutoBlockify=True) 核对 SIMD 16/32/64KB 双缓冲阈值 ==")
    sizes = [16384, 65536] if quick else [16384, 32768, 65536]
    if dry_run:
        for nb in sizes:
            for ds in (0, 1):
                tag = f"c_prof_ab/b{nb}/ds{ds}"
                H.set_tag(tag)
                c_simd_noclk_prof.warmup(torch.float32, torch.float32, torch.float32, 16,
                                         grid=(1,), E=nb // 4, DO_STORE=ds, compile_mode="simd")
        return
    import torch_npu.profiler as np_prof
    from torch_npu.profiler import ProfilerActivity
    for nb in sizes:
        e = nb // 4
        for vname, ds in (("carry", 0), ("store_dep", 1)):
            tag = f"c_prof_ab/b{nb}/{vname}"
            H.set_tag(tag)
            sl = H.Slicer("cold")
            for _ in range(3):
                for k in (1, 16):
                    c_simd_noclk_prof[(1,)](sl.get(k * e, torch.float32), sl.get(k * e, torch.float32),
                                            sl.get(e, torch.float32), k, E=e, DO_STORE=ds, compile_mode="simd")
                torch.npu.synchronize()
            cs = H.last_compiles(tag)
            abl = cs[-1]["auto_blockify_loop"] if cs else None
            trace = Path(tempfile.mkdtemp(prefix="c_ab_"))
            with np_prof.profile(activities=[ProfilerActivity.NPU],
                                 on_trace_ready=np_prof.tensorboard_trace_handler(str(trace))):
                for _ in range(8):
                    for k in (1, 16):
                        c_simd_noclk_prof[(1,)](sl.get(k * e, torch.float32), sl.get(k * e, torch.float32),
                                                sl.get(e, torch.float32), k, E=e, DO_STORE=ds, compile_mode="simd")
                    torch.npu.synchronize()
            durs = []
            for f in sorted(trace.rglob("kernel_details.csv")):
                with open(f) as fh:
                    durs += [float(row["Duration(us)"]) for row in csv.DictReader(fh)
                             if (row.get("Name") or "").startswith("c_simd_noclk_prof")]
            shutil.rmtree(trace, ignore_errors=True)
            if len(durs) == 16:
                d1, d16 = statistics.median(durs[0::2]), statistics.median(durs[1::2])
                per_ns = (d16 - d1) * 1000.0 / 15.0
                print(f"  SIMD {nb:>5d}B {vname:<9s} (abl={abl}): prof(k=1)={d1:.2f}us  prof(k=16)={d16:.2f}us  -> b={per_ns:.1f} ns/iter", flush=True)


def analyze(rows, last):
    ok = [r for r in rows if r.get("status") == "ok" and r.get("pass_idx") == last]
    print(f"\n== Suite C: 循环域全子场景稳态斜率 b 与截距 a（pass={last}，g=1，单位 ns）==")
    data, regs = {}, {}
    for r in ok:
        w = int(r["num_warps"]) if r["mode"] == "simt" else 0
        key = (r["residency"], r["mode"], w, r["bytes"], r["variant"])
        data.setdefault(key, {})[r["k"]] = r["ppmax_ns"]
        if r.get("used_regs") is not None:
            regs[key] = (r["used_regs"], r.get("stack_bytes"))

    print(f"  {'res':<4s} {'mode':<4s} {'W':>2s} {'bytes':>6s} {'variant':<13s} | {'k=1':>8s} {'k=2':>8s} {'a':>8s} {'b(k>=4)':>8s} {'b/k1':>6s} {'regs':>8s}")
    for key in sorted(data):
        res, mode, w, nb, var = key
        pts = data[key]
        fit = C.fit_line([(k, y) for k, y in pts.items() if k >= 4])
        k1, k2 = pts.get(1), pts.get(2)
        a, b = (fit[0], fit[1]) if fit else (None, None)
        rat = (b / k1) if (b and k1) else None
        rg = regs.get(key)
        rs = f"{rg[0]}r/{rg[1]}B" if rg else "-"
        f8 = lambda x: f"{x:>8.1f}" if x is not None else f"{'-':>8s}"
        rat_s = f"{rat:>6.2f}" if rat else f"{'-':>6s}"
        print(f"  {res:<4s} {mode:<4s} {w:>2d} {nb:>6d} {var:<13s} | {f8(k1)} {f8(k2)} {f8(a)} {f8(b)} "
              f"{rat_s} {rs:>8s}")


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="Suite C: 循环域全子场景标定"))
    args = ap.parse_args()
    ctx = H.begin(args, EXP)
    ks_cold = [4] if args.dry_run else (KS_QUICK if args.quick else KS_FULL)
    ks_hot = [4] if args.dry_run else (KS_QUICK if args.quick else [1, 2, 4, 8, 16])

    simd_sizes = [4096, 16384] if args.quick else [1024, 4096, 16384, 32768, 65536]
    simt_pairs = [(4, 8), (16, 8), (64, 4)] if args.quick else [
        (2, 2), (2, 8), (4, 2), (4, 8), (8, 4), (16, 2), (16, 8), (32, 4), (64, 2), (64, 4),
    ]

    core_vars = [
        ("carry", 0, 1.0), ("store_dep", 1, 1.0), ("store_only", 2, 1.0),
        ("red_max", 3, 1.0), ("dyn_mask_100", 4, 1.0),
    ]

    rows, rates, health = [], [], []
    for p in range(ctx["passes"]):
        h_pre, rate = C.canary_check(need_simt_rate=True, pass_idx=p, where="pre")
        health.append(h_pre)
        if isinstance(rate, dict) and "rate_med" in rate:
            rates.append(rate)

        for res in ("cold", "hot"):
            ks = ks_cold if res == "cold" else ks_hot

            # C1: SIMD core variants
            run_s = H.Runner("simd", 1, n_launch=args.n_launch, warmup=args.warmup, residency=res, exp=EXP)
            for nb in simd_sizes:
                e = nb // 4
                for vname, vid, crat in core_vars:
                    cut = max(1, int(e * crat))
                    for k in ks:
                        run_s.run(
                            c_loop_core,
                            lambda tb, sl, ke=k * e, e_=e, k_=k, c_=cut: (
                                sl.get(ke, torch.float32), sl.get(ke, torch.float32), sl.get(e_, torch.float32), tb, k_, c_
                            ),
                            tag=f"{res}/simd/b{nb}/{vname}",
                            constexpr={"E": e, "VARIANT": vid},
                            pass_idx=p, bytes=nb, elements=e, variant=vname, k=k,
                        )
            # SIMD 扩展子场景（仅 cold 4KB 省时且足够标定机制）
            if res == "cold":
                e4 = 1024
                for k in ks:
                    run_s.run(
                        c_loop_core,
                        lambda tb, sl, ke=k * e4, k_=k: (sl.get(ke, torch.float32), sl.get(ke, torch.float32),
                                                         sl.get(e4, torch.float32), tb, k_, e4 // 2),
                        tag="cold/simd/b4096/dyn_mask_50", constexpr={"E": e4, "VARIANT": 4},
                        pass_idx=p, bytes=4096, elements=e4, variant="dyn_mask_50", k=k,
                    )
                    for nl in (2, 4):
                        run_s.run(
                            c_loop_multistream,
                            lambda tb, sl, ke=k * e4, k_=k: (sl.get(ke, torch.float32), sl.get(ke, torch.float32),
                                                             sl.get(ke, torch.float32), sl.get(ke, torch.float32),
                                                             sl.get(e4, torch.float32), tb, k_),
                            tag=f"cold/simd/b4096/multi_ld{nl}", constexpr={"E": e4, "NL": nl},
                            pass_idx=p, bytes=4096, elements=e4, variant=f"multi_ld{nl}", NL=nl, k=k,
                        )
                    for sp, sname in ((0, "l1s2_diff"), (1, "l1s2_same")):
                        run_s.run(
                            c_loop_l1s2,
                            lambda tb, sl, ke=k * e4, k_=k, m_=2 if sp else 1: (
                                sl.get(ke, torch.float32), sl.get(m_ * ke, torch.float32), sl.get(ke, torch.float32), tb, k_
                            ),
                            tag=f"cold/simd/b4096/{sname}", constexpr={"E": e4, "SAME_PTR": sp},
                            pass_idx=p, bytes=4096, elements=e4, variant=sname, k=k,
                        )
                    run_s.run(
                        c_loop_2d_c2,
                        lambda tb, sl, ke=k * e4, k_=k: (sl.get(ke, torch.float32), sl.get(e4, torch.float32), tb, k_, 64),
                        tag="cold/simd/b4096/loop_2d_c2", constexpr={"M": 16, "N": 64},
                        pass_idx=p, bytes=4096, elements=e4, variant="loop_2d_c2", shape_2d="16x64", k=k,
                    )
            rows += run_s.rows

            # C2: SIMT core variants (含 W=64)
            for w, iv in simt_pairs:
                e = 32 * w * iv
                nb = 4 * e
                run_t = H.Runner("simt", 1, num_warps=w, n_launch=args.n_launch, warmup=args.warmup,
                                 residency=res, rate=rate, exp=EXP)
                # hot 下只跑 carry + store_dep + red_max 避免耗时过长
                vlist = core_vars if res == "cold" else core_vars[:4]
                for vname, vid, crat in vlist:
                    cut = max(1, int(e * crat))
                    for k in ks:
                        run_t.run(
                            c_loop_core,
                            lambda tb, sl, ke=k * e, e_=e, k_=k, c_=cut: (
                                sl.get(ke, torch.float32), sl.get(ke, torch.float32), sl.get(e_, torch.float32), tb, k_, c_
                            ),
                            tag=f"{res}/simt/W{w}/b{nb}/{vname}",
                            constexpr={"E": e, "VARIANT": vid},
                            pass_idx=p, bytes=nb, elements=e, W=w, I=iv, variant=vname, k=k,
                        )
                # SIMT 扩展子场景 (cold: W=4 4KB, W=16 16KB, W=64 32KB)
                if res == "cold" and (w, iv) in ((4, 8), (16, 8), (64, 4)):
                    for k in ks:
                        for nl in (2, 4):
                            run_t.run(
                                c_loop_multistream,
                                lambda tb, sl, ke=k * e, e_=e, k_=k: (
                                    sl.get(ke, torch.float32), sl.get(ke, torch.float32),
                                    sl.get(ke, torch.float32), sl.get(ke, torch.float32),
                                    sl.get(e_, torch.float32), tb, k_
                                ),
                                tag=f"cold/simt/W{w}/b{nb}/multi_ld{nl}", constexpr={"E": e, "NL": nl},
                                pass_idx=p, bytes=nb, elements=e, W=w, I=iv, variant=f"multi_ld{nl}", NL=nl, k=k,
                            )
                        md = e // 64
                        run_t.run(
                            c_loop_2d_c2,
                            lambda tb, sl, ke=k * e, e_=e, k_=k: (
                                sl.get(ke, torch.float32), sl.get(e_, torch.float32), tb, k_, 64
                            ),
                            tag=f"cold/simt/W{w}/b{nb}/loop_2d_c2", constexpr={"M": md, "N": 64},
                            pass_idx=p, bytes=nb, elements=e, W=w, I=iv, variant="loop_2d_c2", shape_2d=f"{md}x64", k=k,
                        )
                rows += run_t.rows

        h_post, _ = C.canary_check(need_simt_rate=False, pass_idx=p, where="post")
        health.append(h_post)

    run_simd_ub_cutoff_prof(ctx["dry_run"], args.quick)
    if not ctx["dry_run"]:
        C.report_repeatability(rows, ctx["passes"])
        analyze(H.best_rows(rows, ctx["passes"]), ctx["passes"] - 1)
    ctx["health"] = health
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
