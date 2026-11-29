"""E5: SIMT 高 Warp(W=8/16) 计算重叠 + 修复后的多流循环深度 + W=1 store 真实窗口/排空测法。

Part A（SIMT W ∈ {4, 8, 16} 计算叠加，补全 S8）：
  I=8 固定（4KB@W4, 8KB@W8, 16KB@W16），k=16，C ∈ {0, 4, 16, 64}，
  检验高 warp 驻留是否能让 SIMT 从"相加"转为"部分/完全重叠"。

Part B（修复 diag_loop_depth 的多流循环深度）：
  正确分配每个流 X0..X3 独立的 k * E 切片（零越界、零地址别名、100% 冷数据），do_not_specialize=["k"]。
  测 NL ∈ {1, 2, 4} × k ∈ {1, 4, 16}：SIMD 1KB/4KB，SIMT (4KB@W4, 16KB@W16)。

Part C（W=1 store 真实代价测法）：
  对比 W ∈ {1, 2, 4} 在 bytes ∈ {256, 512, 1024}（满足 1<=I<=8）下的：
    1. issue（带 debug_barrier，复现 W=1 塌陷 ~55ns）
    2. sus8 & sus32（背靠背 K=8 / K=32 store，(T32-T8)/24 测稳态每条 store）
    3. readback + load_ref_hot（drain_est = readback - load_ref_hot，不依赖 barrier 的落盘上界）
    4. profiler 轮次差分（rounds=1 vs rounds=64，绕开时钟窗口，直接测 W=1/W=4 真实端到端单轮 store）

用法：
  python e_audit/e05_simt_highw_w1store.py [--passes 3] [--quick] [--dry-run]
"""
import argparse
import csv
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
import ldst_common as H  # noqa: E402
from ldst_common import clk  # noqa: E402

EXP = "e05_simt_highw_w1store"


# ---- Part A: S8-style compute overlap ----
@triton.jit
def e05_chain(y, C: tl.constexpr):
    for _ in tl.static_range(C):
        y = y * (1.0 - y)
    return y


@triton.jit(do_not_specialize=["k"])
def e05_comp_only(X, OUT, TIME, k, E: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, E)
    y0 = tl.load(X + lane) * 0.5 + 0.25
    acc = tl.zeros([E], dtype=tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    for i in range(k):
        acc += e05_chain(y0 + 0.001 * i, C)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + pid, tl.sum(acc, axis=0))
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit(do_not_specialize=["k"])
def e05_load_only(X, OUT, TIME, k, E: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, E)
    acc = tl.zeros([E], dtype=tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    for i in range(k):
        acc += tl.load(X + (pid * k + i) * E + lane)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + pid, tl.sum(acc, axis=0))
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit(do_not_specialize=["k"])
def e05_full(X, OUT, TIME, k, E: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, E)
    acc = tl.zeros([E], dtype=tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    for i in range(k):
        acc += e05_chain(tl.load(X + (pid * k + i) * E + lane), C)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + pid, tl.sum(acc, axis=0))
    tl.store(TIME + pid * 16 + 1, t1)


# ---- Part B: Clean multi-stream loop depth ----
@triton.jit(do_not_specialize=["k"])
def e05_multistream(X0, X1, X2, X3, OUT, TIME, k, E: tl.constexpr, NL: tl.constexpr):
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


# ---- Part C: W=1 store semantics ----
@triton.jit
def e05_st_issue(D, TIME, BLOCK: tl.constexpr):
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


@triton.jit
def e05_st_sus(D, TIME, BLOCK: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * K * BLOCK + tl.arange(0, BLOCK)
    v = (offs + 1).to(tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    for j in tl.static_range(K):
        tl.store(D + j * BLOCK + offs, v)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit
def e05_st_readback(D, OUT, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = (offs + 1).to(tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    tl.store(D + offs, v)
    x = tl.load(D + offs)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit
def e05_ld_hot(D, OUT, WARM, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    w = tl.load(D + offs)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    x = tl.load(D + offs)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)
    tl.store(WARM + offs, w)
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit(do_not_specialize=["rounds"])
def e05_prof_store_rounds(D, rounds, BLOCK: tl.constexpr):
    """纯 profiler 轮次差分：每轮写不同冷地址（不依赖 clock64 与 debug_barrier 窗口）。"""
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    v = (lane + 1).to(tl.float32)
    for r in range(rounds):
        tl.store(D + (pid * rounds + r) * BLOCK + lane, v + r * 0.01)


def run_prof_w1_check(dry_run):
    """用 torch_npu.profiler 实测 W=1 vs W=2 vs W=4 在 1024B/256B 下 rounds=1 vs rounds=64 的单轮 store 真实耗时。"""
    if dry_run:
        return
    import torch_npu.profiler as np_prof
    from torch_npu.profiler import ProfilerActivity
    print("\n== E5 Part C 附测：Profiler 轮次差分（无 clock64，测 W=1/2/4 真实每轮冷 store）==")
    for nb, ws in ((256, [1, 2]), (1024, [1, 2, 4])):
        blk = nb // 4
        for w in ws:
            kw = H.launch_kwargs("simt", 1, num_warps=w)
            H.set_tag(f"e05_prof_st/W{w}/b{nb}")
            sl = H.Slicer("cold")
            for _ in range(3):
                for r in (1, 64):
                    e05_prof_store_rounds[(1,)](sl.get(r * blk, torch.float32), r, BLOCK=blk, **kw)
                torch.npu.synchronize()
            trace = Path(tempfile.mkdtemp(prefix="e05_prof_"))
            with np_prof.profile(activities=[ProfilerActivity.NPU],
                                 on_trace_ready=np_prof.tensorboard_trace_handler(str(trace))):
                for _ in range(8):
                    for r in (1, 64):
                        e05_prof_store_rounds[(1,)](sl.get(r * blk, torch.float32), r, BLOCK=blk, **kw)
                    torch.npu.synchronize()
            durs = []
            for f in sorted(trace.rglob("kernel_details.csv")):
                with open(f) as fh:
                    durs += [float(row["Duration(us)"]) for row in csv.DictReader(fh)
                             if (row.get("Name") or "").startswith("e05_prof_store_rounds")]
            shutil.rmtree(trace, ignore_errors=True)
            if len(durs) == 16:
                d1 = statistics.median(durs[0::2])
                d64 = statistics.median(durs[1::2])
                per_ns = (d64 - d1) * 1000.0 / 63.0
                print(f"  bytes={nb:>4d}B W={w} (I={blk//(32*w)}): prof(r=1)={d1:.2f}us  prof(r=64)={d64:.2f}us  "
                      f"-> real_per_store={per_ns:.1f} ns", flush=True)
            else:
                print(f"  bytes={nb:>4d}B W={w}: csv rows={len(durs)} (expected 16)", flush=True)


def analyze(rows, last):
    ok = [r for r in rows if r.get("status") == "ok" and r.get("pass_idx") == last]

    print(f"\n== E5 Part A: SIMT W ∈ {{4,8,16}} 计算叠加（pass={last}，k=16，单位 ns）==")
    pa = {}
    for r in ok:
        if r.get("group") == "partA":
            pa.setdefault((r["num_warps"], r["bytes"]), {}).setdefault(r["kind"], {})[r["C"]] = r["ppmax_ns"]
    for (w, nb), m in sorted(pa.items()):
        lo = m.get("load_only", {}).get(0)
        co = m.get("compute_only", {})
        fu = m.get("full", {})
        print(f"  [SIMT W={w} {nb}B] T_load={lo:.1f} ns" if lo else f"  [SIMT W={w} {nb}B]")
        for C in sorted(fu):
            if lo and C in co and 0 in co:
                p_add = lo + (co[C] - co[0])
                p_ovl = max(lo, co[C])
                ea = (fu[C] - p_add) / fu[C] * 100
                eo = (fu[C] - p_ovl) / fu[C] * 100
                print(f"    C={C:>2d}: full={fu[C]:>8.1f}  comp={co[C]:>8.1f}  P_add={p_add:>8.1f}({ea:+.1f}%)  "
                      f"P_ovl={p_ovl:>8.1f}({eo:+.1f}%)")

    print(f"\n== E5 Part B: 干净多流循环深度 NL ∈ {{1,2,4}}（pass={last}，grid=1，单位 ns）==")
    pb = {}
    for r in ok:
        if r.get("group") == "partB":
            w = int(r["num_warps"]) if r["mode"] == "simt" else 0
            pb.setdefault((r["mode"], w, r["bytes"], r["NL"]), {})[r["k"]] = r["ppmax_ns"]
    b_slope = {}
    for key in sorted(pb):
        mode, w, nb, nl = key
        pts = pb[key]
        if 4 in pts and 16 in pts:
            b = (pts[16] - pts[4]) / 12.0
            b_slope[(mode, w, nb, nl)] = b
            k1 = pts.get(1, 0.0)
            ref = b_slope.get((mode, w, nb, 1))
            ratio = (b / ref) if ref else 1.0
            print(f"  {mode:<4s} W={w:<2d} {nb:>5d}B NL={nl}: k1={k1:>7.1f}  k4={pts[4]:>8.1f}  k16={pts[16]:>9.1f}  "
                  f"b={(b):>7.1f} ns/iter ({ratio:.2f}x vs NL=1)")

    print(f"\n== E5 Part C: W=1/2/4 store 语义与 W=1 塌陷核对（pass={last}，grid=1，单位 ns）==")
    pc = {}
    for r in ok:
        if r.get("group") == "partC":
            pc.setdefault((r["bytes"], r["num_warps"]), {})[r["kind"]] = r["ppmax_ns"]
    print(f"  {'bytes':>5s} {'W':>2s} {'I':>2s} | {'issue':>8s} {'sus8/8':>8s} {'(s32-s8)/24':>11s} {'readback':>9s} {'ld_hot':>8s} {'drain_est':>9s}")
    for (nb, w), m in sorted(pc.items()):
        iss = m.get("issue")
        s8 = m.get("sus8")
        s32 = m.get("sus32")
        rb = m.get("readback")
        lh = m.get("ld_hot")
        sus_step = (s32 - s8) / 24.0 if (s32 is not None and s8 is not None) else None
        drain = (rb - lh) if (rb is not None and lh is not None) else None
        f8 = lambda x: f"{x:>8.1f}" if x is not None else f"{'-':>8s}"
        s_step = f"{sus_step:>11.1f}" if sus_step is not None else f"{'-':>11s}"
        print(f"  {nb:>5d} {w:>2d} {nb//(128*w):>2d} | {f8(iss)} {f8(s8/8 if s8 else None)} "
              f"{s_step} {f8(rb)} {f8(lh)} {f8(drain)}")


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="E5 SIMT高W计算重叠+多流深度+W1store"))
    args = ap.parse_args()
    ctx = H.begin(args, EXP)

    cs = [0, 4, 16] if args.quick else [0, 4, 16, 64]
    ws_a = [4, 16] if args.quick else [4, 8, 16]
    ks_b = [4] if args.dry_run else [1, 4, 16]

    rows, rates = [], []
    for p in range(ctx["passes"]):
        rate = H.calibrate_rate("load", 1, num_warps=4, residency="cold")
        rate["pass_idx"] = p
        rates.append(rate)
        if not args.dry_run:
            print(f"  [rate pass={p} g=1] med={rate['rate_med']:.1f} win/prof={rate['win_over_prof']:.3f}", flush=True)

        # Part A: SIMT W=4, 8, 16 compute overlap
        for w in ws_a:
            e = 8 * 32 * w
            run = H.Runner("simt", 1, num_warps=w, n_launch=args.n_launch, warmup=args.warmup,
                           residency=args.residency, rate=rate, exp=EXP)
            mk = lambda e_=e: (lambda tb, sl: (sl.get(16 * e_, torch.float32), sl.get(1, torch.float32), tb, 16))
            run.run(e05_load_only, mk(), tag=f"A/simt/W{w}/load_only/C0", constexpr={"E": e, "C": 0},
                    pass_idx=p, group="partA", kind="load_only", C=0, bytes=4 * e, I=8)
            for C in cs:
                run.run(e05_comp_only, mk(), tag=f"A/simt/W{w}/compute_only/C{C}", constexpr={"E": e, "C": C},
                        pass_idx=p, group="partA", kind="compute_only", C=C, bytes=4 * e, I=8)
                run.run(e05_full, mk(), tag=f"A/simt/W{w}/full/C{C}", constexpr={"E": e, "C": C},
                        pass_idx=p, group="partA", kind="full", C=C, bytes=4 * e, I=8)
            rows += run.rows

        # Part B: Clean multi-stream loop depth
        b_targets = [("simd", 4, 1024), ("simd", 4, 4096), ("simt", 4, 4096), ("simt", 16, 16384)]
        if args.quick:
            b_targets = [("simd", 4, 4096), ("simt", 4, 4096)]
        for mode, w, nb in b_targets:
            e = nb // 4
            run = H.Runner(mode, 1, num_warps=w, n_launch=args.n_launch, warmup=args.warmup,
                           residency=args.residency, rate=rate if mode == "simt" else None, exp=EXP)
            for nl in (1, 2, 4):
                for k in ks_b:
                    mk = lambda ke=k * e, e_=e, k_=k: (
                        lambda tb, sl: (sl.get(ke, torch.float32), sl.get(ke, torch.float32),
                                        sl.get(ke, torch.float32), sl.get(ke, torch.float32),
                                        sl.get(e_, torch.float32), tb, k_)
                    )
                    run.run(e05_multistream, mk(), tag=f"B/{mode}/W{w}/b{nb}/NL{nl}",
                            constexpr={"E": e, "NL": nl},
                            pass_idx=p, group="partB", bytes=nb, NL=nl, k=k,
                            I=(e // (32 * w)) if mode == "simt" else None)
            rows += run.rows

        # Part C: W=1/2/4 store semantics
        c_specs = [(256, 1), (256, 2), (512, 1), (512, 2), (512, 4), (1024, 1), (1024, 2), (1024, 4)]
        if args.quick:
            c_specs = [(256, 1), (1024, 1), (1024, 4)]
        for nb, w in c_specs:
            blk = nb // 4
            run = H.Runner("simt", 1, num_warps=w, n_launch=args.n_launch, warmup=args.warmup,
                           residency=args.residency, rate=rate, exp=EXP)
            run.run(e05_st_issue, lambda tb, sl, b=blk: (sl.get(b, torch.float32), tb),
                    tag=f"C/simt/W{w}/b{nb}/issue", constexpr={"BLOCK": blk},
                    pass_idx=p, group="partC", bytes=nb, kind="issue", I=blk // (32 * w))
            for kk, kname in ((8, "sus8"), (32, "sus32")):
                run.run(e05_st_sus, lambda tb, sl, n=kk * blk: (sl.get(n, torch.float32), tb),
                        tag=f"C/simt/W{w}/b{nb}/{kname}", constexpr={"BLOCK": blk, "K": kk},
                        pass_idx=p, group="partC", bytes=nb, kind=kname, K=kk, I=blk // (32 * w))
            run.run(e05_st_readback, lambda tb, sl, b=blk: (sl.get(b, torch.float32), sl.get(b, torch.float32), tb),
                    tag=f"C/simt/W{w}/b{nb}/readback", constexpr={"BLOCK": blk},
                    pass_idx=p, group="partC", bytes=nb, kind="readback", I=blk // (32 * w))
            run.run(e05_ld_hot, lambda tb, sl, b=blk: (sl.get(b, torch.float32), sl.get(b, torch.float32),
                                                       sl.get(b, torch.float32), tb),
                    tag=f"C/simt/W{w}/b{nb}/ld_hot", constexpr={"BLOCK": blk},
                    pass_idx=p, group="partC", bytes=nb, kind="ld_hot", I=blk // (32 * w))
            rows += run.rows

    run_prof_w1_check(ctx["dry_run"])
    if not ctx["dry_run"]:
        analyze(H.best_rows(rows, ctx["passes"]), ctx["passes"] - 1)
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
