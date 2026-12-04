"""E6: SIMD AutoBlockify 探针无偏性验证 + 2D 行连续(runtime stride, c2类) 对比 1D 连续。

Part A（SIMD AutoBlockify 探针偏差核对）：
  用 torch_npu.profiler 测完全相同的 SIMD 循环 kernel（k=1 vs k=32 差分，抵消 launch 开销）：
    - no_clk  : 不含 SYS_CNT 内联汇编（AutoBlockify 正常开启）
    - with_clk: 含 SYS_CNT 内联汇编（AutoBlockify 被黑名单关闭，与我们所有探针一致）
  检查 bytes ∈ {4096, 16384, 65536} × grid ∈ {1, 56} 下两者单轮耗时差异与编译标志。

Part B（2D 行连续 + runtime 行 stride，对应普查 c2 类）：
  对比同总字节的 3 种访问方式（grid=1）：
    1. flat_1d    : 1D 连续 [M*N]
    2. row2d_adj  : 2D [M, N]，runtime stride_m = N（物理相邻，但编译期未知 stride）
    3. row2d_gap  : 2D [M, N]，runtime stride_m = N + 128（行间有 512B 间隔，行内连续）
  形状 (M, N) ∈ {(16, 16)=1KB, (64, 16)=4KB, (16, 64)=4KB, (64, 64)=16KB}，
  测 SIMD 与 SIMT（W=4 / W=16），op ∈ {load, store}。

用法：
  python e_audit/e06_autoblockify_and_2d.py [--passes 3] [--quick] [--dry-run]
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

EXP = "e06_autoblockify_and_2d"


# ---- Part A: AutoBlockify bias check (profiler diff) ----
@triton.jit(do_not_specialize=["k"])
def e06_simd_noclk(X, OUT, k, E: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, E)
    acc = tl.zeros([E], dtype=tl.float32)
    for i in range(k):
        acc += tl.load(X + (pid * k + i) * E + lane)
    tl.store(OUT + pid * E + lane, acc)


@triton.jit(do_not_specialize=["k"])
def e06_simd_withclk(X, OUT, TIME, k, E: tl.constexpr):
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
    tl.store(OUT + pid * E + lane, acc)
    tl.store(TIME + pid * 16 + 1, t1)


# ---- Part B: 1D vs 2D runtime-stride row-contiguous ----
@triton.jit
def e06_1d_load(X, OUT, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    x = tl.load(X + offs)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit
def e06_1d_store(D, TIME, BLOCK: tl.constexpr):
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


@triton.jit(do_not_specialize=["stride_m"])
def e06_2d_load(X, OUT, TIME, stride_m, M: tl.constexpr, N: tl.constexpr):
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


@triton.jit(do_not_specialize=["stride_m"])
def e06_2d_store(D, TIME, stride_m, M: tl.constexpr, N: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, M)[:, None]
    rn = tl.arange(0, N)[None, :]
    offs = pid * M * stride_m + rm * stride_m + rn
    v = (rm * N + rn + 1).to(tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    tl.store(D + offs, v)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


def run_part_a_autoblockify(dry_run, quick):
    print("\n== E6 Part A: SIMD AutoBlockify 探针无偏性检查（profiler k=1 vs k=16 差分）==")
    sizes = [4096, 16384] if quick else [4096, 16384, 65536]
    grids = [1, 56]
    k_hi = 16
    if dry_run:
        for nb in sizes:
            e = nb // 4
            for name, fn, has_tb in (("no_clk", e06_simd_noclk, False), ("with_clk", e06_simd_withclk, True)):
                tag = f"e06_ab/{name}/b{nb}"
                H.set_tag(tag)
                args = (torch.float32, torch.float32, torch.int64, k_hi) if has_tb else (torch.float32, torch.float32, k_hi)
                fn.warmup(*args, grid=(1,), E=e, compile_mode="simd")
                cs = H.last_compiles(tag)
                abl = cs[-1]["auto_blockify_loop"] if cs else None
                print(f"  [dry] {tag:<26s} auto_blockify_loop={abl}", flush=True)
        return

    import torch_npu.profiler as np_prof
    from torch_npu.profiler import ProfilerActivity

    for g in grids:
        tb = H.time_buffer(g)
        for nb in sizes:
            e = nb // 4
            res_pair = {}
            for name, fn, has_tb in (("no_clk", e06_simd_noclk, False), ("with_clk", e06_simd_withclk, True)):
                tag = f"e06_ab/{name}/g{g}/b{nb}"
                H.set_tag(tag)
                sl = H.Slicer("cold")
                for _ in range(3):
                    for k in (1, k_hi):
                        x, o = sl.get(g * k * e, torch.float32), sl.get(g * e, torch.float32)
                        if has_tb:
                            fn[(g,)](x, o, tb, k, E=e, compile_mode="simd")
                        else:
                            fn[(g,)](x, o, k, E=e, compile_mode="simd")
                    torch.npu.synchronize()
                cs = H.last_compiles(tag)
                abl = cs[-1]["auto_blockify_loop"] if cs else None

                trace = Path(tempfile.mkdtemp(prefix="e06_ab_"))
                with np_prof.profile(activities=[ProfilerActivity.NPU],
                                     on_trace_ready=np_prof.tensorboard_trace_handler(str(trace))):
                    for _ in range(8):
                        for k in (1, k_hi):
                            x, o = sl.get(g * k * e, torch.float32), sl.get(g * e, torch.float32)
                            if has_tb:
                                fn[(g,)](x, o, tb, k, E=e, compile_mode="simd")
                            else:
                                fn[(g,)](x, o, k, E=e, compile_mode="simd")
                        torch.npu.synchronize()
                durs = []
                for f in sorted(trace.rglob("kernel_details.csv")):
                    with open(f) as fh:
                        durs += [float(row["Duration(us)"]) for row in csv.DictReader(fh)
                                 if (row.get("Name") or "").startswith(fn.__name__)]
                shutil.rmtree(trace, ignore_errors=True)
                if len(durs) == 16:
                    d1, d16 = statistics.median(durs[0::2]), statistics.median(durs[1::2])
                    per_ns = (d16 - d1) * 1000.0 / (k_hi - 1)
                    res_pair[name] = (per_ns, abl, d1, d16)
            if "no_clk" in res_pair and "with_clk" in res_pair:
                p0, abl0, _, _ = res_pair["no_clk"]
                p1, abl1, _, _ = res_pair["with_clk"]
                diff = (p1 - p0) / p0 * 100.0 if p0 > 0 else 0.0
                print(f"  g={g:>2d} {nb:>6d}B: no_clk(abl={abl0})={p0:>7.1f} ns/it  "
                      f"with_clk(abl={abl1})={p1:>7.1f} ns/it  diff={diff:+.1f}%", flush=True)


def analyze_b(rows, last):
    ok = [r for r in rows if r.get("status") == "ok" and r.get("pass_idx") == last]
    print(f"\n== E6 Part B: 2D 行连续(runtime stride) vs 1D 连续（pass={last}，grid=1，单位 ns）==")
    by = {}
    for r in ok:
        w = int(r["num_warps"]) if r["mode"] == "simt" else 0
        key = (r["mode"], w, r["op"], r["shape_2d"], r["bytes"])
        by.setdefault(key, {})[r["stride_kind"]] = r["ppmax_ns"]
    print(f"  {'mode':<4s} {'W':>2s} {'op':<5s} {'shape':<7s} {'bytes':>6s} | {'flat_1d':>9s} {'2d_adj':>9s} {'adj/1d':>7s} {'2d_gap':>9s} {'gap/1d':>7s}")
    for key in sorted(by):
        mode, w, op, sh, nb = key
        m = by[key]
        f1, f2, f3 = m.get("flat_1d"), m.get("row2d_adj"), m.get("row2d_gap")
        r2 = f"{f2/f1:.2f}x" if (f1 and f2) else "-"
        r3 = f"{f3/f1:.2f}x" if (f1 and f3) else "-"
        f9 = lambda x: f"{x:>9.1f}" if x is not None else f"{'-':>9s}"
        print(f"  {mode:<4s} {w:>2d} {op:<5s} {sh:<7s} {nb:>6d} | {f9(f1)} {f9(f2)} {r2:>7s} {f9(f3)} {r3:>7s}")


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="E6 SIMD AutoBlockify与2D runtime stride"))
    args = ap.parse_args()
    ctx = H.begin(args, EXP)

    run_part_a_autoblockify(ctx["dry_run"], args.quick)

    shapes = [(64, 16, 4), (16, 64, 4)] if args.quick else [
        (16, 16, 4),   # 1KB (W=4, I=2)
        (64, 16, 4),   # 4KB (W=4, I=8) — 短行 64B × 64 行
        (16, 64, 4),   # 4KB (W=4, I=8) — 长行 256B × 16 行
        (64, 64, 16),  # 16KB (W=16, I=8) — 256B × 64 行
    ]

    rows, rates = [], []
    for p in range(ctx["passes"]):
        rate = H.calibrate_rate("load", 1, num_warps=4, residency="cold")
        rate["pass_idx"] = p
        rates.append(rate)
        if not args.dry_run:
            print(f"  [rate pass={p} g=1] med={rate['rate_med']:.1f} win/prof={rate['win_over_prof']:.3f}", flush=True)

        for mode in ("simd", "simt"):
            for m_dim, n_dim, w in shapes:
                ne = m_dim * n_dim
                nb = ne * 4
                sh = f"{m_dim}x{n_dim}"
                run = H.Runner(mode, 1, num_warps=w, n_launch=args.n_launch, warmup=args.warmup,
                               residency=args.residency, rate=rate if mode == "simt" else None, exp=EXP)
                for op in ("load", "store"):
                    # 1. flat_1d
                    if op == "load":
                        run.run(e06_1d_load, lambda tb, sl, n=ne: (sl.get(n, torch.float32), sl.get(n, torch.float32), tb),
                                tag=f"B/{mode}/W{w}/{op}/{sh}/flat_1d", constexpr={"BLOCK": ne},
                                pass_idx=p, op=op, bytes=nb, shape_2d=sh, stride_kind="flat_1d")
                    else:
                        run.run(e06_1d_store, lambda tb, sl, n=ne: (sl.get(n, torch.float32), tb),
                                tag=f"B/{mode}/W{w}/{op}/{sh}/flat_1d", constexpr={"BLOCK": ne},
                                pass_idx=p, op=op, bytes=nb, shape_2d=sh, stride_kind="flat_1d")
                    # 2. row2d_adj (stride_m = N) & 3. row2d_gap (stride_m = N + 128)
                    for skind, sm in (("row2d_adj", n_dim), ("row2d_gap", n_dim + 128)):
                        nsrc = m_dim * sm
                        if op == "load":
                            run.run(e06_2d_load,
                                    lambda tb, sl, ns=nsrc, no=ne, s_=sm: (sl.get(ns, torch.float32), sl.get(no, torch.float32), tb, s_),
                                    tag=f"B/{mode}/W{w}/{op}/{sh}/{skind}", constexpr={"M": m_dim, "N": n_dim},
                                    pass_idx=p, op=op, bytes=nb, shape_2d=sh, stride_kind=skind)
                        else:
                            run.run(e06_2d_store,
                                    lambda tb, sl, ns=nsrc, s_=sm: (sl.get(ns, torch.float32), tb, s_),
                                    tag=f"B/{mode}/W{w}/{op}/{sh}/{skind}", constexpr={"M": m_dim, "N": n_dim},
                                    pass_idx=p, op=op, bytes=nb, shape_2d=sh, stride_kind=skind)
                rows += run.rows

    if not ctx["dry_run"]:
        analyze_b(H.best_rows(rows, ctx["passes"]), ctx["passes"] - 1)
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
