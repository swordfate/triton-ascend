"""E1: 修复后的循环稳态曲线 b(bytes) 与多核 HBM 读写共享带宽屋顶线验证。

修复了原 diag_loop_size.py 的三个致命 Bug：
  1. 正确分配 sl.get(grid * k * E, torch.float32)，杜绝越界导致的 L2-hot 污染；
  2. 添加 do_not_specialize=["k"]，确保 k=1..32 共用同一份运行时循环二进制；
  3. SIMT 标频统一在 grid=1 上完成，消除 grid=56 标频 -5%~10% 的系统偏差。

测试内容：
  - SIMD: bytes ∈ {1024, 4096, 16384, 65536} × grid ∈ {1, 56} × {carry, store}
  - SIMT (F=1): (bytes, W) ∈ {(1024, 4), (4096, 4), (4096, 16), (16384, 16)} × grid ∈ {1, 56} × {carry, store}
  - k ∈ {1, 2, 4, 8, 16, 32}（64KB@g56 上限 k=16 以保证 10 次 launch 总读取 < 1GB 池容量，100% 冷数据）

用法：
  python e_audit/e01_loop_bw.py [--passes 3] [--quick] [--dry-run]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
import ldst_common as H  # noqa: E402
from ldst_common import clk  # noqa: E402

EXP = "e01_loop_bw"
KS_FULL = [1, 2, 4, 8, 16, 32]
KS_QUICK = [1, 2, 4, 16]


@triton.jit(do_not_specialize=["k"])
def e01_loop_kernel(X, Y, OUT, TIME, k, E: tl.constexpr, VARIANT: tl.constexpr):
    """VARIANT: 0=carry(load-only), 1=store(load+store)."""
    pid = tl.program_id(0)
    lane = tl.arange(0, E)
    acc = tl.zeros([E], dtype=tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    for i in range(k):
        base = (pid * k + i) * E
        x = tl.load(X + base + lane)
        if VARIANT == 0:
            acc += x
        else:
            tl.store(Y + base + lane, x + 1.0)
    tl.debug_barrier()
    t1 = clk()
    if VARIANT == 0:
        tl.store(OUT + pid * E + lane, acc)
    tl.store(TIME + pid * 16 + 1, t1)


def fit_line(pts):
    xs = [x for x, _ in pts]
    if len(set(xs)) < 2:
        return None
    n = len(pts)
    sx, sy = sum(xs), sum(y for _, y in pts)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in pts)
    b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    a = (sy - b * sx) / n
    rmax = max(abs(y - (a + b * x)) for x, y in pts)
    return a, b, rmax


def make_args(nxy, nout, k):
    def f(tb, sl):
        return (sl.get(nxy, torch.float32), sl.get(nxy, torch.float32), sl.get(nout, torch.float32), tb, k)
    return f


def analyze(rows, last):
    data = {}
    res = {}
    for r in rows:
        if r.get("status") != "ok" or r.get("pass_idx") != last:
            continue
        w = int(r["num_warps"]) if r["mode"] == "simt" else 0
        key = (r["mode"], w, r["bytes"], r["grid"], r["variant"])
        data.setdefault(key, {})[r["k"]] = r["ppmax_ns"]
        if r.get("stack_bytes") is not None:
            res[key] = (r["stack_bytes"], r["used_regs"])

    print(f"\n== E1 循环稳态 b(bytes) 与 HBM 屋顶线分析（pass={last}，单位 ns，ppmax_ns）==")
    print(f"{'mode':<5s} {'W':>2s} {'bytes':>6s} {'g':>2s} {'var':<6s} | "
          f"{'k=1':>8s} {'k=2':>8s} {'k2-k1':>7s} | {'a':>8s} {'b(k>=4)':>8s} {'b/k1':>6s} {'BW(GB/s)':>9s} {'regs':>6s}")
    b_map = {}
    for key in sorted(data):
        mode, w, nb, g, var = key
        pts = data[key]
        fit = fit_line([(k, y) for k, y in pts.items() if k >= 4])
        k1 = pts.get(1)
        k2 = pts.get(2)
        d21 = (k2 - k1) if (k1 is not None and k2 is not None) else None
        a, b = (fit[0], fit[1]) if fit else (None, None)
        b_map[key] = b
        rw_bytes = nb * (2 if var == "store" else 1)
        bw = (g * rw_bytes / b) if (b and b > 0) else None  # bytes/ns == GB/s
        ratio = (b / k1) if (b and k1) else None
        reg_s = f"{res[key][1]}r/{res[key][0]}B" if key in res else "-"
        print(f"{mode:<5s} {w:>2d} {nb:>6d} {g:>2d} {var:<6s} | "
              f"{k1 if k1 else 0:>8.1f} {k2 if k2 else 0:>8.1f} {d21 if d21 is not None else 0:>7.1f} | "
              f"{a if a is not None else 0:>8.1f} {b if b is not None else 0:>8.1f} "
              f"{ratio if ratio else 0:>6.2f} {bw if bw else 0:>9.1f} {reg_s:>6s}")

    print("\n== g=56 vs g=1 放大倍数与屋顶线核对（假设 HBM 有效上限 1000 GB/s）==")
    seen = sorted({(m, w, nb, var) for (m, w, nb, _, var) in b_map})
    for m, w, nb, var in seen:
        b1 = b_map.get((m, w, nb, 1, var))
        b56 = b_map.get((m, w, nb, 56, var))
        if b1 and b56:
            rw = nb * (2 if var == "store" else 1)
            roof = max(b1, 56 * rw / 1000.0)
            err = (b56 - roof) / b56 * 100.0
            print(f"  {m:<4s} W={w:<2d} {nb:>6d}B {var:<5s}: b_g1={b1:>7.1f}  b_g56={b56:>7.1f} ({b56/b1:.2f}x)  "
                  f"roof(1TB/s)={roof:>7.1f}  err={err:+.1f}%  agg_BW={56*rw/b56:.0f} GB/s")


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="E1 循环稳态与多核带宽屋顶线"))
    ap.add_argument("--modes", nargs="+", choices=["simd", "simt"], default=["simd", "simt"])
    ap.add_argument("--grids", type=int, nargs="+", default=[1, 56])
    args = ap.parse_args()
    ctx = H.begin(args, EXP)
    ks_base = KS_QUICK if args.quick else KS_FULL
    if args.dry_run:
        ks_base = [4]

    configs = []
    simd_sizes = [1024, 4096, 16384] if args.quick else [1024, 4096, 16384, 65536]
    simt_pairs = [(4096, 4), (4096, 16)] if args.quick else [(1024, 4), (4096, 4), (4096, 16), (16384, 16)]

    for g in args.grids:
        if "simd" in args.modes:
            for nb in simd_sizes:
                ks = [k for k in ks_base if not (g >= 56 and nb >= 65536 and k > 16)]
                for vname, vid in (("carry", 0), ("store", 1)):
                    for k in ks:
                        configs.append(dict(mode="simd", w=4, nb=nb, g=g, variant=vname, vid=vid, k=k))
        if "simt" in args.modes:
            for nb, w in simt_pairs:
                for vname, vid in (("carry", 0), ("store", 1)):
                    for k in ks_base:
                        configs.append(dict(mode="simt", w=w, nb=nb, g=g, variant=vname, vid=vid, k=k))

    rows, rates = [], []
    for p in range(ctx["passes"]):
        rate = None
        if "simt" in args.modes:
            rate = H.calibrate_rate("load", 1, num_warps=4, residency="cold")
            rate["pass_idx"] = p
            rates.append(rate)
            if not args.dry_run:
                print(f"  [rate pass={p} g=1] med={rate['rate_med']:.1f} win/prof={rate['win_over_prof']:.3f}", flush=True)
        runners = {}
        for c in configs:
            rkey = (c["mode"], c["g"], c["w"])
            if rkey not in runners:
                runners[rkey] = H.Runner(c["mode"], c["g"], num_warps=c["w"], n_launch=args.n_launch,
                                         warmup=args.warmup, residency=args.residency,
                                         rate=rate if c["mode"] == "simt" else None, exp=EXP)
            e = c["nb"] // 4
            tag = (f"{c['mode']}/W{c['w']}/b{c['nb']}/g{c['g']}/{c['variant']}"
                   if c["mode"] == "simt" else f"{c['mode']}/b{c['nb']}/g{c['g']}/{c['variant']}")
            runners[rkey].run(
                e01_loop_kernel, make_args(c["g"] * c["k"] * e, c["g"] * e, c["k"]),
                tag=tag, constexpr={"E": e, "VARIANT": c["vid"]},
                pass_idx=p, bytes=c["nb"], elements=e, k=c["k"], variant=c["variant"],
                I=(e // (32 * c["w"])) if c["mode"] == "simt" else None,
            )
        for run in runners.values():
            rows += run.rows

    if not ctx["dry_run"]:
        analyze(H.best_rows(rows, ctx["passes"]), ctx["passes"] - 1)
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
