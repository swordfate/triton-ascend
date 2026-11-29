"""E-A：循环的稳态每轮代价 b 随每轮字节量怎么变（S7 只测了每轮 4KB 一个尺寸，"每轮 233/478 ns"
只是这一个 size 的值）。

变体：xor = 每轮一条独立 load、按位异或累加（纯 load 流水）；
      store = 每轮 load → +1 → store（load + store）。
尺寸：simd E ∈ {128, 256, 1024, 4096}（512B ~ 16KB）；
      simt W4 E ∈ {128, 256, 1024}、W16 E ∈ {512, 1024, 4096}（每线程元素数 I ≤ 8）。
k ∈ {4, 16, 32}，对窗口 = a + b·k 做最小二乘取 b。grid=1，冷数据，4 遍取中位。

用法：python common/diag_loop_size.py [--passes 4]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
import ldst_common as H  # noqa: E402
from ldst_common import clk  # noqa: E402

EXP = "diag_loop_size"
MODES = [("simd", 0), ("simt", 4), ("simt", 16)]
SIZES = {("simd", 0): [128, 256, 1024, 4096],
         ("simt", 4): [128, 256, 1024],
         ("simt", 16): [512, 1024, 4096]}
VARIANTS = [("xor", 0), ("store", 1)]
KS = (4, 16, 32)


@triton.jit
def eal_loop(X, Y, OUT, TIME, k, E: tl.constexpr, VARIANT: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, E)
    if VARIANT == 0:
        acc = tl.zeros([E], dtype=tl.int32)
    else:
        acc = tl.zeros([E], dtype=tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    for i in range(k):
        base = (pid * k + i) * E
        if VARIANT == 0:
            acc ^= tl.load(X + base + lane).to(tl.int32, bitcast=True)
        else:
            x = tl.load(X + base + lane)
            tl.store(Y + base + lane, x + 1.0)
    tl.debug_barrier()
    t1 = clk()
    if VARIANT == 0:
        tl.store(OUT + pid * E + lane, acc.to(tl.float32))
    tl.store(TIME + pid * 16 + 1, t1)


def fit_b(pts):
    """窗口 = a + b·k 的最小二乘斜率。"""
    n = len(pts)
    sx = sum(k for k, _ in pts)
    sy = sum(y for _, y in pts)
    sxx = sum(k * k for k, _ in pts)
    sxy = sum(k * y for k, y in pts)
    den = n * sxx - sx * sx
    if den == 0:
        return None
    b = (n * sxy - sx * sy) / den
    return b, (sy - b * sx) / n


def analyze(best, passes):
    final = [r for r in best if r.get("status") == "ok" and r.get("pass_idx") == passes - 1]
    if not final:
        print("\n没有测量成功的行。", flush=True)
        return
    cells = {}
    for r in final:
        cells.setdefault((r["mode"], r["W"], r["variant"], r["E"]), {})[r["k"]] = r["ppmax_ns"]
    print("\n== 稳态每轮代价 b（ns / 每轮；窗口 = a + b·k，k ∈ {4,16,32} 最小二乘）==", flush=True)
    print(f"{'mode':<6s}{'W':>3s}{'variant':>8s}{'b(512B)':>10s}{'b(1KB)':>10s}{'b(4KB)':>10s}{'b(16KB)':>10s}   各 k 的窗口/k", flush=True)
    for (mode, w, vname, E), pts in sorted(cells.items(), key=lambda x: (x[0][0], x[0][1], x[0][2], x[0][3])):
        fit = fit_b(sorted(pts.items()))
        b = fit[0] if fit else None
        col = {512: "", 1024: "", 4096: "", 16384: ""}
        col[E * 4] = "%10.1f" % b if b is not None else "       -"
        wk = "  ".join("k%d:%.1f" % (k, v / k) for k, v in sorted(pts.items()))
        print(f"{mode:<6s}{w:>3d}{vname:>8s}{col[512]:>10s}{col[1024]:>10s}{col[4096]:>10s}{col[16384]:>10s}   {wk}",
              flush=True)


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="E-A: loop steady-state per-iteration cost vs per-iteration size"))
    args = ap.parse_args()
    ctx = H.begin(args, EXP)
    rows, rates = [], []
    for p in range(ctx["passes"]):
        for mode, w in MODES:
            rate = None
            if mode == "simt" and not ctx["dry_run"]:
                try:
                    rate = H.calibrate_rate("load", 1, num_warps=w, residency="cold")
                except Exception as e:  # noqa: BLE001
                    print(f"[FAIL] 标频失败 simt W={w}：{H.err_text(e)}", flush=True)
            if rate is not None:
                x = dict(rate)
                x["pass_idx"] = p
                rates.append(x)
            run = H.Runner(mode, 1, num_warps=max(w, 1), n_launch=args.n_launch, warmup=args.warmup,
                           residency=args.residency, rate=rate, exp=EXP)
            for E in SIZES[(mode, w)]:
                ne = E
                for vname, vid in VARIANTS:
                    for k in KS:
                        tag = f"{mode}/W{w}/{vname}/E{E}/k{k}"
                        meta = dict(mode=mode, W=w, E=E, bytes=4 * E, variant=vname, k=k, pass_idx=p)
                        if rate is None and mode == "simt" and not ctx["dry_run"]:
                            rows.append(dict(status="error", error="标频失败", tag=tag, **meta))
                            print(f"  [FAIL] {tag}（第 {p} 遍）: 标频失败", flush=True)
                            continue
                        rows.append(run.run(eal_loop,
                                            lambda tb, sl, E=E, k=k, v=vid: (
                                                sl.get(E, torch.float32), sl.get(E, torch.float32),
                                                sl.get(E, torch.float32), tb, k),
                                            tag=tag, constexpr={"E": E, "VARIANT": vid}, **meta))
    analyze(H.best_rows(rows, ctx["passes"]), ctx["passes"])
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
