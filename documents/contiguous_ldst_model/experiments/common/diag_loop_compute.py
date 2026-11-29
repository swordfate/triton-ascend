"""E-C：循环体 load → C 步非线性计算 → store（每轮 4KB，C = 0/4/16），验证 S8 的
"simd 取大 / simt 相加"规则在带 store 的循环里成立；C = 0 与 S7 的 store 变体互为交叉验证。
计算链与 S8 相同（y = y·(1−y)，非线性、折叠不掉）。grid=1，冷数据，4 遍取中位。
分析：实测 b(C)，以及相对 b(0) 的增量 Δ(C) = b(C) − b(0)（≈ 每轮计算进流水线的代价），
并与 S8 在 4KB / 16 轮下测得的每轮计算代价对照。

用法：python common/diag_loop_compute.py [--passes 4]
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

EXP = "diag_loop_compute"
E = 1024                     # 每轮 4KB fp32
CS = (0, 4, 16)
KS = (4, 16, 32)


@triton.jit
def ecl_loop(X, Y, OUT, TIME, k, E: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, E)
    acc = tl.zeros([E], dtype=tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    for i in range(k):
        base = (pid * k + i) * E
        y = tl.load(X + base + lane)
        for _ in tl.static_range(C):
            y = y * (1.0 - y)          # 非线性：线性递推会被编译器求闭式
        acc += y
        tl.store(Y + base + lane, y)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + pid, tl.sum(acc, axis=0))
    tl.store(TIME + pid * 16 + 1, t1)


def fit_b(pts):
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
        cells.setdefault((r["mode"], r["C"]), {})[r["k"]] = r["ppmax_ns"]
    print("\n== 循环体 load → C 步计算 → store：稳态每轮代价 b(C)（ns / 每轮）==", flush=True)
    res = {}
    for (mode, c), pts in sorted(cells.items()):
        fit = fit_b(sorted(pts.items()))
        if fit:
            res.setdefault(mode, {})[c] = fit[0]
    for mode, d in sorted(res.items()):
        line = "  ".join("C%d:%.1f" % (c, d[c]) for c in sorted(d))
        extra = ""
        if 0 in d:
            deltas = "  ".join("ΔC%d:%+.1f" % (c, d[c] - d[0]) for c in sorted(d) if c != 0)
            extra = "   Δ(C) = b(C) − b(0)：" + deltas
        print(f"   {mode:<6s} {line}{extra}", flush=True)
    print("   对照（S8，每轮 4KB、16 轮：每轮计算代价）：simd C=4 约 152、C=16 约 542；"
          "simt C=4 约 86、C=16 约 238。", flush=True)
    print("   预期：simd Δ(C) ≈ max(0, b_comp − b_load)（重叠）；simt Δ(C) ≈ b_comp（相加）。", flush=True)


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="E-C: loop body load→C compute→store, validate the S8 rule with stores"))
    args = ap.parse_args()
    ctx = H.begin(args, EXP)
    rows, rates = [], []
    for p in range(ctx["passes"]):
        for mode in ("simd", "simt"):
            rate = None
            if mode == "simt" and not ctx["dry_run"]:
                try:
                    rate = H.calibrate_rate("load", 1, num_warps=4, residency="cold")
                except Exception as e:  # noqa: BLE001
                    print(f"[FAIL] 标频失败 simt W=4：{H.err_text(e)}", flush=True)
            if rate is not None:
                x = dict(rate)
                x["pass_idx"] = p
                rates.append(x)
            run = H.Runner(mode, 1, num_warps=4, n_launch=args.n_launch, warmup=args.warmup,
                           residency=args.residency, rate=rate, exp=EXP)
            ne = E
            for c in CS:
                for k in KS:
                    tag = f"{mode}/C{c}/k{k}"
                    meta = dict(mode=mode, W=4, E=E, bytes=4 * E, C=c, k=k, pass_idx=p)
                    if rate is None and mode == "simt" and not ctx["dry_run"]:
                        rows.append(dict(status="error", error="标频失败", tag=tag, **meta))
                        continue
                    rows.append(run.run(ecl_loop,
                                        lambda tb, sl, k=k: (sl.get(ne, torch.float32), sl.get(ne, torch.float32),
                                                             sl.get(ne, torch.float32), tb, k),
                                        tag=tag, constexpr={"E": E, "C": c}, **meta))
    analyze(H.best_rows(rows, ctx["passes"]), ctx["passes"])
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
