"""E2: 拆解循环内 reduction (tl.max / tl.sum) 的真实物理机制。

核心问题：S7 中 SIMD scalar (tl.max) 在 4KB 下 k=1: 695ns, k=2: 1288ns, b=584ns/iter
（对比 carry 的 b=233ns/iter）。这究竟是：
  (A) 归约本身就很慢 (~584ns)，把 233ns 的 load 藏在里面了？
  (B) 归约打断了 SIMD UB 双缓冲（或引入 SIMT barrier），导致每轮付出完整冷读 L_cold (~460ns) + 归约 (~125ns)？

变体表（同一运行时循环骨架，do_not_specialize=["k"]，grid=1）：
  0 load_carry : acc += tl.load(p)                          （流水线 load 基线）
  1 load_max   : x = tl.load(p); s = maximum(s, max(x))     （load + max 归约）
  2 load_sum   : x = tl.load(p); s = s + sum(x)             （load + sum 归约）
  3 comp_only  : v = v * (1.0 - v)                          （纯向量更新，无 load，无归约）
  4 comp_max   : v = v * (1.0 - v); s = maximum(s, max(v))  （无 load，有 max 归约）
  5 comp_sum   : v = v * (1.0 - v); s = s + sum(v)          （无 load，有 sum 归约）

同时可加 --dump-ir 输出 ttadapter / npuir / bcmlir 核对双缓冲与 PIPE_BARRIER。

用法：
  python e_audit/e02_loop_reduction.py [--passes 3] [--dump-ir] [--quick] [--dry-run]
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

EXP = "e02_loop_reduction"
VARIANTS = [
    ("load_carry", 0), ("load_max", 1), ("load_sum", 2),
    ("comp_only", 3), ("comp_max", 4), ("comp_sum", 5),
]
KS_FULL = [1, 2, 4, 8, 16]
KS_QUICK = [1, 2, 4, 16]


@triton.jit(do_not_specialize=["k"])
def e02_red_kernel(X, OUT, TIME, k, E: tl.constexpr, VARIANT: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, E)
    # 窗口外读入运行时初始向量，缩放到 (0.25, 0.75) 防止 comp 变体被常量折叠或下溢
    v = tl.load(X + pid * E + lane) * 0.5 + 0.25
    acc = tl.zeros([E], dtype=tl.float32)
    s = -1.0e30 if (VARIANT == 1 or VARIANT == 4) else 0.0
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    for i in range(k):
        if VARIANT == 0:
            acc += tl.load(X + (pid * k + i) * E + lane)
        elif VARIANT == 1:
            x = tl.load(X + (pid * k + i) * E + lane)
            s = tl.maximum(s, tl.max(x, axis=0))
        elif VARIANT == 2:
            x = tl.load(X + (pid * k + i) * E + lane)
            s = s + tl.sum(x, axis=0)
        elif VARIANT == 3:
            v = v * (1.0 - v)
        elif VARIANT == 4:
            v = v * (1.0 - v)
            s = tl.maximum(s, tl.max(v, axis=0))
        else:
            v = v * (1.0 - v)
            s = s + tl.sum(v, axis=0)
    tl.debug_barrier()
    t1 = clk()
    if VARIANT == 0:
        tl.store(OUT + pid * E + lane, acc)
    elif VARIANT == 3:
        tl.store(OUT + pid * E + lane, v)
    else:
        tl.store(OUT + pid, s + tl.sum(v, axis=0) * 0.0)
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
    return a, b


def make_args(nx, nout, k):
    def f(tb, sl):
        return (sl.get(nx, torch.float32), sl.get(nout, torch.float32), tb, k)
    return f


def analyze(rows, last):
    data = {}
    res = {}
    for r in rows:
        if r.get("status") != "ok" or r.get("pass_idx") != last:
            continue
        w = int(r["num_warps"]) if r["mode"] == "simt" else 0
        key = (r["mode"], w, r["bytes"])
        data.setdefault(key, {}).setdefault(r["variant"], {})[r["k"]] = r["ppmax_ns"]
        if r.get("stack_bytes") is not None:
            res[(key, r["variant"])] = (r["stack_bytes"], r["used_regs"])

    print(f"\n== E2 循环内归约机制拆解（pass={last}，grid=1，单位 ns）==")
    for key in sorted(data):
        mode, w, nb = key
        print(f"\n[{mode} W={w} {nb}B]")
        print(f"  {'variant':<12s} | {'k=1':>8s} {'k=2':>8s} {'k2-k1':>7s} | {'a':>8s} {'b(k>=4)':>8s} {'regs':>9s}")
        bs, k1s = {}, {}
        for vname, _ in VARIANTS:
            pts = data[key].get(vname, {})
            if not pts:
                continue
            fit = fit_line([(k, y) for k, y in pts.items() if k >= 4])
            k1, k2 = pts.get(1), pts.get(2)
            d21 = (k2 - k1) if (k1 is not None and k2 is not None) else 0.0
            a, b = fit if fit else (0.0, 0.0)
            bs[vname] = b
            k1s[vname] = k1 or 0.0
            rinfo = res.get((key, vname))
            reg_s = f"{rinfo[1]}r/{rinfo[0]}B" if rinfo else "-"
            print(f"  {vname:<12s} | {k1 or 0:>8.1f} {k2 or 0:>8.1f} {d21:>7.1f} | {a:>8.1f} {b:>8.1f} {reg_s:>9s}")

        # 判别三个假设：对 max 和 sum 分别检查
        for rkind in ("max", "sum"):
            lm = bs.get(f"load_{rkind}")
            cm = bs.get(f"comp_{rkind}")
            co = bs.get("comp_only")
            lc = bs.get("load_carry")
            l_cold = k1s.get("load_carry")
            if all(v is not None for v in (lm, cm, co, lc, l_cold)):
                pure_red = max(0.0, cm - co)
                p_ovl = max(lc, pure_red)
                p_pipe_add = lc + pure_red
                p_serial = l_cold + pure_red
                print(f"  -> {rkind} 诊断: pure_red≈{pure_red:.1f}  实测 b={lm:.1f} | "
                      f"max(pipe,red)={p_ovl:.1f}  pipe+red={p_pipe_add:.1f}  L_cold+red={p_serial:.1f}")


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="E2 循环内归约机制拆解"))
    ap.add_argument("--modes", nargs="+", choices=["simd", "simt"], default=["simd", "simt"])
    args = ap.parse_args()
    ctx = H.begin(args, EXP)
    ks = [4] if args.dry_run else (KS_QUICK if args.quick else KS_FULL)

    configs = []
    if "simd" in args.modes:
        for nb in ([4096] if args.quick else [1024, 4096, 16384]):
            for vname, vid in VARIANTS:
                for k in ks:
                    configs.append(dict(mode="simd", w=4, nb=nb, variant=vname, vid=vid, k=k))
    if "simt" in args.modes:
        for nb, w in ([(4096, 4)] if args.quick else [(4096, 4), (4096, 16)]):
            for vname, vid in VARIANTS:
                for k in ks:
                    configs.append(dict(mode="simt", w=w, nb=nb, variant=vname, vid=vid, k=k))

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
            rkey = (c["mode"], c["w"])
            if rkey not in runners:
                runners[rkey] = H.Runner(c["mode"], 1, num_warps=c["w"], n_launch=args.n_launch,
                                         warmup=args.warmup, residency=args.residency,
                                         rate=rate if c["mode"] == "simt" else None, exp=EXP)
            e = c["nb"] // 4
            tag = (f"{c['mode']}/W{c['w']}/b{c['nb']}/{c['variant']}"
                   if c["mode"] == "simt" else f"{c['mode']}/b{c['nb']}/{c['variant']}")
            runners[rkey].run(
                e02_red_kernel, make_args(c["k"] * e, e, c["k"]),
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
