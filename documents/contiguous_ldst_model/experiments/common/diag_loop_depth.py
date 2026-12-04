"""E-B：循环的流水深度——每轮放 L 条相互独立的 load（L = 1/2/4，每条 4KB），看稳态每轮代价 b
随 L 怎么长：接近线性说明流水深度不够 / 带宽封顶，低于线性说明多条流并行推进。
另附 pointer-chase（下一轮的地址 = 上一轮读回的数据，完全串行、零重叠）给出"零重叠"的下界，
以及 xor1 的热数据版本（chase 反复读同一段，天然是热的，用它做同尺度对照）。
chase 只在 simt 下做（simd 的标量 load 路径不确定）。grid=1，4 遍取中位。

用法：python common/diag_loop_depth.py [--passes 4]
"""
import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
import ldst_common as H  # noqa: E402
from ldst_common import clk  # noqa: E402

EXP = "diag_loop_depth"
E = 1024                      # 每条 load 4KB fp32
NL_LIST = (1, 2, 4)
KS = (4, 16)
CHASE_K = 64
CHASE_LEN = 4096              # chase 链长度（int32），16KB，可整段进 L2


@triton.jit
def ebd_loop(X0, X1, X2, X3, OUT, TIME, k, E: tl.constexpr, NL: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, E)
    acc = tl.zeros([E], dtype=tl.int32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    for i in range(k):
        base = (pid * k + i) * E
        acc ^= tl.load(X0 + base + lane).to(tl.int32, bitcast=True)
        if NL >= 2:
            acc ^= tl.load(X1 + base + lane).to(tl.int32, bitcast=True)
        if NL >= 4:
            acc ^= tl.load(X2 + base + lane).to(tl.int32, bitcast=True)
            acc ^= tl.load(X3 + base + lane).to(tl.int32, bitcast=True)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + pid * E + lane, acc.to(tl.float32))
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit
def ebd_chase(X, OUT, TIME, K, LEN: tl.constexpr):
    pid = tl.program_id(0)
    idx = tl.load(X + pid)               # 起点：置换表里自己那一项
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    for _ in range(K):
        idx = tl.load(X + idx)           # 下一轮地址 = 上一轮读回的数据：完全串行
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + pid, idx)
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


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="E-B: loop pipelining depth (L loads/iteration) + pointer-chase floor"))
    args = ap.parse_args()
    ctx = H.begin(args, EXP)
    rows, rates = [], []
    chase_perm = torch.randperm(CHASE_LEN, device="npu").to(torch.int32)
    chase_out = torch.zeros(16, dtype=torch.int32, device="npu")
    chase_tb = H.time_buffer(1)
    for p in range(ctx["passes"]):
        rate4 = None
        if not ctx["dry_run"]:
            try:
                rate4 = H.calibrate_rate("load", 1, num_warps=4, residency="cold")
            except Exception as e:  # noqa: BLE001
                print(f"[FAIL] 标频失败 simt W=4：{H.err_text(e)}", flush=True)
        if rate4 is not None:
            x = dict(rate4)
            x["pass_idx"] = p
            rates.append(x)
        for mode in ("simd", "simt"):
            run = H.Runner(mode, 1, num_warps=4, n_launch=args.n_launch, warmup=args.warmup,
                           residency=args.residency, rate=rate4 if mode == "simt" else None, exp=EXP)
            for nl in NL_LIST:
                for k in KS:
                    tag = f"{mode}/xorL{nl}/k{k}"
                    meta = dict(mode=mode, W=4, E=E, NL=nl, bytes_per_load=4 * E, variant=f"xor{nl}", k=k, pass_idx=p)
                    if rate4 is None and mode == "simt" and not ctx["dry_run"]:
                        rows.append(dict(status="error", error="标频失败", tag=tag, **meta))
                        continue
                    rows.append(run.run(ebd_loop,
                                        lambda tb, sl, k=k: (sl.get(E, torch.float32), sl.get(E, torch.float32),
                                                             sl.get(E, torch.float32), sl.get(E, torch.float32),
                                                             sl.get(E, torch.float32), tb, k),
                                        tag=tag, constexpr={"E": E, "NL": nl}, **meta))
            # xor1 的热数据版本（与 chase 同尺度：地址反复读同一段）
            run_hot = H.Runner(mode, 1, num_warps=4, n_launch=max(5, args.n_launch // 2), warmup=args.warmup,
                               residency="hot", rate=rate4 if mode == "simt" else None, exp=EXP)
            for k in KS:
                tag = f"{mode}/xor1hot/k{k}"
                meta = dict(mode=mode, W=4, E=E, NL=1, bytes_per_load=4 * E, variant="xor1hot", k=k, pass_idx=p)
                rows.append(run_hot.run(ebd_loop,
                                        lambda tb, sl, k=k: (sl.get(E, torch.float32), sl.get(E, torch.float32),
                                                             sl.get(E, torch.float32), sl.get(E, torch.float32),
                                                             sl.get(E, torch.float32), tb, k),
                                        tag=tag, constexpr={"E": E, "NL": 1}, **meta))
        # pointer-chase（simt only）：K 步串行链，每步 = 一条标量 load 的往返
        if not ctx["dry_run"]:
            H.set_tag(f"simt/chase/k{CHASE_K}")
            try:
                med = []
                for _ in range(max(5, args.n_launch)):
                    H.clear_time(chase_tb)
                    ebd_chase[(1,)](chase_perm, chase_out, chase_tb, CHASE_K, LEN=CHASE_LEN,
                                    **H.launch_kwargs("simt", 1, 4))
                    torch.npu.synchronize()
                    t = chase_tb.cpu().tolist()
                    if H.unwritten_slots(t, 1):
                        raise RuntimeError("chase 没有写全 TIME")
                    med.append(t[1] - t[0])
                rm = [x["rate_med"] for x in rates if x.get("pass_idx") == p]
                step = statistics.median(med) / (rm[-1] if rm else rate4["rate_med"]) * 1000.0
                print(f"  simt chase：K={CHASE_K} 步串行链窗口中位 {statistics.median(med):.0f} ticks"
                      f" → 每步 {step:.1f} ns（零重叠下界；链 16KB，热数据）", flush=True)
                rows.append(dict(status="ok", mode="simt", W=4, variant="chase", k=CHASE_K,
                                 med_ns=step, window_ticks=statistics.median(med), rate_med=rm[-1] if rm else None,
                                 pass_idx=p))
            except Exception as e:  # noqa: BLE001
                print(f"[FAIL] chase: {H.err_text(e)}", flush=True)
                rows.append(dict(status="error", error=H.err_text(e), tag="simt/chase", variant="chase", pass_idx=p))
    analyze(H.best_rows(rows, ctx["passes"]), rates, ctx["passes"])
    return H.finish(ctx, rows, rates)


def analyze(best, rates, passes):
    final = [r for r in best if r.get("status") == "ok" and r.get("pass_idx") == passes - 1 and r.get("ppmax_ns") is not None]
    if not final:
        print("\n没有测量成功的行。", flush=True)
        return
    cells = {}
    for r in final:
        if "NL" in r:
            cells.setdefault((r["mode"], r["NL"]), {})[r["k"]] = r["ppmax_ns"]
    print("\n== 每轮 L 条独立 4KB load：稳态 b 随 L（ns / 每轮；k ∈ {4,16} 拟合）==", flush=True)
    ratios = {}
    for (mode, nl), pts in sorted(cells.items()):
        fit = fit_b(sorted(pts.items()))
        if fit is None:
            continue
        ratios.setdefault(mode, {})[nl] = fit[0]
    for mode, d in sorted(ratios.items()):
        line = "  ".join("L%d:%.1f" % (nl, d[nl]) for nl in sorted(d))
        base = d.get(1)
        rel = "  ".join("L%d:%+.0f%%" % (nl, 100 * (d[nl] / base - 1)) for nl in sorted(d) if nl != 1 and base)
        print(f"   {mode:<6s} {line}   （相对 L1：{rel or '-'}）", flush=True)
    hot = [(r["mode"], r["ppmax_ns"] / r["k"]) for r in final if r.get("variant") == "xor1hot"]
    if hot:
        print("   热数据 xor1 每轮：" + "  ".join("%s %.1f ns" % (m, v) for m, v in sorted(hot)), flush=True)
    ch = [r for r in final if r.get("variant") == "chase"]
    for r in ch:
        print(f"   chase（零重叠下界，热）：{r['med_ns']:.1f} ns / 步", flush=True)


if __name__ == "__main__":
    sys.exit(main())
