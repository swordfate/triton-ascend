"""诊断（上机）：store 的窗口是否也满足"num_warps 与 superblock factor 合并成 R = num_warps × factor"。

S4 只用 load 验证过 R 可合并（R ≤ 16 时三种拆法相差 ≤ 7.9%）。store 的 num_warps 效应比 load 大
（S5：4KB store，W4 613.5 对 W16 380），把 store 也写成 f(字节数, R) 之前，用与 S4 相同的对照验证：
同一组里 R 和每线程元素数 I 都相同、只有 (num_warps, factor) 拆法不同，看 store 窗口是否一致。

组与拆法和 S4 相同（逻辑 grid = 56 × F，满波）：
  R=4,  I=1: (W1,F4,E32)  (W2,F2,E64)   (W4,F1,E128)
  R=8,  I=2: (W2,F4,E128) (W4,F2,E256)  (W8,F1,E512)
  R=16, I=4: (W4,F4,E512) (W8,F2,E1024) (W16,F1,E2048)
  R=32, I=8: (W8,F4,E2048)(W16,F2,E4096)(W32,F1,E8192)
窗口：barrier → t0 → 存 t0 → 一条 store（E 个 fp32）→ barrier → t1（要写的值在 barrier 前算好）。
每一遍（不含含编译的第 0 遍）对 F > 1 的变体做聚合诊断：F 个逻辑程序的 t0/窗口相对极差 < 0.5
才算"同时在一个物理程序里跑"，组内比较才成立。

用法：python common/diag_store_r.py [--passes 4] [--dry-run]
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

EXP = "diag_store_r"
NCORE = H.NUM_VECTOR_CORES
TH = 0.12
# (组名, I, [(W, F, E), ...])；E 是每个逻辑程序 store 的元素数（fp32）
GROUPS = [("R4", 1, [(1, 4, 32), (2, 2, 64), (4, 1, 128)]),
          ("R8", 2, [(2, 4, 128), (4, 2, 256), (8, 1, 512)]),
          ("R16", 4, [(4, 4, 512), (8, 2, 1024), (16, 1, 2048)]),
          ("R32", 8, [(8, 4, 2048), (16, 2, 4096), (32, 1, 8192)])]


@triton.jit
def dsr_store(Y, TIME, E: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * E + tl.arange(0, E)
    v = (offs + 1).to(tl.float32)          # 要写的值：第一个 barrier 之前算好
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    tl.store(Y + offs, v)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


def flags_ok(row, F):
    """编译标志自检：纯 simt、时钟补丁 2 处、AutoBlockify 开、factor 正确。"""
    why = []
    if not row.get("pure_simt"):
        why.append("不是纯 simt 编译")
    if row.get("clock_patched") != 2:
        why.append(f"时钟补丁 {row.get('clock_patched')} != 2")
    if not row.get("auto_blockify_loop"):
        why.append("没有 --enable-auto-blockify-loop")
    want = str(F) if F > 1 else ""
    if (row.get("super_block_factor") or "") != want:
        why.append(f"--super-block-factor={row.get('super_block_factor')!r}，应为 {want!r}")
    return "; ".join(why)


def t0_diag(cfg, args):
    """聚合诊断：F 个逻辑程序是否同时在同一个物理程序里跑（同 S4 的同名诊断）。"""
    W, F, E = cfg["W"], cfg["F"], cfg["E"]
    grid = NCORE * F
    ne = grid * E
    tb = H.time_buffer(grid)
    H.set_tag(f"{EXP}/t0diag/{cfg['tag']}")
    runs = []
    try:
        for _ in range(max(1, args.n_launch)):
            H.clear_time(tb)
            sl = H.Slicer("cold")
            dsr_store[(grid,)](sl.get(ne, torch.float32), tb, E=E, **H.launch_kwargs("simt", grid, W, F))
            torch.npu.synchronize()
            t = tb.cpu().tolist()
            if H.unwritten_slots(t, grid):
                return {"diag_error": "诊断 launch 没有写全 TIME"}
            runs.append((t[0::H.TIME_SLOTS], t[1::H.TIME_SLOTS]))
    except Exception as e:  # noqa: BLE001
        return {"diag_error": H.err_text(e)}
    out = {}
    for name, key in (("chunk", lambda i: i // F), ("stride", lambda i: i % NCORE)):
        grp = {}
        for i in range(grid):
            grp.setdefault(key(i), []).append(i)
        t0r, winr, spans = [], [], []
        for ids in grp.values():
            wm = [statistics.median([b[i] - a[i] for a, b in runs]) for i in ids]
            m = statistics.median(wm)
            if m <= 0:
                continue
            t0r.append(statistics.median([max(a[i] for i in ids) - min(a[i] for i in ids) for a, b in runs]) / m)
            winr.append((max(wm) - min(wm)) / m)
            spans.append(statistics.median([max(b[i] for i in ids) - min(a[i] for i in ids) for a, b in runs]))
        out[f"t0_ratio_{name}"] = statistics.median(t0r) if t0r else None
        out[f"win_ratio_{name}"] = statistics.median(winr) if winr else None
        out[f"span_ticks_{name}"] = max(spans) if spans else None
    return out


def analyze(best, rates, passes):
    final = [r for r in best if r.get("status") == "ok" and r.get("pass_idx") == passes - 1]
    if not final:
        print("\n没有测量成功的变体（见 [FAIL] / [SKIP] 行）。", flush=True)
        return
    print("\n== 组内对比（各遍取中位选行；ticks = 每个逻辑程序 store 窗口的 ppmax）==", flush=True)
    print(f"{'group':<6s}{'W':>3s}{'F':>3s}{'E':>7s}{'I':>3s}{'elems/core':>11s}{'ppmax_ticks':>12s}{'ns':>10s}"
          f"{'regs':>6s}{'stack':>7s}  aggregate  chosen_pass", flush=True)
    for gname, _i, _s in GROUPS:
        grp = sorted((r for r in final if r["group"] == gname), key=lambda r: r["W"])
        for r in grp:
            agg = "-"
            if r["F"] > 1:
                a, b = r.get("t0_ratio_chunk"), r.get("win_ratio_chunk")
                if a is None or b is None:
                    agg = "无数据" + (f"（{r.get('diag_error')}）" if r.get("diag_error") else "")
                else:
                    v = max(a, b)
                    agg = "%.2f [%s]" % (v, "ok" if v < 0.5 else "NG")
            regs = "-" if r.get("used_regs") is None else r["used_regs"]
            stack = "-" if r.get("stack_bytes") is None else r["stack_bytes"]
            print(f"{gname:<6s}{r['W']:>3d}{r['F']:>3d}{r['E']:>7d}{r['I']:>3d}{r['elems_per_core']:>11d}"
                  f"{r['ppmax_ticks']:>12.1f}{r['ppmax_ns']:>10.1f}{regs:>6}{stack:>7}  {agg}  {r.get('chosen_pass')}",
                  flush=True)
        if len(grp) == 3:
            ticks = [r["ppmax_ticks"] for r in grp]
            spread = (max(ticks) - min(ticks)) / (sum(ticks) / len(ticks))
            ok = all(r.get("t0_ratio_chunk") is not None and max(r["t0_ratio_chunk"], r["win_ratio_chunk"]) < 0.5
                     for r in grp if r["F"] > 1)
            if not ok:
                verdict = "聚合诊断不过，组内比较不成立"
            elif spread <= TH:
                verdict = "组内一致 → store 也可写成 f(字节数, R)"
            else:
                verdict = f"组内相差 {spread * 100:.1f}% → store 不能写成 f(字节数, R)（这一组拆法有影响）"
            print(f"  {gname}: 组内 (max-min)/mean = {spread * 100:.1f}%（阈值 {TH * 100:.0f}%）→ {verdict}", flush=True)
    if rates:
        rs = [r["rate_med"] for r in rates]
        print(f"\n标频 {len(rates)} 次：rate_med {min(rs):.0f}~{max(rs):.0f} tick/us"
              f"（换算统一用 load、grid=1、W=4 的 rate_med）", flush=True)


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="S4 的 store 版：R = num_warps × factor 对 store 是否也成立"))
    args = ap.parse_args()
    ctx = H.begin(args, EXP)
    configs = []
    for gname, i, splits in GROUPS:
        for W, F, E in splits:
            configs.append(dict(tag=f"{gname}/W{W}_F{F}_E{E}", group=gname, W=W, F=F, E=E, I=i))
    print(f"变体 {len(configs)} 个，测量 {ctx['passes']} 遍", flush=True)
    rows, rates = [], []
    for p in range(ctx["passes"]):
        rate_l = rate_s = None
        if not ctx["dry_run"]:
            try:
                rate_l = H.calibrate_rate("load", 1, num_warps=4, residency="cold")
                rate_s = H.calibrate_rate("store", 1, num_warps=4, residency="cold")
            except Exception as e:  # noqa: BLE001
                print(f"[FAIL] 标频失败：{H.err_text(e)}", flush=True)
                rate_l = rate_s = None
            for x in (rate_l, rate_s):
                x = dict(x)
                x["pass_idx"] = p
                rates.append(x)
            print(f"  [rate pass={p}] load: med={rate_l['rate_med']:.1f} win/prof={rate_l['win_over_prof']:.3f} | "
                  f"store: med={rate_s['rate_med']:.1f} win/prof={rate_s['win_over_prof']:.3f}", flush=True)
        for cfg in configs:
            grid = NCORE * cfg["F"]
            kw = H.launch_kwargs("simt", grid, cfg["W"], cfg["F"])
            ok, info = H.check_program_ids(grid, kw)
            base = dict(group=cfg["group"], W=cfg["W"], F=cfg["F"], E=cfg["E"], I=cfg["I"],
                        elems_per_core=cfg["E"] * cfg["F"], bytes=4 * cfg["E"], pass_idx=p)
            if not ok:
                rows.append(dict(status="skipped_precheck", reason=f"pid_probe 自检不过：{info}",
                                 tag=cfg["tag"], **base))
                print(f"  [SKIP] {cfg['tag']}（第 {p} 遍）: {info}", flush=True)
                continue
            if rate_l is None and not ctx["dry_run"]:
                rows.append(dict(status="error", error="标频失败，simt 时间无法换算", tag=cfg["tag"], **base))
                print(f"  [FAIL] {cfg['tag']}（第 {p} 遍）: 标频失败", flush=True)
                continue
            run = H.Runner("simt", grid, num_warps=cfg["W"], factor=cfg["F"], n_launch=args.n_launch,
                           warmup=args.warmup, residency=args.residency, rate=rate_l, exp=EXP)
            ne = grid * cfg["E"]
            row = run.run(dsr_store, lambda tb, sl: (sl.get(ne, torch.float32), tb),
                          tag=cfg["tag"], constexpr={"E": cfg["E"]}, **base)
            if row.get("status") == "ok":
                why = flags_ok(row, cfg["F"])
                if why:
                    row["status"] = "skipped_precheck"
                    row["reason"] = why
                    print(f"  [SKIP] {cfg['tag']}: {why}", flush=True)
            if row.get("status") == "ok" and cfg["F"] > 1 and p > 0:
                row.update(t0_diag(cfg, args))
            rows.append(row)
    analyze(H.best_rows(rows, ctx["passes"]), rates, ctx["passes"])
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
