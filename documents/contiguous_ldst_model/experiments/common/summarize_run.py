"""结果汇总与逐格子表：先判断数据可不可信，再把每个格子各遍的值列出来。

可以喂给它三种东西：
  * 一个链条目录（里面每个实验一个子目录、各有 results/*.jsonl）——一轮跑完看全局；
  * 一个实验的 runs/ 目录（里面每次运行一个子目录）——逐轮比较；
  * 一个单次运行的目录（里面有 results/*.jsonl）或一个结果 JSONL 文件。

对每个结果文件：
  * 各遍按状态计数；simt 的标频（rate、窗口/profiler）；
  * 同一个格子在各遍（不含含编译的第 0 遍）之间的不一致程度；
  * 一个格子内部 launch 间的离散度（四分位距 / 中位）；
  * 含编译的第 0 遍对后面各遍中位的偏差；
  * 窗口内容（window_ops）；
  * --cells：每个格子各遍的 ns 和中位；--md / --csv 把这张表写到文件。

格子 = 结果行的 tag 加上所有标识变体的字段（各实验的 tag 在一个实验内唯一；S7 的 tag 不含 k，
所以要把 k 算进去）。只测一遍的实验（S0、诊断脚本）的行没有 pass_idx，当作第 1 遍。
格子的值取 ppmax_ns；没有这个字段的行（诊断脚本）取 med_ns。

"各遍的中位"是报告里用的数：三遍里有一遍被别的进程拖慢，中位那遍仍然是干净的。
（注意 store 的窗口常常是双相的：同一格在不同遍里可能落在快相或慢相，看 --cells 的各遍数值。）

用法：python common/summarize_run.py <目录或 JSONL> [--thr 0.12] [--cells] [--md 文件] [--csv 文件]
                                        [--exp 子目录名 ...] [--compare <另一轮：目录或 JSONL>]
阈值默认 12%：噪声地板（IQR/中位，约 2%~6%）的 2 倍。
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict

# 结果行里标识"是哪一个变体"的字段（按固定顺序），逐格子表的列就从这里来
KEY_FIELDS = ("mode", "op", "dtype", "bytes", "group", "mask", "variant", "kind", "name", "grid", "num_warps",
              "factor", "W", "F", "E", "I", "R", "k", "residency", "n_valid", "block", "elements", "NL", "NS", "C",
              "addr")
NOISE_THR = 0.12


def cell_key(r):
    """标识变体的字段（不含 tag）。"""
    return tuple((k, r[k]) for k in KEY_FIELDS if k in r)


def cell_of(r):
    """格子的键：tag + 所有标识变体的字段。"""
    return (r.get("tag") or "",) + cell_key(r)


def cell_name(r):
    """格子的显示名：有 tag 用 tag，没有就用标识字段拼。"""
    return r.get("tag") or key_str(cell_key(r))


def key_str(k):
    return " ".join("%s=%s" % (a, b) for a, b in k)


def nat(v):
    """把值拆成数字 / 文字两截，让 k=2 排在 k=16 前面。"""
    return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(v)) if t != "")


def pass_of(r):
    """行所在的遍号。多遍测量的行都带 pass_idx（第 0 遍是 0）；只测一遍的实验（S0、诊断脚本）
    的行没有这个字段，当作第 1 遍。"""
    return r.get("pass_idx", 1)


def val_ns(r):
    """一个格子的值：ppmax_ns；没有时（诊断脚本）用 med_ns。"""
    v = r.get("ppmax_ns")
    return r.get("med_ns") if v is None else v


def iqr_over_med(pl):
    s = sorted(pl)
    med = statistics.median(s)
    if not med:
        return float("nan")
    q25 = s[int(0.25 * (len(s) - 1))]
    q75 = s[int(0.75 * (len(s) - 1))]
    return (q75 - q25) / med


def load(path):
    """第一行是 {"_header": {...}, "rates": [...]}，之后每个变体一行。"""
    rows, header, rates = [], {}, []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if "_header" in r:
            header = r["_header"] or {}
            rates = r.get("rates") or []
        else:
            rows.append(r)
    return rows, header, rates


def targets(path, only=None):
    """把输入统一成 [(名字, 结果 JSONL 路径)]。

    链条目录：每个子目录下有 results/；实验的 runs/ 目录：每个运行子目录下有 results/；
    单次运行目录：自己有 results/；或直接给一个 JSONL。
    """
    if os.path.isfile(path) and path.endswith(".jsonl"):
        return [(os.path.basename(path).split("_2026")[0] or "result", path)]
    fs = sorted(glob.glob(os.path.join(path, "results", "*.jsonl")))
    if fs:
        return [(os.path.basename(os.path.normpath(path)), fs[-1])]
    out = []
    for d in sorted(p for p in glob.glob(os.path.join(path, "*")) if os.path.isdir(p)):
        if only and os.path.basename(d) not in only:
            continue
        fs = sorted(glob.glob(os.path.join(d, "results", "*.jsonl")))
        if fs:
            out.append((os.path.basename(d), fs[-1]))
    return out


def cells(rows):
    """{格子键: {遍号: ok 行}}，只收第 1 遍以后、status == ok、有值的行。"""
    out = defaultdict(dict)
    for r in rows:
        if r.get("status") == "ok" and pass_of(r) >= 1 and val_ns(r) is not None:
            out[cell_of(r)][pass_of(r)] = r
    return out


def med_cell(rs):
    """一个格子的代表行：各遍的值取中位（偶数个时取偏小的那个）。返回 (行, [(遍号, ns), ...] 按值从小到大)。"""
    ordered = sorted(rs.values(), key=lambda r: (val_ns(r), pass_of(r)))
    r = ordered[(len(ordered) - 1) // 2]
    return r, [(pass_of(x), val_ns(x)) for x in ordered]


def representative(rows):
    """{格子键: (代表行, [(遍号, ns), ...] 按值从小到大)}。"""
    return {key: med_cell(rs) for key, rs in cells(rows).items()}


def low_estimates(r):
    """一个格子逐 launch 的中位、p25、最小值，换算成 ns。"""
    pl = r.get("ppmax_ticks_per_launch")
    if not pl:
        return None
    s = sorted(pl)
    if r.get("mode") == "simt" and r.get("rate_med"):
        f = 1000.0 / r["rate_med"]
        return statistics.median(s) * f, s[int(0.25 * (len(s) - 1))] * f, s[0] * f
    return float(statistics.median(s)), float(s[int(0.25 * (len(s) - 1))]), float(s[0])


def cells_table(rep):
    """逐格子表的每一行：一个 dict。各遍的值按遍号排列。"""
    out = []
    for key, (r, vals) in rep.items():
        row = {k: r[k] for k in KEY_FIELDS if k in r}
        le = low_estimates(r)
        row.update(tag=cell_name(r), med_ns=val_ns(r), med_pass=pass_of(r),
                   ns_by_pass=";".join("p%d=%.1f" % (p, v) for p, v in sorted(vals)),
                   min_ns=min(v for _, v in vals), max_ns=max(v for _, v in vals), n_passes=len(vals),
                   p25_launch_ns=le[1] if le else None, min_launch_ns=le[2] if le else None,
                   rate_med=r.get("rate_med"), stack_bytes=r.get("stack_bytes"), used_regs=r.get("used_regs"),
                   window_ops=",".join(r.get("window_ops") or []))
        out.append(row)
    out.sort(key=lambda x: (nat(key_str(cell_key(x))), nat(x["tag"])))
    return out


def render_cells_md(rep):
    lines = ["| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |",
             "|---|---|---|---|---|---|---|"]
    for row in cells_table(rep):
        spill = ("%s / %s" % (row["stack_bytes"], row["used_regs"])) if row.get("stack_bytes") is not None else ""
        fields = " ".join("%s=%s" % (k, row[k]) for k in KEY_FIELDS if k in row and k != "residency")
        lines.append("| `%s` | %s | %s → **%.1f** | 第 %d 遍 | %s / %s | %s | %s |"
                     % (row["tag"], fields, row["ns_by_pass"], row["med_ns"], row["med_pass"],
                        "%.0f" % row["p25_launch_ns"] if row["p25_launch_ns"] is not None else "-",
                        "%.0f" % row["min_launch_ns"] if row["min_launch_ns"] is not None else "-",
                        spill + ("（溢出）" if (row.get("stack_bytes") or 0) > 0 else ""), row["window_ops"] or "-"))
    return "\n".join(lines) + "\n"


def write_cells_csv(rep, path):
    rows = cells_table(rep)
    cols = [k for k in KEY_FIELDS if any(k in r for r in rows)]
    cols += ["tag", "med_ns", "med_pass", "ns_by_pass", "min_ns", "max_ns", "n_passes", "p25_launch_ns",
             "min_launch_ns", "rate_med", "stack_bytes", "used_regs", "window_ops"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return len(rows)


def load_other(path):
    """--compare 的另一轮：目录或 JSONL → {格子键: 代表行}。"""
    other = {}
    for _, f in targets(path):
        rs, hd, _ = load(f)
        for key, (r, vals) in representative(rs).items():
            other.setdefault(key, r)
    return other


def summarize(name, path, args, other=None):
    rows, header, rates = load(path)
    by_pass = defaultdict(list)
    for r in rows:
        by_pass[pass_of(r)].append(r)
    print("\n" + "=" * 100)
    print("== %s ==  %s" % (name, path))
    for p in sorted(by_pass):
        print("   第 %d 遍: %s" % (p, dict(Counter(r.get("status") for r in by_pass[p]))))
    cal = defaultdict(list)
    for x in rates:
        cal[(x.get("pass_idx"), x.get("grid"), x.get("num_warps"), x.get("op"))].append(x)
    if cal:
        rs = [x["rate_med"] for xs in cal.values() for x in xs]
        wp = [x["win_over_prof"] for xs in cal.values() for x in xs]
        print("   标频 %d 次：rate_med %.0f~%.0f tick/us（极差 %.1f%%），窗口/profiler %.3f~%.3f"
              % (sum(len(v) for v in cal.values()), min(rs), max(rs),
                 100 * (max(rs) - min(rs)) / min(rs) if min(rs) else 0, min(wp), max(wp)))
    errs = [r for r in rows if r.get("status") not in ("ok", "skipped_precheck", "compiled")]
    for r in errs[:4]:
        print("   [ERR] 第%s遍 %s: %s" % (r.get("pass_idx"), cell_name(r), str(r.get("error"))[:130]))
    rep = representative(rows)
    if not rep:
        print("   （第 1 遍以后没有成功的格子）")
        return rep
    unstable = []
    for key, (r, vals) in rep.items():
        if len(vals) >= 2:
            d = (max(v for _, v in vals) - min(v for _, v in vals)) / val_ns(r)
            if d > args.thr:
                unstable.append((d, r, vals))
    unstable.sort(key=lambda x: -x[0])
    print("   格子 %d 个（第 1 遍以后至少成功一遍）；其中各遍之间相差超过 %.0f%% 的 %d 个"
          % (len(rep), 100 * args.thr, len(unstable)))
    for d, r, vals in unstable[:8]:
        print("      遍间 %5.0f%%  %-44s 各遍 %s" % (100 * d, cell_name(r), " ".join("p%d=%.0f" % (p, v) for p, v in sorted(vals))))
    spread = []
    for key, (r, vals) in rep.items():
        pl = r.get("ppmax_ticks_per_launch") or []
        if len(pl) >= 4:
            spread.append((iqr_over_med(pl), r, sorted(round(x) for x in pl)))
    if spread:
        spread.sort(key=lambda x: -x[0])
        print("   launch 间离散度(IQR/中位)：中位=%.1f%% 最大=%.1f%%，超过 %.0f%% 的格子 %d 个"
              % (100 * statistics.median([s for s, _, _ in spread]), 100 * spread[0][0], 100 * args.thr,
                 sum(1 for s, _, _ in spread if s > args.thr)))
        for s, r, pl in spread[:4]:
            if s <= args.thr:
                break
            print("      launch 间 %5.1f%%  %-44s %s" % (100 * s, cell_name(r), pl))
    dev = []
    for r in by_pass.get(0, []):
        k = cell_of(r)
        if r.get("status") == "ok" and val_ns(r) and k in rep:
            dev.append(abs(val_ns(r) / val_ns(rep[k][0]) - 1.0))
    if dev:
        print("   第 0 遍(含编译) 对各遍中位：%d 个格子可比，偏差超过 %.0f%% 的 %d 个，最大 %.0f%%"
              % (len(dev), 100 * args.thr, sum(1 for d in dev if d > args.thr), 100 * max(dev)))
    wops = Counter(tuple(r.get("window_ops") or []) for r, _ in rep.values())
    if any(wops):
        print("   窗口内容（去重）：%d 种" % len([w for w in wops if w]))
        for w, n in wops.most_common(4):
            print("      ×%-3d %s" % (n, ",".join(w) or "（没有记录）"))
    if other:
        cmp = []
        for key, (r, vals) in rep.items():
            b = other.get(key)
            if b is None or not val_ns(b):
                continue
            lo, hi = min(val_ns(r), val_ns(b)), max(val_ns(r), val_ns(b))
            cmp.append((hi / lo - 1.0, r, val_ns(r), val_ns(b)))
        if cmp:
            cmp.sort(key=lambda x: -x[0])
            ds = sorted(d for d, _, _, _ in cmp)
            q = lambda p: ds[int(p * (len(ds) - 1))]
            print("   与另一轮逐格子比较： %d 个格子可比；偏差 q50=%.0f%% q75=%.0f%% q90=%.0f%% max=%.0f%%；超过 %.0f%% 的 %d 个"
                  % (len(cmp), 100 * q(0.5), 100 * q(0.75), 100 * q(0.9), 100 * ds[-1], 100 * args.thr,
                     sum(1 for d in ds if d > args.thr)))
            for d, r, a, b in cmp[:8]:
                if d <= args.thr:
                    break
                print("      %5.0f%%  %-44s 本轮 %7.1f  另一轮 %7.1f" % (100 * d, cell_name(r), a, b))
    if args.cells:
        print("\n" + render_cells_md(rep))
    if args.md:
        with open(args.md, "w", encoding="utf-8") as fh:
            fh.write("# %s：逐格子表\n\n" % os.path.basename(os.path.dirname(os.path.abspath(args.md))) + render_cells_md(rep))
    if args.csv:
        write_cells_csv(rep, args.csv)
    return rep


def main():
    ap = argparse.ArgumentParser(description="结果汇总：数据质量 + 逐格子表")
    ap.add_argument("path", help="链条目录 / 实验的 runs 目录 / 单次运行目录 / 结果 JSONL")
    ap.add_argument("--thr", type=float, default=NOISE_THR)
    ap.add_argument("--cells", action="store_true", help="同时打印每个格子各遍的数和中位")
    ap.add_argument("--md", default="", help="把逐格子表（Markdown）写到这个文件")
    ap.add_argument("--csv", default="", help="把逐格子表（CSV）写到这个文件")
    ap.add_argument("--exp", nargs="+", default=None, help="目录下只看这些子目录")
    ap.add_argument("--compare", default="", help="另一轮（目录或 JSONL）：逐格子比较两轮的各遍中位")
    args = ap.parse_args()
    other = load_other(args.compare) if args.compare else None
    for name, f in targets(args.path, args.exp):
        summarize(name, f, args, other)
    return 0


if __name__ == "__main__":
    sys.exit(main())
