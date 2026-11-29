"""把一次运行的结果归档进实验目录的 runs/ 子目录，以后随时能拿出来再分析。

每个实验目录下：
    runs/
        README.md          怎么跑的、每一轮的清单（哪轮有效、哪轮作废及原因）——手写
        CONCLUSIONS.md     结论，注明数据取自哪一轮——手写
        run_20261127_1259/ 每次运行一个目录——由本工具生成：
            run.log            脚本的完整输出（去掉了登录时打印的环境横幅）
            results/*.jsonl    原始结果，每个变体一行；第一行是 _header 和 rates
            compile_records.jsonl   每次编译的命令、标志、bishengir 的输出（没有它就说明当时没留）
            cells.md           逐格子：各遍的 ns 和中位、launch 间的离散、窗口内容
            cells.csv          同一张表的 CSV，pandas.read_csv 直接读
            meta.json          时间、主机、卡、命令、遍数、骨架版本、是否有效、备注

用法（在服务器上，实验目录之下）：
    python common/archive_run.py pack --src /root/work/ldst_runs/chain_20261127_1250/s01_simd_dtype \\
        --dest s01_simd_dtype/runs --name run_20261127_1259 --label valid --harness C \\
        --note "第 4 轮；结论取自此" [--log 另外的日志文件] [--extra 源文件:目标相对路径 ...]
    --label：valid（结论可以用）/ reference（有效，但不是结论的出处）/ superseded（作废，只留档）
    --harness：测量骨架的版本代号，含义见各实验 runs/README.md 里的表
    --extra：额外要留的文件或目录（例如导出的 IR），可以给多次，写成 源:目标相对路径
"""
import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import summarize_run as S  # noqa: E402

LABELS = ("valid", "reference", "superseded")
START_RE = re.compile(r"^START (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) card=(\d+) script=(\S+) args=(.*)$")
END_RE = re.compile(r"^END (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) RC=(-?\d+)")
# ssh 登录时打印的环境横幅：从第一条等号线到 "Note: You agree ..." 那一行
BANNER_START = "=========================================="
BANNER_END_PREFIX = "Note: You agree and undertake"


def strip_banner(text):
    lines = text.splitlines()
    i = next((k for k, ln in enumerate(lines) if ln.startswith(BANNER_START)), None)
    if i is None:
        return text
    j = next((k for k in range(i, len(lines)) if lines[k].startswith(BANNER_END_PREFIX)), None)
    if j is None:
        return text
    return "\n".join(lines[:i] + lines[j + 1:]).lstrip("\n")


def pack(a):
    src = Path(a.src)
    dest_run = Path(a.dest) / a.name
    if dest_run.exists() and dest_run.resolve() != Path.cwd().resolve():
        shutil.rmtree(dest_run)
    (dest_run / "results").mkdir(parents=True)
    jsonls = sorted((src / "results").glob("*.jsonl"))
    if not jsonls and not a.extra:
        sys.exit("no results/*.jsonl under %s (只编译的诊断请用 --extra 带上要留的文件)" % src)
    for f in jsonls:
        shutil.copy2(f, dest_run / "results" / f.name)
    if (src / "compile_records.jsonl").exists():
        shutil.copy2(src / "compile_records.jsonl", dest_run / "compile_records.jsonl")
    log = Path(a.log) if a.log else next(iter(sorted(src.glob("*.log"))), None)
    # 日志里有 START / END 行时以它为准；没有经过 run_one.sh 的运行（直接用 python 启动的）用 --start / --card
    start = dict(time=a.start, card=a.card, script=os.path.basename(a.src), args="") if a.start else None
    end = None
    if log is not None:
        text = log.read_text(errors="replace")
        for ln in text.splitlines():
            m = START_RE.match(ln)
            if m:
                start = dict(time=m.group(1), card=int(m.group(2)), script=m.group(3), args=m.group(4).strip())
            m = END_RE.match(ln)
            if m:
                end = dict(time=m.group(1), rc=int(m.group(2)))
        (dest_run / "run.log").write_text(strip_banner(text), encoding="utf-8")
    for item in a.extra or []:
        s, d = item.split(":", 1)
        s, d = Path(s), dest_run / d
        d.parent.mkdir(parents=True, exist_ok=True)
        if s.is_dir():
            shutil.copytree(s, d, dirs_exist_ok=True)
        else:
            shutil.copy2(s, d)
    rows, header, rates = (S.load(jsonls[-1]) if jsonls else ([], {}, []))
    rep = S.representative(rows)
    n_cells = 0
    if rep:
        (dest_run / "cells.md").write_text(
            "# %s：逐格子表\n\n各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；"
            "中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。\n\n" % a.name
            + S.render_cells_md(rep), encoding="utf-8")
        n_cells = S.write_cells_csv(rep, dest_run / "cells.csv")
    meta = dict(exp=a.exp or src.name, run=a.name, label=a.label, harness=a.harness, note=a.note,
                host=header.get("host"), card=(start or {}).get("card"), start=(start or {}).get("time"), end=end,
                command=("%s %s" % (start["script"], start["args"])) if start and start.get("args")
                else (start or {}).get("script"),
                script=(start or {}).get("script"), args=(start or {}).get("args"),
                passes=header.get("passes"), result_time=header.get("time"),
                n_launch=rows[0].get("n_launch") if rows else None,
                residency=header.get("residency") or (rows[0].get("residency") if rows else None),
                status_counts=dict(S.Counter(r.get("status") for r in rows)), n_rows=len(rows), n_cells=n_cells,
                result_file=jsonls[-1].name if jsonls else None, source_dir=str(src), extra=list(a.extra or []))
    (dest_run / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if not rep:
        print("packed %s -> %s : %d rows, no successful cell%s, label=%s, %s ~ %s" % (
            a.name, dest_run, len(rows), "" if rows else " (compile-only diagnostic)", a.label,
            meta["start"], (end or {}).get("time")))
        return 0
    print("packed %s -> %s : %d rows, %d cells, label=%s, %s ~ %s" % (
        a.name, dest_run, len(rows), n_cells, a.label, meta["start"], (end or {}).get("time")))
    return 0


def main():
    ap = argparse.ArgumentParser(description="归档一次运行的结果")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack", help="把一次运行的结果收进实验目录的 runs/ 下")
    p.add_argument("--src", required=True, help="服务器上这次运行的目录（里面有 results/*.jsonl）")
    p.add_argument("--dest", required=True, help="实验目录下的 runs/")
    p.add_argument("--name", required=True, help="这次运行的名字，例如 run_20261127_1259")
    p.add_argument("--exp", default="", help="实验名；默认取 --src 的目录名")
    p.add_argument("--label", choices=LABELS, required=True)
    p.add_argument("--harness", default="", help="测量骨架的版本代号")
    p.add_argument("--note", default="", help="备注：第几轮、为什么有效或作废")
    p.add_argument("--log", default="", help="运行日志；默认取 --src 下唯一的 *.log")
    p.add_argument("--extra", nargs="*", default=None, help="额外要留的文件或目录：源:目标相对路径")
    p.add_argument("--start", default="", help="运行开始时间（日志里没有 START 行时用），例如 2026-11-27 12:25:45")
    p.add_argument("--card", type=int, default=None, help="用的卡（日志里没有 START 行时用）")
    p.set_defaults(func=pack)
    a = ap.parse_args()
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
