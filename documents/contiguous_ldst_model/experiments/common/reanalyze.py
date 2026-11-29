"""离线重新分析一个实验已经存下的结果（不上卡）：按"各遍中位"选行，调用该实验自己的 analyze。

用途：脚本的打印表是在测量结束时按当时的共享模块生成的；之后如果修了共享模块（例如 best_rows
按格子选行的规则），不用重跑，用这个脚本对同一个 JSONL 重新分析。
只支持 S7（analyze(rows, last)）和 S4（analyze(rows, configs, rates, passes)）——这两个实验的
打印表出过问题；其它实验请直接看 summarize_run.py --cells。

用法：python common/reanalyze.py s07_loop <results.jsonl>
      python common/reanalyze.py s04_simt_warps_factor <results.jsonl>
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ldst_common as H  # noqa: E402

SCRIPTS = {"s07_loop": "s07_loop/s07_loop.py", "s04_simt_warps_factor": "s04_simt_warps_factor/s04_simt_warps_factor.py"}


def load(exp, path):
    spec = importlib.util.spec_from_file_location(exp, str(HERE.parent / SCRIPTS[exp]))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows, header, rates = [], {}, []
    for line in open(path):
        r = json.loads(line)
        if "_header" in r:
            header, rates = r["_header"] or {}, r.get("rates") or []
        else:
            rows.append(r)
    return mod, rows, header, rates


def main():
    ap = argparse.ArgumentParser(description="offline re-analysis with the current harness")
    ap.add_argument("exp", choices=sorted(SCRIPTS))
    ap.add_argument("jsonl")
    a = ap.parse_args()
    mod, rows, header, rates = load(a.exp, a.jsonl)
    passes = header.get("passes", 1)
    best = H.best_rows(rows, passes)
    if a.exp == "s07_loop":
        mod.analyze(best, passes - 1)
    else:
        ns = argparse.Namespace(device=0, n_launch=10, warmup=5, residency="cold", quick=False, passes=passes,
                                dry_run=False, out_dir="", dump_ir=False, keep_cache=False)
        mod.analyze(best, mod.build_configs(ns), rates, passes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
