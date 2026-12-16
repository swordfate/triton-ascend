# -*- coding: utf-8 -*-
"""Repo-agnostic CLI to classify Triton kernels into 125-category operators (05 / 01).

Works with ANY Triton operator repository (pytest suites, standalone scripts, or
offline `.ttir` directories) without modifying the operator repository.
Each record reports both the primary priority category (Rule 2 -> 3 -> 4) AND
all matched categories/rules (e.g. `05`, `01`, or `05+01`).

Usage examples:
  # 1. Self-test all 13 built-in acceptance & multi-category edge-case checks
  python -m triton.backends.ascend.ttir_classify_125_cli --self-test

  # 2. Offline classify an existing directory of `.ttir` files
  python -m triton.backends.ascend.ttir_classify_125_cli --ttir-dir /path/to/ttirs --out /tmp/classify_125.csv

  # 3. Compile-only classify any repo's pytest target(s) without profiler (pure CPU, no NPU required)
  python -m triton.backends.ascend.ttir_classify_125_cli --pytest path/to/test_op.py --cpu-ttir-only \
      --out /tmp/op_125.jsonl --summary-csv /tmp/op_125_summary.csv

  # 4. Run any arbitrary script/pytest using the env-gated hook, then summarize by operator/case:
  TRITON_ASCEND_CLASSIFY_125_OUT=/tmp/op_125.jsonl TRITON_ALWAYS_COMPILE=1 python your_script.py
  python -m triton.backends.ascend.ttir_classify_125_cli --summarize /tmp/op_125.jsonl --out /tmp/op_125_summary.csv
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict

from .ttir_classify_125 import classify_ttir


SELF_TESTS = [
    ("pool_2x64_axis0_exact256B_none", """
    tt.func public @pool_k(%x: tensor<2x64xf32>) {
      %0 = "tt.reduce"(%x) <{axis = 0 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %c = arith.maxnumf %a, %b : f32
        tt.reduce.return %c : f32
      }) : (tensor<2x64xf32>) -> tensor<64xf32>
      tt.return
    }""", "none", None, False, [], []),
    ("reduce_16x8_axis1_rule2", """
    tt.func public @r_16x8(%x: tensor<16x8xf32>) {
      %0 = "tt.reduce"(%x) <{axis = 1 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %c = arith.addf %a, %b : f32
        tt.reduce.return %c : f32
      }) : (tensor<16x8xf32>) -> tensor<16xf32>
      tt.return
    }""", 2, "05", True, [2], ["05"]),
    ("reduce_128x16_axis0_tail64B_rule2", """
    tt.func public @r_128x16(%x: tensor<128x16xf32>) {
      %0 = "tt.reduce"(%x) <{axis = 0 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %c = arith.addf %a, %b : f32
        tt.reduce.return %c : f32
      }) : (tensor<128x16xf32>) -> tensor<16xf32>
      tt.return
    }""", 2, "05", True, [2], ["05"]),
    ("reduce_16x128_max_none", """
    tt.func public @r_16x128_max(%x: tensor<16x128xf32>) {
      %0 = "tt.reduce"(%x) <{axis = 1 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %c = arith.maxnumf %a, %b : f32
        tt.reduce.return %c : f32
      }) : (tensor<16x128xf32>) -> tensor<16xf32>
      tt.return
    }""", "none", None, False, [], []),
    ("reduce_16x128_prod_rule3", """
    tt.func public @r_16x128_prod(%x: tensor<16x128xf32>) {
      %0 = "tt.reduce"(%x) <{axis = 1 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %c = arith.mulf %a, %b : f32
        tt.reduce.return %c : f32
      }) : (tensor<16x128xf32>) -> tensor<16xf32>
      tt.return
    }""", 3, "05", True, [3], ["05"]),
    ("reduce_16x128_xor_none", """
    tt.func public @r_16x128_xor(%x: tensor<16x128xi32>) {
      %0 = "tt.reduce"(%x) <{axis = 1 : i32}> ({
      ^bb0(%a: i32, %b: i32):
        %c = arith.xori %a, %b : i32
        tt.reduce.return %c : i32
      }) : (tensor<16x128xi32>) -> tensor<16xi32>
      tt.return
    }""", "none", None, False, [], []),
    ("reduce_16x64_prod_exact256B_none", """
    tt.func public @r_16x64_prod(%x: tensor<16x64xf32>) {
      %0 = "tt.reduce"(%x) <{axis = 1 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %c = arith.mulf %a, %b : f32
        tt.reduce.return %c : f32
      }) : (tensor<16x64xf32>) -> tensor<16xf32>
      tt.return
    }""", "none", None, False, [], []),
    ("vec_2x64_f32_add_exact256B_none", """
    tt.func public @add_2x64(%x: tensor<2x64xf32>, %y: tensor<2x64xf32>) {
      %z = arith.addf %x, %y : tensor<2x64xf32>
      tt.return
    }""", "none", None, False, [], []),
    ("extent1_scalar_fold_none", """
    tt.func public @scalar_fold(%x: tensor<1xf32>, %y: tensor<1xf32>) {
      %0 = "tt.reduce"(%x) <{axis = 0 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %c = arith.addf %a, %b : f32
        tt.reduce.return %c : f32
      }) : (tensor<1xf32>) -> f32
      %z = arith.addf %x, %y : tensor<1xf32>
      tt.return
    }""", "none", None, False, [], []),
    ("index_addr_int_excluded_none", """
    tt.func public @idx_only(%base: !tt.ptr<f32>) {
      %r = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
      %s = tt.splat %base : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
      %o = arith.muli %r, %r : tensor<16xi32>
      %p = tt.addptr %s, %o : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
      %v = tt.load %p : tensor<16x!tt.ptr<f32>>
      tt.return
    }""", "none", None, False, [], []),
    ("short_fp_vec_16x32_rule4", """
    tt.func public @vec_16x32(%x: tensor<16x32xf32>, %y: tensor<16x32xf32>) {
      %z = arith.subf %x, %y : tensor<16x32xf32>
      tt.return
    }""", 4, "01", True, [4], ["01"]),
    ("multi_category_rule2_and_rule4", """
    tt.func public @both_05_01(%x: tensor<16x8xf32>, %y: tensor<16x8xf32>) {
      %z = arith.addf %x, %y : tensor<16x8xf32>
      %0 = "tt.reduce"(%z) <{axis = 1 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %c = arith.addf %a, %b : f32
        tt.reduce.return %c : f32
      }) : (tensor<16x8xf32>) -> tensor<16xf32>
      tt.return
    }""", 2, "05", True, [2, 4], ["05", "01"]),
    ("multi_category_rule3_and_rule4", """
    tt.func public @both_r3_r4(%x: tensor<16x128xf32>, %s: tensor<16x8xf32>, %t: tensor<16x8xf32>) {
      %0 = "tt.reduce"(%x) <{axis = 1 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %c = arith.mulf %a, %b : f32
        tt.reduce.return %c : f32
      }) : (tensor<16x128xf32>) -> tensor<16xf32>
      %z = arith.addf %s, %t : tensor<16x8xf32>
      tt.return
    }""", 3, "05", True, [3, 4], ["05", "01"]),
]


def _fmt_cats(cats):
    return "+".join(cats) if cats else "none"


def _fmt_rules(rules):
    return "+".join(str(r) for r in rules) if rules else "none"


def run_self_test():
    for name, ir, exp_r, exp_c, exp_125, exp_mr, exp_mc in SELF_TESTS:
        res = classify_ttir(ir)
        assert (
            res["rule"] == exp_r
            and res["category"] == exp_c
            and res["is_125"] is exp_125
            and res["matched_rules"] == exp_mr
            and res["matched_categories"] == exp_mc
        ), f"FAIL {name}: {res}"
        print(
            f"[PASS] {name}: primary=({res['rule']},{res['category']}) "
            f"all_categories={_fmt_cats(res['matched_categories'])} "
            f"matched_rules={res['matched_rules']} is_125={res['is_125']}"
        )
    print(f"All {len(SELF_TESTS)} self-tests passed.")


def run_ttir_dir(ttir_dir, out_csv=None):
    files = sorted(glob.glob(os.path.join(ttir_dir, "**", "*.ttir"), recursive=True))
    cnt_primary = Counter()
    cnt_all = Counter()
    rows = []
    for fp in files:
        res = classify_ttir(open(fp, encoding="utf-8", errors="replace").read())
        cnt_primary[(res["rule"], res["category"])] += 1
        cnt_all[_fmt_cats(res["matched_categories"])] += 1
        rows.append((
            os.path.basename(fp),
            res["kernel"],
            res["is_125"],
            res["rule"],
            res["category"] or "none",
            _fmt_cats(res["matched_categories"]),
            _fmt_rules(res["matched_rules"]),
            res["early_exit_reason"],
        ))
    n125 = sum(1 for r in rows if r[2])
    print(f"Scanned {len(files)} TTIR files ({n125} in 125-category):")
    print("  By primary (rule, category):")
    for k, v in sorted(cnt_primary.items(), key=lambda x: str(x[0])):
        print(f"    rule={str(k[0]):4s} category={str(k[1]):4s}: {v}")
    print("  By all matched categories:")
    for k, v in sorted(cnt_all.items()):
        print(f"    categories={k:8s}: {v}")
    if out_csv:
        with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "ttir_file", "kernel", "is_125", "primary_rule", "primary_category",
                "all_categories", "matched_rules", "early_exit_reason",
            ])
            w.writerows(rows)
        print("Wrote", out_csv)


def summarize_jsonl(jsonl_path, out_csv=None, group_by="auto", max_print=50):
    """Aggregate JSONL classification records by case/operator/kernel and report all matched categories."""
    if not os.path.exists(jsonl_path):
        print(f"File not found: {jsonl_path}")
        return []
    recs = [json.loads(ln) for ln in open(jsonl_path, encoding="utf-8") if ln.strip()]
    groups = defaultdict(list)
    order = []
    for r in recs:
        if group_by == "case":
            key = r.get("case_id") or r.get("case_uid") or r.get("kernel") or "unknown"
        elif group_by == "operator":
            key = r.get("operator") or r.get("case_id") or r.get("kernel") or "unknown"
        elif group_by == "kernel":
            key = r.get("kernel") or r.get("case_id") or "unknown"
        else:
            key = r.get("case_id") or r.get("operator") or r.get("kernel") or "unknown"
        if key not in groups:
            order.append(key)
        groups[key].append(r)

    summary_rows = []
    cnt_primary = Counter()
    cnt_all = Counter()
    for key in order:
        g = groups[key]
        rule_set = set()
        for r in g:
            mrs = r.get("matched_rules")
            if mrs is None:
                mrs = [r["rule"]] if r.get("rule") in (2, 3, 4) else []
            for mr in mrs:
                if mr in (2, 3, 4):
                    rule_set.add(mr)
        matched_rules = [x for x in (2, 3, 4) if x in rule_set]
        matched_cats = []
        if 2 in rule_set or 3 in rule_set:
            matched_cats.append("05")
        if 4 in rule_set:
            matched_cats.append("01")

        primary_rule = matched_rules[0] if matched_rules else "none"
        primary_cat = ("05" if primary_rule in (2, 3) else "01") if primary_rule != "none" else "none"
        is_125 = bool(matched_rules)

        # Pick best representative reason matching primary_rule
        reason = ""
        for r in g:
            if primary_rule != "none" and primary_rule in (r.get("matched_rules") or ([r["rule"]] if r.get("rule") in (2, 3, 4) else [])):
                reason = r.get("early_exit_reason", "")
                break
        if not reason and g:
            reason = g[0].get("early_exit_reason", "")

        kernels = sorted({r.get("kernel", "") for r in g if r.get("kernel")})
        operators = sorted({r.get("operator", "") for r in g if r.get("operator")})
        cnt_primary[(primary_rule, primary_cat)] += 1
        cnt_all[_fmt_cats(matched_cats)] += 1
        summary_rows.append({
            "target": key,
            "operator": ",".join(operators),
            "kernels": ",".join(kernels),
            "launch_count": len(g),
            "is_125": is_125,
            "primary_rule": primary_rule,
            "primary_category": primary_cat,
            "all_categories": _fmt_cats(matched_cats),
            "matched_rules": _fmt_rules(matched_rules),
            "reason": reason,
        })

    n125 = sum(1 for r in summary_rows if r["is_125"])
    print(f"\nSummarized {len(recs)} launches -> {len(summary_rows)} {group_by} group(s), {n125} in 125-category:")
    print("  By primary (rule, category):")
    for k, v in sorted(cnt_primary.items(), key=lambda x: str(x[0])):
        print(f"    rule={str(k[0]):4s} category={str(k[1]):4s}: {v}")
    print("  By all matched categories (including multi-category):")
    for k, v in sorted(cnt_all.items()):
        print(f"    categories={k:8s}: {v}")

    matched_rows = [r for r in summary_rows if r["is_125"]]
    if matched_rows:
        print(f"\n  Matched 125 items (showing {min(len(matched_rows), max_print)}/{len(matched_rows)}):")
        for r in matched_rows[:max_print]:
            print(
                f"    [{r['all_categories']:5s} | rules={r['matched_rules']:5s}] "
                f"{r['target']} (kernels={r['kernels']})"
            )

    if out_csv:
        os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
        fields = [
            "target", "operator", "kernels", "launch_count", "is_125",
            "primary_rule", "primary_category", "all_categories", "matched_rules", "reason",
        ]
        with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(summary_rows)
        print(f"Wrote summary CSV -> {out_csv}")
    return summary_rows


_PYTEST_PLUGIN_SRC = r'''
import hashlib, importlib, json, os, sys
import pytest, torch, triton, triton.compiler, triton.compiler.compiler
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import make_backend
from triton.runtime.autotuner import Autotuner
from triton.runtime.jit import JITFunction

if os.environ.get("TRITON_ASCEND_CLASSIFY_125_CPU_ONLY", "0") == "1":
    _ARCH = os.environ.get("TRITON_ASCEND_CLASSIFY_125_ARCH", "Ascend950PR_9579")
    _TARGET = GPUTarget("npu", _ARCH, 0)
    def _rd(d):
        return torch.device("cpu") if (d is not None and str(d).startswith(("npu", "cuda"))) else d
    def _wf(fn):
        def _w(*a, **kw):
            kw.pop("generator", None)
            if "device" in kw: kw["device"] = _rd(kw["device"])
            return fn(*a, **kw)
        return _w
    for _n in ("empty", "zeros", "ones", "full", "arange", "linspace", "tensor", "as_tensor",
               "randint", "randperm", "eye", "empty_like", "zeros_like", "ones_like", "full_like"):
        if hasattr(torch, _n): setattr(torch, _n, _wf(getattr(torch, _n)))
    torch.randn = lambda *s, **kw: torch.zeros(*s, **{k: (_rd(v) if k == "device" else v) for k, v in kw.items() if k != "generator"})
    torch.rand = torch.randn
    torch.randn_like = lambda t, **kw: torch.zeros_like(t, **{k: (_rd(v) if k == "device" else v) for k, v in kw.items() if k != "generator"})
    torch.rand_like = torch.randn_like
    _orig_to = torch.Tensor.to
    torch.Tensor.to = lambda self, *a, **kw: _orig_to(
        self, *[_rd(x) if isinstance(x, (str, torch.device)) else x for x in a],
        **{k: (_rd(v) if k == "device" else v) for k, v in kw.items()}
    )
    torch.Tensor.npu = lambda self, *a, **k: self
    torch.Tensor.cuda = lambda self, *a, **k: self
    class _NoopCtx:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
    class _FakeProps:
        multi_processor_count = 56
        name = _ARCH
        total_memory = 131072 * 1024 * 1024
    for mod_name in ("npu", "cuda"):
        m = getattr(torch, mod_name, None)
        if m is not None:
            m.is_available = lambda: True
            m.device_count = lambda: 1
            m.current_device = lambda: 0
            m.set_device = lambda *a, **k: None
            m.synchronize = lambda *a, **k: None
            m.empty_cache = lambda: None
            m.manual_seed = lambda *a, **k: None
            m.manual_seed_all = lambda *a, **k: None
            m.device = _NoopCtx
            m.get_device_properties = lambda *a, **k: _FakeProps()
            if hasattr(m, "_lazy_init"): m._lazy_init = lambda: None
    class _FakeUtils:
        def get_arch(self): return _ARCH
        def get_device_properties(self, device=0): return {"num_aicore": 28, "num_vectorcore": 56, "max_shared_mem": 0}
    class _FakeDriver:
        utils = _FakeUtils()
        def get_current_device(self): return 0
        def get_current_target(self): return _TARGET
        def get_current_stream(self, device=0): return 0
        def get_benchmarker(self): return lambda fn, *a, **k: 1.0
        def map_python_to_cpp_type(self, ty): return ty
    triton.runtime.driver.set_active(_FakeDriver())

# Optional profiler bypass for repos that wrap launches in a profiling helper (e.g. test_common:profiling_test)
for _spec in os.environ.get("TRITON_ASCEND_CLASSIFY_125_PATCH_PROFILERS", "test_common:profiling_test").split(","):
    _spec = _spec.strip()
    if ":" not in _spec:
        continue
    _mod_name, _attr_name = _spec.split(":", 1)
    try:
        _mod = importlib.import_module(_mod_name)
        if hasattr(_mod, _attr_name):
            setattr(_mod, _attr_name, lambda fn, *a, **k: fn())
    except Exception:
        pass

class _DummyKernel:
    def __init__(self, name="dummy"):
        self.name = name; self.metadata = {}; self.asm = {}; self.function = None; self.packed_metadata = None
    def launch_metadata(self, *a, **k): return {}
    def run(self, *a, **k): return None

_ORIG_COMPILE = triton.compiler.compiler.compile
def _ttir_only_compile(src, target=None, options=None, _env_vars=None):
    if target is None: target = triton.runtime.driver.active.get_current_target()
    backend = make_backend(target)
    options = backend.parse_options({} if options is None else options) if not hasattr(options, "__dict__") else options
    stages = {}
    backend.add_stages(stages, options, src.language)
    ctx = ir.context(); ir.load_dialects(ctx); backend.load_dialects(ctx)
    mod = src.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(), ctx)
    kname = getattr(src, "name", "") or getattr(getattr(src, "fn", None), "__name__", "")
    md = {"name": kname, "target": target, **options.__dict__}
    md["hash"] = hashlib.sha256(
        f"{kname}-{os.environ.get('TRITON_ASCEND_CLASSIFY_125_CASE_ID','')}-{getattr(src,'constants','')}".encode()
    ).hexdigest()
    stages["ttir"](mod, md)
    return _DummyKernel(kname)

if os.environ.get("TRITON_ASCEND_CLASSIFY_125_TTIR_ONLY", "1") == "1":
    triton.compile = _ttir_only_compile
    triton.compiler.compile = _ttir_only_compile
    triton.compiler.compiler.compile = _ttir_only_compile

_ORIG_AT_RUN = Autotuner.run
def _at_run(self, *args, **kwargs):
    if os.environ.get("TRITON_ASCEND_CLASSIFY_125_FIRST_CONFIG", "0") == "1" and len(self.configs) > 1:
        cfg = self.configs[0]
        self.best_config = cfg
        os.environ["TRITON_ASCEND_CLASSIFY_125_CONFIG"] = json.dumps(
            {"source": "first_config", "kwargs": cfg.kwargs, "num_warps": cfg.num_warps, "num_stages": cfg.num_stages},
            default=str,
        )
        return self.fn.run(*args, **kwargs, **cfg.all_kwargs())
    return _ORIG_AT_RUN(self, *args, **kwargs)
Autotuner.run = _at_run

_CLEARED = set()
_ORIG_JIT_RUN = JITFunction.run
def _jit_run(self, *args, **kwargs):
    k = (os.environ.get("TRITON_ASCEND_CLASSIFY_125_CASE_ID", ""), id(self))
    if k not in _CLEARED:
        _CLEARED.add(k)
        for dc in self.device_caches.values(): dc[0].clear()
    return _ORIG_JIT_RUN(self, *args, **kwargs)
JITFunction.run = _jit_run

def pytest_runtest_setup(item):
    os.environ["TRITON_ASCEND_CLASSIFY_125_CASE_ID"] = item.nodeid
    os.environ["TRITON_ASCEND_CLASSIFY_125_CASE_UID"] = ""
    os.environ["TRITON_ASCEND_CLASSIFY_125_OPERATOR"] = item.module.__name__ if getattr(item, "module", None) else ""
    os.environ["TRITON_ASCEND_CLASSIFY_125_CONFIG"] = "{}"

def pytest_sessionfinish(session, exitstatus):
    if os.environ.get("TRITON_ASCEND_CLASSIFY_125_FAST_EXIT", "1") == "1":
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
'''


def run_pytest_targets(
    targets, out_jsonl, ttir_dump_dir=None, cpu_only=False,
    first_config_only=True, patch_profilers="test_common:profiling_test",
    summary_csv=None, group_by="auto",
):
    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)
    if os.path.exists(out_jsonl):
        os.remove(out_jsonl)
    with tempfile.TemporaryDirectory() as td:
        plugin_path = os.path.join(td, "ttir_classify_125_plugin.py")
        open(plugin_path, "w", encoding="utf-8").write(_PYTEST_PLUGIN_SRC)
        env = os.environ.copy()
        env["PYTHONPATH"] = td + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["TRITON_ASCEND_CLASSIFY_125_OUT"] = os.path.abspath(out_jsonl)
        env["TRITON_ASCEND_CLASSIFY_125_TTIR_ONLY"] = "1"
        env["TRITON_ASCEND_CLASSIFY_125_CPU_ONLY"] = "1" if cpu_only else "0"
        env["TRITON_ASCEND_CLASSIFY_125_FIRST_CONFIG"] = "1" if first_config_only else "0"
        env["TRITON_ASCEND_CLASSIFY_125_PATCH_PROFILERS"] = patch_profilers or ""
        if ttir_dump_dir:
            env["TRITON_ASCEND_CLASSIFY_125_TTIR_DIR"] = os.path.abspath(ttir_dump_dir)
        cmd = [sys.executable, "-m", "pytest", "-p", "ttir_classify_125_plugin", "-q", "--tb=line", *targets]
        subprocess.run(cmd, env=env)
    if os.path.exists(out_jsonl):
        summarize_jsonl(out_jsonl, out_csv=summary_csv, group_by=group_by)


def main():
    ap = argparse.ArgumentParser(description="Triton-Ascend 125-Category Operator TTIR Classifier CLI")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit tests")
    ap.add_argument("--ttir-dir", help="Offline classify all *.ttir files in a directory")
    ap.add_argument("--pytest", nargs="+", help="Run pytest target(s) in TTIR-only classify mode")
    ap.add_argument("--summarize", help="Summarize an existing JSONL output by case/operator/kernel")
    ap.add_argument(
        "--group-by",
        choices=["auto", "case", "operator", "kernel"],
        default="auto",
        help="Aggregation level for --summarize / --pytest summary (default: auto)",
    )
    ap.add_argument("--out", default="/tmp/classify_125_out.jsonl", help="Output JSONL or CSV path")
    ap.add_argument("--summary-csv", default=None, help="Optional aggregated summary CSV path for --pytest")
    ap.add_argument("--ttir-dump-dir", default=None, help="Optional dir to dump raw .ttir files")
    ap.add_argument("--cpu-ttir-only", action="store_true", help="Run without NPU device (pure CPU TTIR compile)")
    ap.add_argument("--all-configs", action="store_true", help="Do not trim autotuner to first config")
    ap.add_argument(
        "--patch-profilers",
        default="test_common:profiling_test",
        help="Comma-separated module:func profiler wrappers to bypass as fn()",
    )
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    elif args.ttir_dir:
        run_ttir_dir(args.ttir_dir, args.out if args.out.endswith(".csv") else None)
    elif args.summarize:
        out_csv = args.summary_csv or (args.out if args.out.endswith(".csv") else None)
        summarize_jsonl(args.summarize, out_csv=out_csv, group_by=args.group_by)
    elif args.pytest:
        run_pytest_targets(
            args.pytest, args.out, args.ttir_dump_dir,
            args.cpu_ttir_only, not args.all_configs, args.patch_profilers,
            args.summary_csv, args.group_by,
        )
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
