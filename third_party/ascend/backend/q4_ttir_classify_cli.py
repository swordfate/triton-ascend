# -*- coding: utf-8 -*-
"""Reusable CLI to classify Triton kernels into 05 (Rules 2/3) and 01 (Rule 4).

Usage examples:
  # 1. Self-test all 11 acceptance & edge-case checks
  python -m triton.backends.ascend.q4_ttir_classify_cli --self-test

  # 2. Classify an existing directory of .ttir files
  python -m triton.backends.ascend.q4_ttir_classify_cli --ttir-dir /root/work/q4_classify/ttir_all --out /tmp/out.csv

  # 3. Compile-only classify any new pytest test file(s) without profiler (pure CPU, no NPU needed)
  python -m triton.backends.ascend.q4_ttir_classify_cli --pytest path/to/test_new_op.py --out /tmp/new_op.jsonl --cpu-ttir-only
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter

from .ttir_classify import classify_ttir


SELF_TESTS = [
    ("pool_2x64_axis0_exact256B_none", """
    tt.func public @pool_k(%x: tensor<2x64xf32>) {
      %0 = "tt.reduce"(%x) <{axis = 0 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %c = arith.maxnumf %a, %b : f32
        tt.reduce.return %c : f32
      }) : (tensor<2x64xf32>) -> tensor<64xf32>
      tt.return
    }""", "none", None),
    ("reduce_16x8_axis1_rule2", """
    tt.func public @r_16x8(%x: tensor<16x8xf32>) {
      %0 = "tt.reduce"(%x) <{axis = 1 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %c = arith.addf %a, %b : f32
        tt.reduce.return %c : f32
      }) : (tensor<16x8xf32>) -> tensor<16xf32>
      tt.return
    }""", 2, "05"),
    ("reduce_128x16_axis0_tail64B_rule2", """
    tt.func public @r_128x16(%x: tensor<128x16xf32>) {
      %0 = "tt.reduce"(%x) <{axis = 0 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %c = arith.addf %a, %b : f32
        tt.reduce.return %c : f32
      }) : (tensor<128x16xf32>) -> tensor<16xf32>
      tt.return
    }""", 2, "05"),
    ("reduce_16x128_max_none", """
    tt.func public @r_16x128_max(%x: tensor<16x128xf32>) {
      %0 = "tt.reduce"(%x) <{axis = 1 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %c = arith.maxnumf %a, %b : f32
        tt.reduce.return %c : f32
      }) : (tensor<16x128xf32>) -> tensor<16xf32>
      tt.return
    }""", "none", None),
    ("reduce_16x128_prod_rule3", """
    tt.func public @r_16x128_prod(%x: tensor<16x128xf32>) {
      %0 = "tt.reduce"(%x) <{axis = 1 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %c = arith.mulf %a, %b : f32
        tt.reduce.return %c : f32
      }) : (tensor<16x128xf32>) -> tensor<16xf32>
      tt.return
    }""", 3, "05"),
    ("reduce_16x128_xor_none", """
    tt.func public @r_16x128_xor(%x: tensor<16x128xi32>) {
      %0 = "tt.reduce"(%x) <{axis = 1 : i32}> ({
      ^bb0(%a: i32, %b: i32):
        %c = arith.xori %a, %b : i32
        tt.reduce.return %c : i32
      }) : (tensor<16x128xi32>) -> tensor<16xi32>
      tt.return
    }""", "none", None),
    ("reduce_16x64_prod_exact256B_none", """
    tt.func public @r_16x64_prod(%x: tensor<16x64xf32>) {
      %0 = "tt.reduce"(%x) <{axis = 1 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %c = arith.mulf %a, %b : f32
        tt.reduce.return %c : f32
      }) : (tensor<16x64xf32>) -> tensor<16xf32>
      tt.return
    }""", "none", None),
    ("vec_2x64_f32_add_exact256B_none", """
    tt.func public @add_2x64(%x: tensor<2x64xf32>, %y: tensor<2x64xf32>) {
      %z = arith.addf %x, %y : tensor<2x64xf32>
      tt.return
    }""", "none", None),
    ("extent1_rq1_scalar_fold_none", """
    tt.func public @rq1(%x: tensor<1xf32>, %y: tensor<1xf32>) {
      %0 = "tt.reduce"(%x) <{axis = 0 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %c = arith.addf %a, %b : f32
        tt.reduce.return %c : f32
      }) : (tensor<1xf32>) -> f32
      %z = arith.addf %x, %y : tensor<1xf32>
      tt.return
    }""", "none", None),
    ("index_addr_int_excluded_none", """
    tt.func public @idx_only(%base: !tt.ptr<f32>) {
      %r = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
      %s = tt.splat %base : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
      %o = arith.muli %r, %r : tensor<16xi32>
      %p = tt.addptr %s, %o : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
      %v = tt.load %p : tensor<16x!tt.ptr<f32>>
      tt.return
    }""", "none", None),
    ("short_fp_vec_16x32_rule4", """
    tt.func public @vec_16x32(%x: tensor<16x32xf32>, %y: tensor<16x32xf32>) {
      %z = arith.subf %x, %y : tensor<16x32xf32>
      tt.return
    }""", 4, "01"),
]


def run_self_test():
    for name, ir, exp_r, exp_c in SELF_TESTS:
        res = classify_ttir(ir)
        assert res["rule"] == exp_r and res["class"] == exp_c, f"FAIL {name}: {res}"
        print(f"[PASS] {name}: rule={res['rule']} class={res['class']}")
    print(f"All {len(SELF_TESTS)} self-tests passed.")


def run_ttir_dir(ttir_dir, out_csv=None):
    files = sorted(glob.glob(os.path.join(ttir_dir, "**", "*.ttir"), recursive=True))
    cnt = Counter()
    rows = []
    for fp in files:
        res = classify_ttir(open(fp, encoding="utf-8", errors="replace").read())
        cnt[(res["rule"], res["class"])] += 1
        rows.append((os.path.basename(fp), res["kernel"], res["rule"], res["class"] or "none", res["early_exit_reason"]))
    print(f"Scanned {len(files)} TTIR files:")
    for k, v in sorted(cnt.items(), key=lambda x: str(x[0])):
        print(f"  rule={str(k[0]):4s} class={str(k[1]):4s}: {v}")
    if out_csv:
        with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ttir_file", "kernel", "rule", "class", "early_exit_reason"])
            w.writerows(rows)
        print("Wrote", out_csv)


_PYTEST_PLUGIN_SRC = r'''
import hashlib, json, os, sys
import pytest, torch, triton, triton.compiler, triton.compiler.compiler
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import make_backend
from triton.runtime.autotuner import Autotuner
from triton.runtime.jit import JITFunction

if os.environ.get("Q4_NO_NPU", "0") == "1":
    _ARCH = os.environ.get("Q4_NPU_ARCH", "Ascend950PR_9579")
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

try:
    import test_common
    test_common.profiling_test = lambda fn, *a, **k: fn()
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
    md["hash"] = hashlib.sha256(f"{kname}-{os.environ.get('Q4_CASE_ID','')}-{getattr(src,'constants','')}".encode()).hexdigest()
    stages["ttir"](mod, md)
    return _DummyKernel(kname)

if os.environ.get("Q4_TTIR_ONLY", "1") == "1":
    triton.compile = _ttir_only_compile
    triton.compiler.compile = _ttir_only_compile
    triton.compiler.compiler.compile = _ttir_only_compile

_ORIG_AT_RUN = Autotuner.run
def _at_run(self, *args, **kwargs):
    if os.environ.get("Q4_FIRST_CONFIG_ONLY", "0") == "1" and len(self.configs) > 1:
        cfg = self.configs[0]
        self.best_config = cfg
        os.environ["Q4_CURRENT_CONFIG"] = json.dumps({"source": "first_config", "kwargs": cfg.kwargs, "num_warps": cfg.num_warps, "num_stages": cfg.num_stages}, default=str)
        return self.fn.run(*args, **kwargs, **cfg.all_kwargs())
    return _ORIG_AT_RUN(self, *args, **kwargs)
Autotuner.run = _at_run

_CLEARED = set()
_ORIG_JIT_RUN = JITFunction.run
def _jit_run(self, *args, **kwargs):
    k = (os.environ.get("Q4_CASE_ID", ""), id(self))
    if k not in _CLEARED:
        _CLEARED.add(k)
        for dc in self.device_caches.values(): dc[0].clear()
    return _ORIG_JIT_RUN(self, *args, **kwargs)
JITFunction.run = _jit_run

def pytest_runtest_setup(item):
    os.environ["Q4_CASE_ID"] = item.nodeid
    os.environ["Q4_CASE_JSON_ID"] = ""
    os.environ["Q4_CASE_ENTRY"] = item.module.__name__ if getattr(item, "module", None) else ""
    os.environ["Q4_CURRENT_CONFIG"] = "{}"
'''


def run_pytest_targets(targets, out_jsonl, ttir_dump_dir=None, cpu_only=False, first_config_only=True):
    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)
    if os.path.exists(out_jsonl):
        os.remove(out_jsonl)
    with tempfile.TemporaryDirectory() as td:
        plugin_path = os.path.join(td, "q4_ttir_plugin.py")
        open(plugin_path, "w", encoding="utf-8").write(_PYTEST_PLUGIN_SRC)
        env = os.environ.copy()
        env["PYTHONPATH"] = td + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["Q4_CLASSIFY_OUT"] = os.path.abspath(out_jsonl)
        env["Q4_TTIR_ONLY"] = "1"
        env["Q4_NO_NPU"] = "1" if cpu_only else "0"
        env["Q4_FIRST_CONFIG_ONLY"] = "1" if first_config_only else "0"
        if ttir_dump_dir:
            env["Q4_TTIR_DUMP_DIR"] = os.path.abspath(ttir_dump_dir)
        cmd = [sys.executable, "-m", "pytest", "-p", "q4_ttir_plugin", "-q", "--tb=line", *targets]
        subprocess.run(cmd, env=env)
    if os.path.exists(out_jsonl):
        recs = [json.loads(ln) for ln in open(out_jsonl, encoding="utf-8") if ln.strip()]
        cnt = Counter((r["rule"], r["class"]) for r in recs)
        print(f"\nClassified {len(recs)} kernel launches -> {out_jsonl}")
        for k, v in sorted(cnt.items(), key=lambda x: str(x[0])):
            print(f"  rule={str(k[0]):4s} class={str(k[1]):4s}: {v}")


def main():
    ap = argparse.ArgumentParser(description="Q4 TTIR 01/05 Classifier CLI")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit tests")
    ap.add_argument("--ttir-dir", help="Offline classify all *.ttir files in a directory")
    ap.add_argument("--pytest", nargs="+", help="Run pytest target(s) in TTIR-only classify mode")
    ap.add_argument("--out", default="/tmp/q4_ttir_classify_out.jsonl", help="Output JSONL or CSV path")
    ap.add_argument("--ttir-dump-dir", default=None, help="Optional dir to dump raw .ttir files")
    ap.add_argument("--cpu-ttir-only", action="store_true", help="Run without NPU device (pure CPU TTIR compile)")
    ap.add_argument("--all-configs", action="store_true", help="Do not trim autotuner to first config")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    elif args.ttir_dir:
        run_ttir_dir(args.ttir_dir, args.out if args.out.endswith(".csv") else None)
    elif args.pytest:
        run_pytest_targets(args.pytest, args.out, args.ttir_dump_dir, args.cpu_ttir_only, not args.all_configs)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
