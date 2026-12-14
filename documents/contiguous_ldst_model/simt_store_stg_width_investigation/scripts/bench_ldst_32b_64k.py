#!/usr/bin/env python3
"""Standalone load/store timing sweep (32 B .. 64 KB, grid=56) on Ascend 950PR.

Follows `documents/triton_ldst_timing` + `experiments/common/ldst_common.py` discipline:
  1. SIMD: `MOV $0, SYS_CNT` (fixed 1 GHz wall clock, 1 tick = 1 ns) + double `tl.debug_barrier()`.
  2. SIMT (`compile_mode="simt_only"`, `num_warps=4`, `superblock_factor in {1,2,4,8,16}`):
     - TTIR patch `MOV $0, SYS_CNT` -> `ascend_dpx.clock64`.
     - Immediately stores `t0` to `TIME + pid * 16` (128B/program, zero false sharing)
       so SIMT compiler CANNOT sink pure `clock64` past the measured `load`/`store`!
     - Patches `_get_auto_blockify_blacklist_reasons` for clock kernels so `superblock_factor`
       is NOT silently disabled by inline-asm blacklist!
     - Wakes up NPU to production boost clock and validates `rate_med >= 1000 tick/us`
       via same-session interleaved R1 vs R128 profiler diff.
  3. Measures BOTH `cold` (1 GiB rotating HBM pool, evicting 128 MiB L2) and `hot` (fixed L2 buffer),
     plus a `grid = 56 * F` cold full-56-core control at 4 KB / 16 KB / 64 KB.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import torch
import torch_npu
import torch_npu.profiler as np_prof
from torch_npu.profiler import ProfilerActivity
import triton
import triton.language as tl

os.environ.setdefault("TASK_QUEUE_ENABLE", "0")

CLK_ASM = "MOV $0, SYS_CNT"
PATCH_RE = re.compile(r'tt\.elementwise_inline_asm "MOV \$0, SYS_CNT"[^>]*-> i64')
SIMT_RES_RE = re.compile(r"Stack size:\s*(\d+)\s*bytes,\s*Used register number:\s*(\d+)")
_ORIG_RUN = subprocess.run
_LAST_COMPILE: dict = {}


def allow_auto_blockify_for_clock_kernels():
    """Let clock-instrumented kernels pass the inline-asm AutoBlockify blacklist."""
    _ut = importlib.import_module("triton.backends.ascend.utils")
    importlib.import_module("triton.backends.ascend.compiler")
    orig = getattr(_ut, "_get_auto_blockify_blacklist_reasons", None)
    if orig is None or getattr(orig, "_ldst_patched", False):
        return

    def reasons(ir_text):
        r = orig(ir_text)
        if CLK_ASM in ir_text:
            r = [x for x in r if x != "inline elementwise assembly"]
        return r

    reasons._ldst_patched = True
    for _, mod in list(sys.modules.items()):
        if mod is not None and getattr(mod, "_get_auto_blockify_blacklist_reasons", None) is orig:
            mod._get_auto_blockify_blacklist_reasons = reasons


def _hooked_run(cmd, *a, **kw):
    if not (isinstance(cmd, (list, tuple)) and cmd and "bishengir" in Path(str(cmd[0])).name):
        return _ORIG_RUN(cmd, *a, **kw)
    args = [str(c) for c in cmd]
    if "--help" in args:
        return _ORIG_RUN(cmd, *a, **kw)
    pure_simt = any(c == "--pure-simt" or c.startswith("--pure-simt=") for c in args)
    patched = 0
    for arg in cmd[1:]:
        p = Path(str(arg))
        if p.suffix in (".ttir", ".mlir", ".ll") and p.is_file():
            text = p.read_text()
            if CLK_ASM in text and pure_simt:
                new, n = PATCH_RE.subn("ascend_dpx.clock64", text)
                if n:
                    p.write_text(new)
                    patched = n
            break
    res = _ORIG_RUN(cmd, *a, **kw)
    out_txt = (res.stdout.decode(errors="replace") if isinstance(res.stdout, bytes) else (res.stdout or ""))
    err_txt = (res.stderr.decode(errors="replace") if isinstance(res.stderr, bytes) else (res.stderr or ""))
    stacks, regs = [], []
    for m in SIMT_RES_RE.finditer(out_txt + "\n" + err_txt):
        stacks.append(int(m.group(1)))
        regs.append(int(m.group(2)))
    _LAST_COMPILE.clear()
    _LAST_COMPILE.update({
        "pure_simt": pure_simt,
        "patched": patched,
        "auto_blockify": any("--enable-auto-blockify" in c for c in args),
        "sbf": next((c.split("=")[-1] for c in args if c.startswith("--super-block-factor=")), "1"),
        "stack_bytes": max(stacks) if stacks else None,
        "used_regs": max(regs) if regs else None,
    })
    return res


subprocess.run = _hooked_run


@triton.jit
def _clock():
    return tl.inline_asm_elementwise(
        asm="MOV $0, SYS_CNT",
        constraints="=l,~{memory}",
        args=[],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit(do_not_specialize=["rounds"])
def lat_load(X, OUT, TIME, rounds, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    tl.debug_barrier()
    t0 = _clock()
    tl.store(TIME + pid * 16, t0)
    for _ in range(rounds):
        acc += tl.load(X + offs)
        tl.debug_barrier()
    tl.debug_barrier()
    t1 = _clock()
    tl.store(TIME + pid * 16 + 1, t1)
    tl.store(OUT + offs, acc)


@triton.jit(do_not_specialize=["rounds"])
def lat_store(D, TIME, rounds, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.full([BLOCK], 1.0, dtype=tl.float32) + pid.to(tl.float32) * 0.01
    tl.debug_barrier()
    t0 = _clock()
    tl.store(TIME + pid * 16, t0)
    for _ in range(rounds):
        tl.store(D + offs, v)
        tl.debug_barrier()
    tl.debug_barrier()
    t1 = _clock()
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit
def win_load(X, OUT, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    tl.debug_barrier()
    t0 = _clock()
    tl.store(TIME + pid * 16, t0)
    acc += tl.load(X + offs)
    tl.debug_barrier()
    t1 = _clock()
    tl.store(TIME + pid * 16 + 1, t1)
    tl.store(OUT + offs, acc)


@triton.jit
def win_store(D, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.full([BLOCK], 1.0, dtype=tl.float32) + pid.to(tl.float32) * 0.01
    tl.debug_barrier()
    t0 = _clock()
    tl.store(TIME + pid * 16, t0)
    tl.store(D + offs, v)
    tl.debug_barrier()
    t1 = _clock()
    tl.store(TIME + pid * 16 + 1, t1)


def _kw(mode: str, num_warps: int, factor: int) -> dict:
    kw = dict(compile_mode=mode, num_warps=num_warps)
    if mode == "simt_only":
        kw["superblock_factor"] = factor
    return kw


def wake_npu():
    """Run brief heavy matmuls so NPU DVFS ramps up to production boost frequency (~1.65 GHz)."""
    a = torch.randn((2048, 2048), dtype=torch.float16, device="npu")
    b = torch.randn((2048, 2048), dtype=torch.float16, device="npu")
    for _ in range(15):
        _ = a @ b
    torch.npu.synchronize()


def calibrate_simt_rate(op: str, grid: int, num_warps: int, rcal: int, npair: int, workdir: Path) -> dict:
    """Calibrate SIMT CLOCK64 rate (tick/us) in production DVFS state (>= 1000 tick/us)."""
    fn = lat_load if op == "load" else lat_store
    csvname = "lat_" + op
    blk = 8  # 32 B
    n_elems = grid * blk
    time_buf = torch.zeros(grid * 16, dtype=torch.int64, device="npu")
    if op == "load":
        x = torch.rand(n_elems, dtype=torch.float32, device="npu")
        out = torch.zeros(n_elems, dtype=torch.float32, device="npu")
        args = (x, out, time_buf)
    else:
        d = torch.zeros(n_elems, dtype=torch.float32, device="npu")
        args = (d, time_buf)
    kw = _kw("simt_only", num_warps, 1)

    for attempt in range(1, 5):
        wake_npu()
        for _ in range(3):
            for r in (1, rcal):
                time_buf.fill_(-1)
                fn[(grid,)](*args, rounds=r, BLOCK=blk, **kw)
                torch.npu.synchronize()

        trace = workdir / f"trace_simt_{op}_a{attempt}"
        shutil.rmtree(trace, ignore_errors=True)
        ticks = {1: [], rcal: []}
        with np_prof.profile(
            activities=[ProfilerActivity.NPU],
            on_trace_ready=np_prof.tensorboard_trace_handler(str(trace)),
        ):
            for _ in range(npair):
                for r in (1, rcal):
                    time_buf.fill_(-1)
                    fn[(grid,)](*args, rounds=r, BLOCK=blk, **kw)
                    torch.npu.synchronize()
                    t = time_buf.cpu().tolist()
                    ticks[r].append([t[16 * p + 1] - t[16 * p] for p in range(grid)])

        files = list(trace.rglob("kernel_details.csv"))
        with open(files[0]) as fh:
            durs = [
                float(row["Duration(us)"])
                for row in csv.DictReader(fh)
                if (row.get("Name") or "").startswith(csvname)
            ]
        shutil.rmtree(trace, ignore_errors=True)
        if len(durs) != 2 * npair:
            continue
        prof1 = statistics.median(durs[0::2])
        profR = statistics.median(durs[1::2])
        dp = profR - prof1
        if dp <= 0:
            continue
        t1_med = [statistics.median(c) for c in zip(*ticks[1])]
        tR_med = [statistics.median(c) for c in zip(*ticks[rcal])]
        rates = [(tr - t1) / dp for t1, tr in zip(t1_med, tR_med)]
        rate_med = statistics.median(rates)
        rate_max = max(rates)
        win_r = statistics.median([tr / r * 1000.0 for tr, r in zip(tR_med, rates)])
        wop = win_r / (profR * 1000.0)
        info = {
            "op": op,
            "attempt": attempt,
            "prof1_us": round(prof1, 3),
            "profR_us": round(profR, 3),
            "rate_med_tick_per_us": round(rate_med, 2),
            "rate_min": round(min(rates), 2),
            "rate_max": round(rate_max, 2),
            "win_over_prof": round(wop, 3),
        }
        print(f"CALIB simt_only {op:5s} attempt={attempt}: {info}", flush=True)
        if rate_med >= 1000.0:
            return info
    raise RuntimeError(f"Failed to calibrate SIMT {op} at production clock (>=1000 tick/us)")


class ColdPool:
    """1 GiB pool returning fresh 4KB-aligned non-overlapping slices to miss 128 MiB L2."""

    def __init__(self, total_bytes: int = 1024 * 1024 * 1024):
        n_f32 = total_bytes // 4
        self.buf = torch.empty(n_f32, dtype=torch.float32, device="npu")
        self.buf.fill_(1.25)
        torch.npu.synchronize()
        self.n_f32 = n_f32
        self.cursor = 0

    def next_slice(self, n_elems: int) -> torch.Tensor:
        step = ((n_elems + 1023) // 1024) * 1024
        if step > self.n_f32:
            raise ValueError(f"requested {step * 4} B exceeds pool")
        if self.cursor + step > self.n_f32:
            self.cursor = 0
        sl = self.buf[self.cursor : self.cursor + n_elems]
        self.cursor += step
        return sl


def measure_point(
    mode: str,
    op: str,
    nbytes: int,
    grid: int,
    num_warps: int,
    factor: int,
    rate_tick_per_us: float,
    residency: str,
    pool: ColdPool,
    launches: int,
) -> dict:
    fn = win_load if op == "load" else win_store
    blk = nbytes // 4
    n_elems = grid * blk
    time_buf = torch.zeros(grid * 16, dtype=torch.int64, device="npu")
    out_buf = torch.zeros(n_elems, dtype=torch.float32, device="npu") if op == "load" else None
    fixed_buf = (
        torch.empty(n_elems, dtype=torch.float32, device="npu").fill_(1.25)
        if residency == "hot"
        else None
    )
    kw = _kw(mode, num_warps, factor)
    _LAST_COMPILE.clear()

    # 2 warmups (compile + discard cold JIT launch)
    for _ in range(2):
        data_buf = fixed_buf if residency == "hot" else pool.next_slice(n_elems)
        time_buf.fill_(-1)
        if op == "load":
            fn[(grid,)](data_buf, out_buf, time_buf, BLOCK=blk, **kw)
        else:
            fn[(grid,)](data_buf, time_buf, BLOCK=blk, **kw)
        torch.npu.synchronize()

    comp_meta = dict(_LAST_COMPILE)
    per_launch_ppmax = []
    per_launch_med = []
    per_launch_span = []
    for _ in range(launches):
        data_buf = fixed_buf if residency == "hot" else pool.next_slice(n_elems)
        time_buf.fill_(-1)
        if op == "load":
            fn[(grid,)](data_buf, out_buf, time_buf, BLOCK=blk, **kw)
        else:
            fn[(grid,)](data_buf, time_buf, BLOCK=blk, **kw)
        torch.npu.synchronize()
        t = time_buf.cpu().tolist()
        t0s = [t[16 * p] for p in range(grid)]
        t1s = [t[16 * p + 1] for p in range(grid)]
        diffs = [h - l for h, l in zip(t1s, t0s)]
        per_launch_ppmax.append(max(diffs))
        per_launch_med.append(statistics.median(diffs))
        if mode == "simd":
            per_launch_span.append(max(t1s) - min(t0s))

    ppmax_ticks = statistics.median(per_launch_ppmax)
    med_ticks = statistics.median(per_launch_med)
    ppmax_ns = ppmax_ticks * 1000.0 / rate_tick_per_us
    med_ns = med_ticks * 1000.0 / rate_tick_per_us
    total_bytes = grid * nbytes
    bw_ppmax_gbs = total_bytes / ppmax_ns if ppmax_ns > 0 else 0.0

    rec = {
        "status": "OK",
        "op": op,
        "mode": mode,
        "W": num_warps,
        "F": factor,
        "grid": grid,
        "phys_cores": min(56, (grid + factor - 1) // factor),
        "bytes": nbytes,
        "residency": residency,
        "ppmax_ns": round(ppmax_ns, 1),
        "prog_med_ns": round(med_ns, 1),
        "bw_ppmax_gbs": round(bw_ppmax_gbs, 2),
        "compile": comp_meta,
    }
    if mode == "simd":
        span_ns = statistics.median(per_launch_span) * 1000.0 / rate_tick_per_us
        rec["span_ns"] = round(span_ns, 1)
        rec["bw_span_gbs"] = round(total_bytes / span_ns, 2) if span_ns > 0 else 0.0
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--grid", type=int, default=56)
    ap.add_argument("--launches", type=int, default=9)
    ap.add_argument("--rcal", type=int, default=128)
    ap.add_argument("--pairs", type=int, default=8)
    ap.add_argument(
        "--bytes",
        type=int,
        nargs="+",
        default=[32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536],
    )
    ap.add_argument("--factors", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--residencies", nargs="+", default=["cold", "hot"])
    ap.add_argument("--out", type=Path, default=Path("/tmp/ldst_sweep_32b_64k/results_v2.json"))
    args = ap.parse_args()

    torch_npu.npu.set_device(args.device)
    allow_auto_blockify_for_clock_kernels()
    workdir = args.out.parent
    workdir.mkdir(parents=True, exist_ok=True)

    pool = ColdPool(1024 * 1024 * 1024)
    calibs = {
        "simd_store": {"rate_med_tick_per_us": 1000.0, "note": "fixed 1 GHz SYS_CNT"},
        "simd_load": {"rate_med_tick_per_us": 1000.0, "note": "fixed 1 GHz SYS_CNT"},
    }
    for op in ("store", "load"):
        calibs[f"simt_only_{op}"] = calibrate_simt_rate(
            op, args.grid, 4, args.rcal, args.pairs, workdir
        )

    configs = [("simd", 4, 1)] + [("simt_only", 4, f) for f in args.factors]
    results = []

    for residency in args.residencies:
        for op in ("store", "load"):
            wake_npu()
            for mode, w, f in configs:
                rate = calibs[f"{mode}_{op}"]["rate_med_tick_per_us"]
                for nb in args.bytes:
                    try:
                        rec = measure_point(
                            mode, op, nb, args.grid, w, f, rate, residency, pool, args.launches
                        )
                    except Exception as exc:
                        rec = {
                            "status": "FAIL",
                            "op": op,
                            "mode": mode,
                            "W": w,
                            "F": f,
                            "grid": args.grid,
                            "bytes": nb,
                            "residency": residency,
                            "error": f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
                        }
                    results.append(rec)
                    if rec["status"] == "OK":
                        cm = rec["compile"]
                        info = f" sbf={cm.get('sbf')} ab={cm.get('auto_blockify')} stk={cm.get('stack_bytes')} reg={cm.get('used_regs')}" if cm else ""
                        print(
                            f"{residency:4s} {op:5s} {mode:9s} F={f:2d} B={nb:5d}B: "
                            f"ppmax={rec['ppmax_ns']:8.1f}ns bw={rec['bw_ppmax_gbs']:7.2f} GB/s{info}",
                            flush=True,
                        )
                    else:
                        print(
                            f"{residency:4s} {op:5s} {mode:9s} F={f:2d} B={nb:5d}B: FAIL {rec['error']}",
                            flush=True,
                        )

    # Control: full 56 physical cores (grid = 56 * F) at cold 4KB, 16KB
    controls = []
    for op in ("store", "load"):
        wake_npu()
        rate = calibs[f"simt_only_{op}"]["rate_med_tick_per_us"]
        for f in (2, 4, 8):
            g_full = 56 * f
            for nb in (4096, 16384):
                try:
                    rec = measure_point(
                        "simt_only", op, nb, g_full, 4, f, rate, "cold", pool, args.launches
                    )
                except Exception as exc:
                    rec = {
                        "status": "FAIL",
                        "op": op,
                        "mode": "simt_only",
                        "W": 4,
                        "F": f,
                        "grid": g_full,
                        "bytes": nb,
                        "residency": "cold",
                        "error": f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
                    }
                controls.append(rec)
                if rec["status"] == "OK":
                    print(
                        f"CTRL_56C cold {op:5s} simt_only F={f:2d} grid={g_full:3d} B={nb:5d}B: "
                        f"ppmax={rec['ppmax_ns']:8.1f}ns bw={rec['bw_ppmax_gbs']:7.2f} GB/s",
                        flush=True,
                    )

    payload = {
        "calibrations": calibs,
        "results": results,
        "full56_controls": controls,
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("ALL_DONE_V2", len(results), flush=True)


if __name__ == "__main__":
    main()
