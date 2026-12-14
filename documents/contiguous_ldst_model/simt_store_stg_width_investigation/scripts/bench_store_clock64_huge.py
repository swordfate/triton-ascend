#!/usr/bin/env python3
"""Huge-grid Cold Store sweep using `clock64 + debug_barrier + store(TIME)` on OUR triton-ascend.

Runs the exact same 72 Cold Store points (32 B .. 64 KB x {SIMD, SIMT W4 F=1/2/4/8/16},
same grids 4,480 .. 64,512 and 512 MiB rotating ColdPool) as `bench_ldst_huge_grid.py`,
but instruments every logical program with:
    tl.debug_barrier()
    t0 = _clock()
    tl.store(TIME + pid * 16, t0)
    tl.store(D + offs, v)
    tl.debug_barrier()
    t1 = _clock()
    tl.store(TIME + pid * 16 + 1, t1)

Records for every point:
  - In-kernel `t1 - t0` (median, mean, p10, p90, first-wave median, last-wave median)
  - Implied 56-core wave time (`clk_mean_ns / F`) and BW (`56 * F * B / clk_mean_ns`)
  - Instrumented whole-kernel time via `torch.npu.Event` (avg_us, min_us, ns/w56, bw_gbs)
  - Compiler metadata (`auto_blockify`, `sbf`, `patched`, `used_regs`, `stack_bytes`)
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


def wake_npu():
    a = torch.randn((2048, 2048), dtype=torch.float16, device="npu")
    b = torch.randn((2048, 2048), dtype=torch.float16, device="npu")
    for _ in range(15):
        _ = a @ b
    torch.npu.synchronize()


def calibrate_simt_rate(num_warps: int, rcal: int, npair: int, workdir: Path) -> dict:
    grid = 56
    blk = 8  # 32 B
    d = torch.zeros(grid * blk, dtype=torch.float32, device="npu")
    time_buf = torch.zeros(grid * 16, dtype=torch.int64, device="npu")
    kw = dict(compile_mode="simt_only", num_warps=num_warps, superblock_factor=1, logical_program_count_hint=grid)

    for attempt in range(1, 5):
        wake_npu()
        for _ in range(3):
            for r in (1, rcal):
                time_buf.fill_(-1)
                lat_store[(grid,)](d, time_buf, rounds=r, BLOCK=blk, **kw)
                torch.npu.synchronize()

        trace = workdir / f"trace_simt_store_a{attempt}"
        shutil.rmtree(trace, ignore_errors=True)
        ticks = {1: [], rcal: []}
        with np_prof.profile(
            activities=[ProfilerActivity.NPU],
            on_trace_ready=np_prof.tensorboard_trace_handler(str(trace)),
        ):
            for _ in range(npair):
                for r in (1, rcal):
                    time_buf.fill_(-1)
                    lat_store[(grid,)](d, time_buf, rounds=r, BLOCK=blk, **kw)
                    torch.npu.synchronize()
                    t = time_buf.view(grid, 16)[:, :2].cpu()
                    ticks[r].append((t[:, 1] - t[:, 0]).tolist())

        files = list(trace.rglob("kernel_details.csv"))
        with open(files[0]) as fh:
            durs = [
                float(row["Duration(us)"])
                for row in csv.DictReader(fh)
                if "lat_store" in row.get("Name", "")
            ]
        shutil.rmtree(trace, ignore_errors=True)
        d1, d2 = durs[0::2], durs[1::2]
        rates = []
        for i in range(min(len(d1), len(d2))):
            du = d2[i] - d1[i]
            dt = max(ticks[rcal][i]) - max(ticks[1][i])
            if du > 1.0 and dt > 0:
                rates.append(dt / du)
        med = statistics.median(rates)
        if med >= 1000.0:
            return {"rate_med": round(med, 2), "rates": [round(x, 1) for x in rates], "attempt": attempt}
        print(f"  [warn] attempt {attempt} SIMT rate={med:.1f} < 1000, retrying...")
    raise RuntimeError(f"SIMT rate calibration failed: {rates}")


class ColdPool:
    """512 MiB pool returning fresh 4KB-aligned slices."""

    def __init__(self, total_bytes: int = 512 * 1024 * 1024):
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


def choose_grid(nbytes: int, target_bytes: int = 280 * 1024 * 1024, max_grid: int = 64512) -> int:
    unit = 56 * 16  # 896
    raw = (target_bytes + nbytes - 1) // nbytes
    g = ((raw + unit - 1) // unit) * unit
    g = min(g, (max_grid // unit) * unit)
    g = max(g, unit * 5)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("/tmp/ldst_huge_grid/results_store_clk64.json"))
    ap.add_argument("--n-launch", type=int, default=7)
    ap.add_argument("--warmup", type=int, default=3)
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    allow_auto_blockify_for_clock_kernels()
    print(f"TRITON_FILE: {triton.__file__}", flush=True)

    workdir = args.out.parent
    workdir.mkdir(parents=True, exist_ok=True)

    simt_cal = calibrate_simt_rate(num_warps=4, rcal=128, npair=6, workdir=workdir)
    print(f"SIMT_CAL: {simt_cal}", flush=True)
    simd_rate = 1000.0
    simt_rate = simt_cal["rate_med"]

    pool = ColdPool(512 * 1024 * 1024)
    time_buf_full = torch.zeros(64512 * 16, dtype=torch.int64, device="npu")

    sizes = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
    configs = [
        ("simd", 4, 1),
        ("simt_only", 4, 1),
        ("simt_only", 4, 2),
        ("simt_only", 4, 4),
        ("simt_only", 4, 8),
        ("simt_only", 4, 16),
    ]

    results = []
    for mode, w, f in configs:
        rate = simd_rate if mode == "simd" else simt_rate
        wake_npu()
        for nb in sizes:
            blk = nb // 4
            grid = choose_grid(nb)
            waves_56c = grid // 56
            total_bytes = grid * nb
            n_elems = grid * blk
            time_buf = time_buf_full[: grid * 16]

            kw = dict(compile_mode=mode, num_warps=w, logical_program_count_hint=grid)
            if mode == "simt_only":
                kw["superblock_factor"] = f

            # Warmup + compile capture
            _LAST_COMPILE.clear()
            for _ in range(args.warmup):
                sl = pool.next_slice(n_elems)
                win_store[(grid,)](sl, time_buf, BLOCK=blk, **kw)
            torch.npu.synchronize()
            comp_meta = dict(_LAST_COMPILE)

            # Timed launches: capture both NPU Event whole-kernel time AND clock64 per-program deltas
            evt_us_list = []
            med_ns_list, mean_ns_list, p10_ns_list, p90_ns_list = [], [], [], []
            w_first_list, w_last_list = [], []
            w_size = 56 * f  # 1 physical wave across 56 cores

            for i in range(args.n_launch):
                sl = pool.next_slice(n_elems)
                if i == 0:
                    time_buf.fill_(-1)
                ev0 = torch.npu.Event(enable_timing=True)
                ev1 = torch.npu.Event(enable_timing=True)
                ev0.record()
                win_store[(grid,)](sl, time_buf, BLOCK=blk, **kw)
                ev1.record()
                torch.npu.synchronize()
                evt_us_list.append(ev0.elapsed_time(ev1) * 1000.0)  # ms -> us

                t = time_buf.view(grid, 16)[:, :2].cpu()
                dt_ns = (t[:, 1] - t[:, 0]).to(torch.float64) * (1000.0 / rate)
                valid = dt_ns[dt_ns > 0]
                if valid.numel() != grid:
                    raise RuntimeError(f"invalid ticks: {valid.numel()}/{grid}")
                med_ns_list.append(float(torch.median(valid).item()))
                mean_ns_list.append(float(torch.mean(valid).item()))
                p10_ns_list.append(float(torch.quantile(valid, 0.10).item()))
                p90_ns_list.append(float(torch.quantile(valid, 0.90).item()))
                w_first_list.append(float(torch.median(valid[:w_size]).item()))
                w_last_list.append(float(torch.median(valid[-w_size:]).item()))

            clk_med_ns = statistics.median(med_ns_list)
            clk_mean_ns = statistics.median(mean_ns_list)
            clk_p10_ns = statistics.median(p10_ns_list)
            clk_p90_ns = statistics.median(p90_ns_list)
            clk_first_ns = statistics.median(w_first_list)
            clk_last_ns = statistics.median(w_last_list)

            # Effective 56-core logical wave time & chip BW implied by clock64:
            # For SIMT with superblock_factor=F, F logical programs execute concurrently per core
            # inside the block-wide barrier window, so 56 cores complete 56*F*B bytes in clk_mean_ns.
            f_eff = f if mode == "simt_only" else 1
            clk_ns_w56 = clk_mean_ns / f_eff
            clk_bw_gbs = (56.0 * f_eff * nb) / clk_mean_ns  # B/ns == GB/s

            evt_med_us = statistics.median(evt_us_list)
            evt_min_us = min(evt_us_list)
            evt_ns_w56 = (evt_med_us * 1000.0) / waves_56c
            evt_bw_gbs = total_bytes / (evt_med_us * 1000.0)

            rec = {
                "status": "OK",
                "op": "store",
                "mode": mode,
                "W": w,
                "F": f,
                "grid": grid,
                "waves_56c": waves_56c,
                "bytes": nb,
                "total_mb": round(total_bytes / 1e6, 2),
                "rate_tick_per_us": rate,
                "clk_med_ns": round(clk_med_ns, 2),
                "clk_mean_ns": round(clk_mean_ns, 2),
                "clk_p10_ns": round(clk_p10_ns, 2),
                "clk_p90_ns": round(clk_p90_ns, 2),
                "clk_first_wave_ns": round(clk_first_ns, 2),
                "clk_last_wave_ns": round(clk_last_ns, 2),
                "clk_ns_w56": round(clk_ns_w56, 2),
                "clk_bw_gbs": round(clk_bw_gbs, 2),
                "evt_med_us": round(evt_med_us, 2),
                "evt_min_us": round(evt_min_us, 2),
                "evt_ns_w56": round(evt_ns_w56, 2),
                "evt_bw_gbs": round(evt_bw_gbs, 2),
                "compile": comp_meta,
            }
            results.append(rec)
            print(
                f"{mode:9s} F={f:2d} B={nb:5d}B g={grid:5d} ({total_bytes/1e6:5.1f}MB): "
                f"clk_mean={clk_mean_ns:7.1f}ns (1st={clk_first_ns:6.1f} last={clk_last_ns:6.1f}) "
                f"clk_ns/w56={clk_ns_w56:6.1f} clk_BW={clk_bw_gbs:6.1f} | "
                f"evt_ns/w56={evt_ns_w56:6.1f} evt_BW={evt_bw_gbs:6.1f} "
                f"sbf={comp_meta.get('sbf')} ab={comp_meta.get('auto_blockify')}",
                flush=True,
            )

    payload = {
        "triton_file": triton.__file__,
        "simd_rate": simd_rate,
        "simt_cal": simt_cal,
        "results": results,
    }
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"CLK64_STORE_DONE {len(results)}", flush=True)


if __name__ == "__main__":
    main()
