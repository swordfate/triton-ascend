"""simt load/store 延迟标定（简化法）：simt kernel clock64 ticks + 同会话 rounds 差分标频。

与 078 双钟法同一标定方程（rate = Δticks / Δreal_µs，固定开销在差分中
抵消），实现最小化：不需要 audit / controls / LLVM 插桩 / AIV 外层桩。

每个 op（load、store）各自标定、各自测量，全部在同一个程序（同一会话）：
  标定：同一 profiler session 内交错跑 rounds=1 与 rounds=RCAL 各 N 对
      rate[v] = (ticks_R[v] − ticks_1[v]) / (prof_R − prof_1)
    simt kernel 的 `MOV $0, SYS_CNT` 占位符在编译时由脚本内 TTIR 补丁替换为
    ascend_dpx.clock64（simt 模式下 SYS_CNT 非法）。
  测量：rounds=1 双 barrier 窗口普通 launch，每 vec 时间 = ticks ÷ rate_med。

注意：
  - rate 是会话态（DVFS 漂移可达 ±15%），标定与测量必须在同一程序完成。
  - store 在 g56 下 rounds>1 有跨 vec 写通道争用，per-vec rate 散布大；
    换算统一用 rate_med（整核代表值），per-vec rate 数组仍写入 json 供诊断。
  - 卡深闲频态（rate≈100 tick/µs）时结果只对该态成立，costmodel 取数前
    确认 rate 在生产档（~1600）。
"""
import argparse
import csv
import json
import re
import shutil
import statistics
import subprocess
from pathlib import Path

import torch
import triton
import triton.language as tl
import torch_npu
import torch_npu.profiler as np_prof
from torch_npu.profiler import ProfilerActivity

torch_npu.npu.set_device(0)
OUT = Path(__file__).resolve().parent

# ---- TTIR 补丁：simt kernel 的时钟占位符 -> ascend_dpx.clock64 ----
PATCH_RE = re.compile(r'tt\.elementwise_inline_asm "MOV \$0, SYS_CNT"[^>]*-> i64')
patch_log = []


def _hooked_run(cmd, *a, **kw):
    try:
        if cmd and "bishengir" in Path(str(cmd[0])).name:
            for arg in cmd[1:]:
                p = Path(str(arg))
                if p.suffix in (".ttir", ".mlir", ".ll") and p.exists():
                    text = p.read_text()
                    if "MOV $0, SYS_CNT" in text and ("@lat_load" in text
                                                      or "@lat_store" in text
                                                      or "@win_load" in text
                                                      or "@win_store" in text):
                        new, n = PATCH_RE.subn("ascend_dpx.clock64", text)
                        if n:
                            p.write_text(new)
                            patch_log.append((p.name, n))
                    break
    except Exception:
        pass
    return _orig_run(cmd, *a, **kw)


_orig_run = subprocess.run


@triton.jit
def _clock():
    return tl.inline_asm_elementwise(
        asm="MOV $0, SYS_CNT", constraints="=l,~{memory}", args=[],
        dtype=tl.int64, is_pure=False, pack=1)


# ---- 标定 kernel（rounds 动态循环，只配小 BLOCK）----
@triton.jit(do_not_specialize=["rounds"])
def lat_load(X, OUT, TIME, rounds, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    tl.debug_barrier()
    t0 = _clock()
    for _ in range(rounds):
        acc += tl.load(X + offs)
        tl.debug_barrier()
    tl.debug_barrier()
    t1 = _clock()
    tl.store(OUT + offs, acc)
    tl.store(TIME + pid * 2, t0)
    tl.store(TIME + pid * 2 + 1, t1)


@triton.jit(do_not_specialize=["rounds"])
def lat_store(D, TIME, rounds, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = (offs + 1).to(tl.float32)
    tl.debug_barrier()
    t0 = _clock()
    for _ in range(rounds):
        tl.store(D + offs, v)
        tl.debug_barrier()
    tl.debug_barrier()
    t1 = _clock()
    tl.store(TIME + pid * 2, t0)
    tl.store(TIME + pid * 2 + 1, t1)


# ---- 测量 kernel（无动态循环；大 BLOCK 不会撑爆 simt 栈）----
@triton.jit
def win_load(X, OUT, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    tl.debug_barrier()
    t0 = _clock()
    acc += tl.load(X + offs)
    tl.debug_barrier()
    t1 = _clock()
    tl.store(OUT + offs, acc)
    tl.store(TIME + pid * 2, t0)
    tl.store(TIME + pid * 2 + 1, t1)


@triton.jit
def win_store(D, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = (offs + 1).to(tl.float32)
    tl.debug_barrier()
    t0 = _clock()
    tl.store(D + offs, v)
    tl.debug_barrier()
    t1 = _clock()
    tl.store(TIME + pid * 2, t0)
    tl.store(TIME + pid * 2 + 1, t1)


KW_BASE = dict(compile_mode="simt_only", num_warps=4)


def launch_opt(grid):
    return dict(KW_BASE, logical_program_count_hint=grid,
                physical_vector_core_count_hint=56)


def tick_median(fn, args, grid, blk, rounds, n):
    """n 次 launch（第一次丢弃），每 vec 中位 ticks。rounds=None 用静态窗口 kernel。"""
    time_buf = args[-1]
    kw = launch_opt(grid)
    samples = []
    for i in range(n + 1):
        time_buf.fill_(-1)
        torch.npu.synchronize()
        if rounds is None:
            fn[(grid,)](*args, BLOCK=blk, **kw)
        else:
            fn[(grid,)](*args, rounds=rounds, BLOCK=blk, **kw)
        torch.npu.synchronize()
        if i == 0:
            continue
        t = time_buf.cpu().tolist()
        samples.append([t[2 * p + 1] - t[2 * p] for p in range(grid)])
    return [statistics.median(c) for c in zip(*samples)]


def calibrate(fn, args, grid, blk, rcal, npair, csvname):
    """同一 profiler session 内交错 R1 / RCAL 各 npair 次，差分标频。

    返回 (rate_per_vec, rate_med, prof_1, prof_R, ticks_R_med, window_med_ns)。
    window_med_ns：RCAL 窗口每 vec 时间（ticks_R/rate）的跨 vec 中位。
    """
    time_buf = args[-1]
    kw = launch_opt(grid)
    ticks = {1: [], rcal: []}
    for _ in range(2):                       # 编译 + 预热
        for r in (1, rcal):
            time_buf.fill_(-1)
            torch.npu.synchronize()
            fn[(grid,)](*args, rounds=r, BLOCK=blk, **kw)
            torch.npu.synchronize()
    trace = OUT / "trace_tmp"
    shutil.rmtree(trace, ignore_errors=True)
    torch.npu.synchronize()
    with np_prof.profile(
            activities=[ProfilerActivity.NPU],
            on_trace_ready=np_prof.tensorboard_trace_handler(str(trace))):
        for _ in range(npair):
            for r in (1, rcal):
                time_buf.fill_(-1)
                torch.npu.synchronize()
                fn[(grid,)](*args, rounds=r, BLOCK=blk, **kw)
                torch.npu.synchronize()
                t = time_buf.cpu().tolist()
                ticks[r].append([t[2 * p + 1] - t[2 * p] for p in range(grid)])
    f_path, = Path(trace).rglob("kernel_details.csv")
    with open(f_path) as fh:
        durs = [float(row["Duration(us)"]) for row in csv.DictReader(fh)
                if (row.get("Name") or "").startswith(csvname)]
    shutil.rmtree(trace, ignore_errors=True)
    if len(durs) != 2 * npair:
        raise SystemExit(f"calib csv rows {len(durs)} != {2 * npair}")
    prof = {1: statistics.median(durs[0::2]), rcal: statistics.median(durs[1::2])}
    ticks_med = {r: [statistics.median(c) for c in zip(*ticks[r])]
                 for r in (1, rcal)}
    dp = prof[rcal] - prof[1]
    if dp <= 0:
        raise SystemExit("calibration prof delta <= 0")
    rate = [(tl_ - ts_) / dp for ts_, tl_ in zip(ticks_med[1], ticks_med[rcal])]
    rate_med = statistics.median(rate)
    window_med_ns = statistics.median(
        [t_ / r_ * 1000 for t_, r_ in zip(ticks_med[rcal], rate)])
    return rate, rate_med, prof[1], prof[rcal], ticks_med[rcal], window_med_ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=56)
    ap.add_argument("--bytes", type=int, nargs="+", default=[32])
    ap.add_argument("--rcal", type=int, default=128)
    ap.add_argument("--pairs", type=int, default=8, help="标定交错对数")
    ap.add_argument("--launches", type=int, default=9, help="测量 launch 数")
    A = ap.parse_args()
    GRID, RCAL, NPAIR, NL = A.grid, A.rcal, A.pairs, A.launches

    subprocess.run = _hooked_run          # 全程挂钩子（首次编译需要补丁）

    res = {"grid": GRID, "bytes": A.bytes, "rcal": RCAL, "op": {}}
    for op in ("load", "store"):
        lat_fn = lat_load if op == "load" else lat_store
        win_fn = win_load if op == "load" else win_store
        # ---- 标定（本 op 自己的 rate，与测量同程序同会话）----
        blk32 = 8
        Nc = GRID * blk32
        if op == "load":
            Xc = torch.rand(Nc, dtype=torch.float32, device="npu")
            Oc = torch.zeros(Nc, dtype=torch.float32, device="npu")
            TIMEc = torch.zeros(GRID * 2, dtype=torch.int64, device="npu")
            cal_args = (Xc, Oc, TIMEc)
        else:
            Dc = torch.zeros(Nc, dtype=torch.float32, device="npu")
            TIMEc = torch.zeros(GRID * 2, dtype=torch.int64, device="npu")
            cal_args = (Dc, TIMEc)
        rate, rate_med, prof1, profR, ticksR, winR_ns = calibrate(
            lat_fn, cal_args, GRID, blk32, RCAL, NPAIR, "lat_" + op)
        print(f"== {op} calibrate ==  prof_R1={prof1:.3f}us  "
              f"prof_R{RCAL}={profR:.3f}us", flush=True)
        print(f"  rate (tick/us): med={rate_med:.0f}  min={min(rate):.0f}  "
              f"max={max(rate):.0f}", flush=True)
        print(f"  R{RCAL} window med={winR_ns:.0f}ns  "
              f"window/prof={winR_ns / (profR * 1000):.3f}", flush=True)

        # ---- 测量（R1 双 barrier 窗口，用自己的 rate_med 换算）----
        res["op"][op] = {
            "prof_R1_us": prof1, f"prof_R{RCAL}_us": profR,
            "rate_tick_per_us": rate, "rate_med": rate_med,
            f"R{RCAL}_window_med_ns": round(winR_ns, 1),
            f"R{RCAL}_window_prof_ratio": round(winR_ns / (profR * 1000), 4),
            "size": {},
        }
        for nb in A.bytes:
            blk = nb // 4
            Nbuf = GRID * blk
            if op == "load":
                X = torch.rand(Nbuf, dtype=torch.float32, device="npu")
                O = torch.zeros(Nbuf, dtype=torch.float32, device="npu")
                args = (X, O, TIMEc)
            else:
                D = torch.zeros(Nbuf, dtype=torch.float32, device="npu")
                args = (D, TIMEc)
            tv = tick_median(win_fn, args, GRID, blk, None, NL)
            time_ns = [t_ / rate_med * 1000 for t_ in tv]
            res["op"][op]["size"][str(nb)] = {
                "ticks": tv, "time_ns": time_ns,
                "ppmax_ns": max(time_ns), "med_ns": statistics.median(time_ns),
            }
            print(f"  {nb:>6d}B: med={statistics.median(time_ns):.1f}ns  "
                  f"ppmax={max(time_ns):.1f}ns  min={min(time_ns):.1f}ns",
                  flush=True)

    out = OUT / f"RESULTS_simt_lat_g{GRID}.json"
    json.dump(res, open(out, "w"), indent=1)
    print(f"patched: {patch_log[:2]} ... total {len(patch_log)}")
    print(f"{out.name} written", flush=True)


if __name__ == "__main__":
    main()
