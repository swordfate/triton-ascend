"""F=1 正式标定公共辅助模块：在 ldst_common 基础上增加卡健康金丝雀自检与断点友好封装。

防污染 4 重保障：
  1. canary_check(): 每次 pass 前后运行固定 SIMD 4KB cold load（健康值 ~410~470 ns），
     以及 g=1 W=4 SIMT 标频（健康值 rate ∈ [1500, 1800] tick/us, win/prof ∈ [0.78, 0.96]）；
  2. 若检测到卡被共享任务打慢（canary > 580 ns 或 rate < 1400 或 win/prof < 0.72），
     打印 [HEALTH_ALERT] 并等待退避重试（最多 3 次），并在元数据里标记 pass_health；
  3. 统一在 grid=1, W=4 标频并复用到全 grid / 全 W（支持 W ∈ {1,2,4,8,16,32,64}）；
  4. 结果落盘含逐格 pass 间重复性诊断（标出 |p2 - p1| / min > 10% 的异常格）。
"""
import statistics
import sys
import time
from pathlib import Path

# 兼容本地目录结构（experiments/common）和远端扁平结构（common）
_HERE = Path(__file__).resolve().parent
for _cand in (_HERE.parent / "experiments" / "common", _HERE.parent / "common", _HERE / "common"):
    if (_cand / "ldst_common.py").is_file():
        sys.path.insert(0, str(_cand))
        break

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
import ldst_common as H  # noqa: E402
from ldst_common import clk  # noqa: E402

# 950PR 空闲健康卡金丝雀阈值
CANARY_SIMD_4KB_MAX_NS = 580.0
CANARY_SIMD_4KB_MIN_NS = 320.0
CANARY_RATE_MIN = 1400.0
CANARY_RATE_MAX = 1900.0
CANARY_WOP_MIN = 0.72


@triton.jit
def _canary_simd_load_4kb(X, OUT, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    x = tl.load(X + offs)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)
    tl.store(TIME + pid * 16 + 1, t1)


def canary_check(need_simt_rate=True, pass_idx=0, where="pre", max_wait_retries=3, wait_sec=15):
    """运行健康金丝雀检查，返回 (health_dict, simt_rate_or_None)。"""
    if H._STATE["dry_run"]:
        rt = H._dry_rate("load", 1, 4, 1) if need_simt_rate else None
        if rt:
            rt["pass_idx"] = pass_idx
        return {"ok": True, "where": where, "pass_idx": pass_idx, "dry_run": True}, rt

    last_h, last_rt = None, None
    for attempt in range(1, max_wait_retries + 1):
        run = H.Runner("simd", 1, n_launch=8, warmup=3, residency="cold", exp="canary")
        row = run.run(
            _canary_simd_load_4kb,
            lambda tb, sl: (sl.get(1024, torch.float32), sl.get(1024, torch.float32), tb),
            tag=f"canary_p{pass_idx}_{where}",
            constexpr={"BLOCK": 1024},
        )
        c_ns = row.get("ppmax_ns")
        c_ok = (c_ns is not None) and (CANARY_SIMD_4KB_MIN_NS <= c_ns <= CANARY_SIMD_4KB_MAX_NS)

        rt = None
        r_ok = True
        if need_simt_rate:
            try:
                rt = H.calibrate_rate("load", 1, num_warps=4, residency="cold")
                rt["pass_idx"] = pass_idx
                rm = rt["rate_med"]
                wop = rt["win_over_prof"]
                r_ok = (CANARY_RATE_MIN <= rm <= CANARY_RATE_MAX) and (wop >= CANARY_WOP_MIN) and (not rt.get("rate_suspect"))
            except Exception as e:
                r_ok = False
                rt = {"error": H.err_text(e), "pass_idx": pass_idx}

        ok = c_ok and r_ok
        h = {
            "ok": ok, "where": where, "pass_idx": pass_idx, "attempt": attempt,
            "canary_simd_4kb_ns": c_ns,
            "rate_med": rt.get("rate_med") if isinstance(rt, dict) else None,
            "win_over_prof": rt.get("win_over_prof") if isinstance(rt, dict) else None,
            "time": time.strftime("%H:%M:%S"),
        }
        last_h, last_rt = h, rt
        if ok:
            print(f"  [CANARY OK p={pass_idx} {where}] simd4KB={c_ns:.1f}ns"
                  + (f"  rate={h['rate_med']:.1f}  win/prof={h['win_over_prof']:.3f}" if need_simt_rate else ""),
                  flush=True)
            return h, rt
        print(f"  [HEALTH_ALERT p={pass_idx} {where} try={attempt}/{max_wait_retries}] "
              f"simd4KB={c_ns} rate={h['rate_med']} wop={h['win_over_prof']}"
              + (f" -> sleep {wait_sec}s retry" if attempt < max_wait_retries else " -> marked SUSPECT"),
              flush=True)
        if attempt < max_wait_retries:
            time.sleep(wait_sec)
    return last_h, last_rt


def report_repeatability(rows, passes, threshold=0.10):
    """检查 pass >= 1 之间的格间重复性，列出偏离 > threshold 的异常格。"""
    if passes < 3:
        return
    by_cell = {}
    for r in rows:
        if r.get("status") != "ok" or r.get("pass_idx", 0) < 1:
            continue
        by_cell.setdefault(H.cell_of(r), []).append((r["pass_idx"], r["ppmax_ns"], r.get("tag", "")))
    noisy = []
    for _, vals in by_cell.items():
        if len(vals) < 2:
            continue
        ns_list = [v[1] for v in vals]
        lo, hi = min(ns_list), max(ns_list)
        if lo > 0 and (hi - lo) / lo > threshold:
            noisy.append(((hi - lo) / lo, vals[0][2], ns_list))
    noisy.sort(reverse=True)
    print(f"\n== 重复性体检（pass 1..{passes-1}，总格数 {len(by_cell)}，偏离>{threshold*100:.0f}% 格数 {len(noisy)}）==")
    for rel, tag, ns_list in noisy[:15]:
        s = ", ".join(f"{x:.1f}" for x in ns_list)
        print(f"  [NOISY {rel*100:5.1f}%] {tag:<48s} passes=[{s}]")


def fit_line(pts):
    """最小二乘拟合 y = a + b*x，返回 (a, b, rmax) 或 None。"""
    xs = [x for x, _ in pts]
    if len(set(xs)) < 2:
        return None
    n = len(pts)
    sx, sy = sum(xs), sum(y for _, y in pts)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in pts)
    b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    a = (sy - b * sx) / n
    rmax = max(abs(y - (a + b * x)) for x, y in pts)
    return a, b, rmax
