"""诊断（只编译、不启动）：simt kernel 里，load / store 相对两个读钟的顺序，在各层 IR 里是否保持。

背景：2026-11-27 第 3 轮 S6 里，simt 的"2 条 load + 1 条 store"窗口（269 ns）比单条 load（476 ns）
还短，而 TTIR 里 load 明明在两个 barrier 之间。simd 下读钟是带 ~{memory} 的内联汇编，访存不能
挪过它；simt 下这个占位符在 TTIR 里被换成 ascend_dpx.clock64 内建函数。这个脚本把各层文本 IR
里与访存、读钟、同步有关的行按出现顺序打印出来，看顺序在哪一层变了。

用法：python common/diag_window_order.py [--modes simt simd]
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
import ldst_common as H  # noqa: E402
from ldst_common import clk  # noqa: E402

KEY = re.compile(r"clock64|SYS_CNT|inline_asm|\btt\.load\b|\btt\.store\b|\bgpu\.barrier\b|"
                 r"\bld\.global|\bst\.global|\bbar(?:rier)?\.sync|\bbARRIER|load_dma|store_dma|"
                 r"\bmemref\.copy|\btt\.func|\bfunc\.func|\bld\.|\bst\.|get_pcreg|set_pc|"
                 r"get_scalar|\bmul\b|\badd\b.*i64|mov\s+\S+,\s*-?\d|spill|STK|LDK|blockify|for\s", re.I)


@triton.jit
def plain_load(X, OUT, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.debug_barrier()
    t0 = clk()
    x = tl.load(X + offs)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)
    tl.store(TIME + pid * 2, t0)
    tl.store(TIME + pid * 2 + 1, t1)


@triton.jit
def multi(X0, X1, Y0, OUT, TIME, BLOCK: tl.constexpr, NL: tl.constexpr, NS: tl.constexpr):
    """与 S6 同构：窗口内先 NL 条 load 累加，再 NS（这里 0 或 1）条 store；窗口后 sink。"""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    s = tl.zeros([BLOCK], dtype=tl.float32)
    tl.debug_barrier()
    t0 = clk()
    if NL >= 1:
        s += tl.load(X0 + offs)
    if NL >= 2:
        s += tl.load(X1 + offs)
    if NS >= 1:
        tl.store(Y0 + offs, s + 0.5)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, s)
    tl.store(TIME + pid * 2, t0)
    tl.store(TIME + pid * 2 + 1, t1)


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="compile-only: op order vs the clock reads in each IR stage"))
    ap.add_argument("--modes", nargs="+", choices=["simt", "simd"], default=["simt"])
    ap.add_argument("--max-lines", type=int, default=60)
    args = ap.parse_args()
    ctx = H.begin(args, "diag_window_order")
    torch_npu = __import__("torch_npu")
    torch_npu.npu.set_device(0)
    ne = 256
    dt = torch.float32
    for mode in args.modes:
        kw = H.launch_kwargs(mode, 1, 4)
        cases = [("plain_load", plain_load, (dt, dt, torch.int64), {})]
        for nl, ns in ((1, 0), (1, 1), (2, 0), (2, 1)):
            cases.append(("multi_L%dS%d" % (nl, ns), multi, (dt, dt, dt, dt, torch.int64), {"NL": nl, "NS": ns}))
        for name, fn, argtypes, cexpr in cases:
            H.set_tag("%s/%s" % (mode, name))
            try:
                ret = fn.warmup(*argtypes, grid=(1,), BLOCK=ne, **cexpr, **kw)
            except Exception as e:  # noqa: BLE001
                print("COMPILE FAIL %s %s: %s" % (mode, name, H.err_text(e)[:200]), flush=True)
                continue
            asm = getattr(ret, "asm", None)
            items = sorted(asm.items()) if isinstance(asm, dict) else []
            print("\n===== %s %s：ret.asm 的阶段 %s" % (mode, name, [k for k, _ in items]), flush=True)
            for stage, text in items:
                if not isinstance(text, (str, bytes)):
                    continue
                txt = text.decode("utf-8", "replace") if isinstance(text, bytes) else text
                if txt.count("\n") < 3:
                    continue
                lines = [ln.rstrip() for ln in txt.splitlines() if KEY.search(ln) and not ln.lstrip().startswith("#loc")]
                print("--- [%s] 共 %d 行，其中相关的 %d 行（按出现顺序，最多 %d 行）---"
                      % (stage, txt.count("\n"), len(lines), args.max_lines), flush=True)
                for ln in lines[:args.max_lines]:
                    print("    " + ln.strip()[:170], flush=True)
    return H.finish(ctx, rows=[], rates=[], keep_cache=False)


if __name__ == "__main__":
    sys.exit(main())
