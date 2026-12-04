"""诊断（只编译、不启动）：把 simt kernel 交给 bishengir 的 TTIR 存下来，用 --save-temps 重新编一遍，
在中间产物里看 load / store / 读钟 / barrier 的先后顺序。

背景：2026-11-27 用"地址依赖 t0"的对照确认，simt 下窗口里 load 之后还有 store 时，load 被提到了
读钟之前（diag_load_order.py）。这个脚本用来看是哪一层把它挪过去的。

用法：python common/diag_save_temps.py [--cases L1S0 L1S1 L2S1] [--modes simt]
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
import ldst_common as H  # noqa: E402
from ldst_common import clk  # noqa: E402

KEY = re.compile(r"clock64|\bld\.|\bst\.|barrier|bar\.sync|\bbar\b|set_pc|get_pc|spill|membar|fence", re.I)


@triton.jit
def multi(X0, X1, Y0, OUT, TIME, BLOCK: tl.constexpr, NL: tl.constexpr, NS: tl.constexpr):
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
    ap = H.add_common_args(argparse.ArgumentParser(description="save bishengir temps and list op order"))
    ap.add_argument("--cases", nargs="+", default=["L1S0", "L1S1", "L2S1"])
    ap.add_argument("--modes", nargs="+", choices=["simt", "simd"], default=["simt"])
    ap.add_argument("--max-lines", type=int, default=70)
    args = ap.parse_args()
    ctx = H.begin(args, "diag_save_temps")
    torch_npu = __import__("torch_npu")
    torch_npu.npu.set_device(0)
    save_root = Path(ctx["out_dir"]) / "temps"
    save_root.mkdir(parents=True, exist_ok=True)
    orig = subprocess.run                      # H.setup 已经把 subprocess.run 换成它的钩子

    def spy(cmd, *a, **kw):
        try:
            if cmd and "bishengir" in Path(str(cmd[0])).name:
                src = next((Path(str(x)) for x in cmd[1:] if str(x).endswith(".ttir.mlir") and Path(str(x)).exists()), None)
                print("[spy] bishengir-compile：输入 TTIR %s；参数个数 %d；tag=%s" % (src, len(cmd), H._STATE["tag"]), flush=True)
                if src is None:
                    print("[spy]   cmd = %s" % [str(x)[:80] for x in cmd[:6]], flush=True)
                if src is not None:
                    tag = (H._STATE["tag"] or "kernel").replace("/", "__")
                    d = save_root / tag
                    tdir = d / "temps"
                    shutil.rmtree(tdir, ignore_errors=True)
                    tdir.mkdir(parents=True)
                    shutil.copy(src, d / "kernel.patched.ttir.mlir")
                    keep, skip = [], False
                    for x in cmd:
                        if skip:
                            skip = False
                            continue
                        if str(x) == "-o":
                            skip = True
                            continue
                        keep.append(str(x))
                    r = orig(keep + ["--save-temps=" + str(tdir), "-o", str(tdir / "kernel")],
                             capture_output=True, text=True)
                    (d / "compile.log").write_text("rc=%s\n%s\n--- stderr ---\n%s" % (r.returncode, r.stdout, r.stderr))
        except Exception as e:  # noqa: BLE001
            print("[spy] %s: %s" % (type(e).__name__, e), flush=True)
        return orig(cmd, *a, **kw)

    subprocess.run = spy
    ne = 256
    dt = torch.float32
    for mode in args.modes:
        kw = H.launch_kwargs(mode, 1, 4)
        for case in args.cases:
            nl, ns = int(case[1]), int(case[3])
            H.set_tag("%s/%s" % (mode, case))
            try:
                multi.warmup(dt, dt, dt, dt, torch.int64, grid=(1,), BLOCK=ne, NL=nl, NS=ns, **kw)
            except Exception as e:  # noqa: BLE001
                print("COMPILE FAIL %s %s: %s" % (mode, case, H.err_text(e)[:200]), flush=True)
                continue
            d = save_root / ("%s_%s" % (mode, case))
            print("\n===== %s %s：%s =====" % (mode, case, d), flush=True)
            files = sorted(p for p in d.rglob("*") if p.is_file())
            for p in files:
                print("   %8d  %s" % (p.stat().st_size, p.relative_to(d)), flush=True)
            for p in files:
                if p.suffix.lower() not in (".ll", ".s", ".mlir", ".cl", ".cpp", ".cfg") and p.name != "kernel.patched.ttir.mlir":
                    continue
                try:
                    txt = p.read_text(errors="replace")
                except Exception:  # noqa: BLE001
                    continue
                lines = [ln.strip() for ln in txt.splitlines() if KEY.search(ln) and "#loc" not in ln]
                if not lines:
                    continue
                print("   --- %s：相关的 %d 行（按出现顺序，最多 %d）---" % (p.relative_to(d), len(lines), args.max_lines), flush=True)
                for ln in lines[:args.max_lines]:
                    print("      " + ln[:160], flush=True)
    subprocess.run = orig
    return H.finish(ctx, rows=[], rates=[])


if __name__ == "__main__":
    sys.exit(main())
