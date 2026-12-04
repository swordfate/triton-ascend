"""诊断（只编译、不启动）：simt 下各 dtype 的 load / store 最终被编译成什么访存指令。

背景：2026-11-27 第 4 轮 S3 里，simt 的 16KB load（num_warps=16、每线程 16 个元素）fp16 是 843 ns、
bf16 是 1164 ns（两轮五遍都如此），同是 2 字节宽。这里用 --save-temps 导出最后一层 IR
（module.hivm.opt.mlir），列出 kernel 里对全局内存的 load / store 指令，看不同 dtype 的差别。

用法：python common/diag_dtype_codegen.py [--num-warps 16] [--bytes 16384]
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

DTYPES = (("int8", torch.int8), ("fp16", torch.float16), ("bf16", torch.bfloat16), ("fp32", torch.float32),
          ("int64", torch.int64))


@triton.jit
def dc_load(X, OUT, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 2, t0)
    x = tl.load(X + offs)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)
    tl.store(TIME + pid * 2 + 1, t1)


@triton.jit
def dc_store(D, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = (offs + 1).to(D.dtype.element_ty)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 2, t0)
    tl.store(D + offs, v)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 2 + 1, t1)


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="simt codegen of loads/stores by dtype"))
    ap.add_argument("--num-warps", type=int, default=16)
    ap.add_argument("--bytes", type=int, default=16384)
    ap.add_argument("--ops", nargs="+", choices=["load", "store"], default=["load", "store"])
    args = ap.parse_args()
    ctx = H.begin(args, "diag_dtype_codegen")
    __import__("torch_npu").npu.set_device(0)
    root = Path(ctx["out_dir"]) / "temps"
    root.mkdir(parents=True, exist_ok=True)
    orig = subprocess.run

    def spy(cmd, *a, **kw):
        try:
            if cmd and "bishengir-compile" in str(cmd[0]):
                src = next((Path(str(x)) for x in cmd[1:] if str(x).endswith(".ttir.mlir") and Path(str(x)).exists()), None)
                if src is not None:
                    d = root / (H._STATE["tag"] or "kernel").replace("/", "__")
                    tdir = d / "temps"
                    shutil.rmtree(tdir, ignore_errors=True)
                    tdir.mkdir(parents=True)
                    keep, skip = [], False
                    for x in cmd:
                        if skip:
                            skip = False
                            continue
                        if str(x) == "-o":
                            skip = True
                            continue
                        keep.append(str(x))
                    orig(keep + ["--save-temps=" + str(tdir), "-o", str(tdir / "kernel")], capture_output=True, text=True)
        except Exception as e:  # noqa: BLE001
            print("[spy] %s: %s" % (type(e).__name__, e), flush=True)
        return orig(cmd, *a, **kw)

    subprocess.run = spy
    kw = H.launch_kwargs("simt", 1, args.num_warps)
    for op in args.ops:
        for name, dt in DTYPES:
            itemsize = torch.tensor([], dtype=dt).element_size()
            ne = args.bytes // itemsize
            i = ne // (32 * args.num_warps)
            H.set_tag("%s/%s" % (op, name))
            if op == "load":
                dc_load.warmup(dt, dt, torch.int64, grid=(1,), BLOCK=ne, **kw)
            else:
                dc_store.warmup(dt, torch.int64, grid=(1,), BLOCK=ne, **kw)
            f = root / ("%s__%s" % (op, name)) / "temps" / "module.hivm.opt.mlir"
            txt = f.read_text(errors="replace")
            start = txt.index("llvm.func @dc_%s_vf_simt" % op)
            body = txt[start:]
            end = body.find("\n  }\n}")
            body = body[:end] if end > 0 else body
            mem = [ln.strip() for ln in body.splitlines()
                   if re.search(r"llvm\.(load|store) ", ln) and "!llvm.ptr<6>" not in ln]
            data = [ln for ln in mem if not re.search(r"-> (i32|i64)$", ln) or "ptr<6>" in ln]
            vecs = re.findall(r"(?:vector<(\d+)x([a-z0-9]+)>)", " ".join(data))
            from collections import Counter
            shapes = Counter("x".join(v) for v in vecs)
            regs = re.search(r"Used register number: (\d+)", txt)
            print("%-5s %-5s I=%-3d: 对数据的访存指令 %d 条；向量形状计数 %s"
                  % (op, name, i, len(data), dict(shapes)), flush=True)
            for ln in data[:3]:
                print("        " + ln[:150], flush=True)
    subprocess.run = orig
    return H.finish(ctx, rows=[], rates=[])


if __name__ == "__main__":
    sys.exit(main())
