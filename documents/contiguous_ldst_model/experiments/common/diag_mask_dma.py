"""诊断（只编译）：simd 的 load 带静态 mask 后，还走不走整块 DMA。

背景：S1 的 B 组里，带静态 mask 的 load 比"按有效字节的无 mask 内插"贵 13%~32%。如果它仍然是
整块 MTE 搬运（只是长度变成有效字节），时间应该落在有效字节曲线上。这里把 S1 的 A 组（无 mask）
和 B 组（静态 mask）kernel 在 simd 模式下编译，对比 ttadapter 里的操作、bcmlir 里的搬运/访存指令。

用法：python common/diag_mask_dma.py [--out-dir DIR]
"""
import argparse
import collections
import importlib.util
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import ldst_common as H  # noqa: E402

DT = torch.float32
CASES = [("A_unmasked", 1024, 0), ("B_masked", 1024, 781),
         ("A_unmasked", 8192, 0), ("B_masked", 8192, 4625)]


def ops_of(text):
    """MLIR 文本里每行的首个操作名计数（去掉 SSA 定义行）。"""
    c = collections.Counter()
    for ln in text.splitlines():
        t = ln.strip()
        if not t or t[0] in "#%":
            continue
        m = re.match(r"([\w.]+)", t)
        if m:
            c[m.group(1)] += 1
    return c


def main():
    ap = argparse.ArgumentParser(description="compile-only: does a static-masked simd load still lower to a whole-block copy")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()
    out = Path(args.out_dir) if args.out_dir else Path(__file__).resolve().parent / "results" / "mask_dma"
    out.mkdir(parents=True, exist_ok=True)
    import torch_npu
    torch_npu.npu.set_device(0)
    spec = importlib.util.spec_from_file_location(
        "s01", Path(__file__).resolve().parents[1] / "s01_simd_dtype" / "s01_simd_dtype.py")
    s01 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s01)

    for name, blk, nv in CASES:
        tag = "%s_blk%d_nv%d" % (name, blk, nv)
        H.set_tag("diag_mask_dma/" + tag)
        ret = s01.s01_load.warmup(DT, DT, torch.int64, grid=(1,), BLOCK=blk, N_VALID=nv, compile_mode="simd")
        asm = ret.asm
        (out / (tag + ".ttadapter")).write_text(asm["ttadapter"])
        (out / (tag + ".bcmlir")).write_text(asm["bcmlir"])
        ta = ops_of(asm["ttadapter"])
        hit = {k: v for k, v in ta.items() if re.search(r"copy|dma|generic|materialize|memref|mask", k, re.I)}
        bc = {k: len(re.findall(k, asm["bcmlir"], re.I))
              for k in ("copy_gm_to_ubuf", "copy_ubuf_to_gm", "ubuf", "mask", "vld", "vst")}
        print("%-22s ttadapter 关键操作 %s" % (tag, dict(sorted(hit.items()))), flush=True)
        print("%-22s bcmlir 关键字计数 %s" % (tag, bc), flush=True)
    print("saved to %s" % out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
