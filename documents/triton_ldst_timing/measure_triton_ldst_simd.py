"""Part3 决定性实验：tl.load 是否走 MTE2 且探针是否含完成等待。

两个变体：
  BARR=0：t0 → load → t1（无同步——若 load 异步发出，t1 在完成前就读了）
  BARR=1：t0 → load → tl.debug_barrier() → t1（强制等完成再读钟）
若 tl.load 走 MTE2 且 CCE 探针的 pipe_barrier 把完成等进窗口，则
BARR=1 的读数应与 Part 1 的 96~116ns 收敛。
"""
import contextlib
import json
import os
import re
import statistics
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, "/home/c00946898/guard_straight_loop")
os.environ.setdefault("TASK_QUEUE_ENABLE", "0")

OUT = Path(__file__).resolve().parent
SYS_CNT_MHZ = 988.9

HEADER = "import triton\nimport triton.language as tl\n\n"
COMMON = """
@triton.jit
def _clock():
    return tl.inline_asm_elementwise(
        asm="MOV $0, SYS_CNT", constraints="=l,~{memory}", args=[],
        dtype=tl.int64, is_pure=False, pack=1)
"""


def gen_kernels(barr):
    # 双 barrier 定版形状：barr=1 时窗口前后各一道（t0 前排 prologue、
    # t1 前等完成）；barr=0 保留无 barrier 的发出口径作对照
    b = "    tl.debug_barrier()\n" if barr else ""
    load_k = f"""
@triton.jit
def probe_load(src, out, tick_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
{b}    t0 = _clock()
    acc += tl.load(src + offs)
{b}    t1 = _clock()
    tl.store(out + offs, acc)
    tl.store(tick_ptr + pid * 2, t0)
    tl.store(tick_ptr + pid * 2 + 1, t1)
"""
    store_k = f"""
@triton.jit
def probe_store(src, dst, tick_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(src + offs)
{b}    t0 = _clock()
    tl.store(dst + offs, v)
{b}    t1 = _clock()
    tl.store(tick_ptr + pid * 2, t0)
    tl.store(tick_ptr + pid * 2 + 1, t1)
"""
    return HEADER + COMMON + load_k + "\n\n" + store_k


PATTERN = (
    r'tt\.elementwise_inline_asm "MOV \$0, SYS_CNT"'
    r' \{constraints = "=l,~\{memory\}", '
    r'packed_element = 1 : i32, pure = false\} -> i64'
)


def replace_markers(text):
    patched, count = re.subn(PATTERN, "ascend_dpx.clock64", text)
    if count < 1:
        raise ValueError("clock marker not matched (count=%d)" % count)
    return patched


@contextmanager
def clock64_compilation():
    original_run = subprocess.run

    def run(command, *args, **kwargs):
        if (isinstance(command, (list, tuple)) and len(command) > 1
                and Path(command[0]).name == "bishengir-compile"):
            source = Path(command[1])
            source.write_text(replace_markers(source.read_text()))
        return original_run(command, *args, **kwargs)

    subprocess.run = run
    try:
        yield
    finally:
        subprocess.run = original_run


def load_probe_module(mode, grid, barr):
    tag = f"t3b_{mode}_{grid}_{barr}".replace(".", "_")
    gen_py = OUT / f"{tag}.py"
    gen_py.write_text(gen_kernels(barr), encoding="utf-8")
    import importlib.util
    spec = importlib.util.spec_from_file_location(tag, str(gen_py))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, tag


def main():
    import torch  # noqa: E402
    import torch_npu  # noqa: E402
    torch_npu.npu.set_device(0)
    block = 128
    launches = 30
    table = []
    for mode, mname in (("simd", "sys_cnt"), ("simt_only", "clock64")):
        for grid in (1, 56):
            for barr in (0, 1):
                mod, tag = load_probe_module(mode, grid, barr)
                N = grid * block
                src = torch.rand(N, dtype=torch.float32, device="npu")
                out = torch.zeros(N, dtype=torch.float32, device="npu")
                dst = torch.zeros(N, dtype=torch.float32, device="npu")
                ticks = torch.zeros(grid * 4, dtype=torch.int64, device="npu")
                kwargs = dict(num_warps=4, compile_mode=mode,
                              logical_program_count_hint=grid,
                              physical_vector_core_count_hint=56,
                              auto_simt_scope_mode="auto",
                              auto_simt_scope_dump="")
                cm = clock64_compilation() if mode == "simt_only" \
                    else contextlib.nullcontext()

                def launch(nm):
                    fn = mod.probe_load if nm == "load" else mod.probe_store
                    bufs = (src, out) if nm == "load" else (src, dst)
                    fn[(grid,)](*bufs, ticks, BLOCK=block, **kwargs)

                with cm:
                    for _ in range(10):
                        launch("load")
                        launch("store")
                    torch.npu.synchronize()
                diffs = {"load": [], "store": []}
                for k in range(launches):
                    for nm in ("load", "store"):
                        ticks.fill_(-17)
                        torch.npu.synchronize()
                        launch(nm)
                        torch.npu.synchronize()
                        lo = ticks[0::2].cpu().tolist()
                        hi = ticks[1::2].cpu().tolist()
                        d = max(h - l for h, l in zip(hi, lo))
                        diffs[nm].append(d)
                row = {"mode": mode, "grid": grid, "barr": barr}
                # simt 的 clock64 与 simd 的 SYS_CNT 是不同时钟域：
                #   simd SYS_CNT = 0.989 GHz；simt clock64 = 1.65 GHz（实测）
                clk_mhz = SYS_CNT_MHZ if mode == "simd" else 1650.0
                for nm in ("load", "store"):
                    med = statistics.median(diffs[nm])
                    row[nm + "_ticks"] = med
                    row[nm + "_ns"] = round(med * 1000.0 / clk_mhz, 1)
                table.append(row)
                print("%-9s grid=%-2d barr=%d  load=%8.1fns  store=%8.1fns"
                      % (mode, grid, barr, row["load_ns"], row["store_ns"]),
                      flush=True)
    (OUT / "RESULTS_part3_barrier.txt").write_text(
        json.dumps(table, indent=1), encoding="utf-8")
    print("RESULTS_part3_barrier.txt written")


if __name__ == "__main__":
    main()
