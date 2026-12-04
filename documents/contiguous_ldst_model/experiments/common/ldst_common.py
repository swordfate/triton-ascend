"""连续访存小实验 —— 共享测量模块 ldst_common。

方法见 documents/triton_ldst_timing/triton_loadstore标定方法_20261125.md：
  simd : 双 barrier + SYS_CNT，1 tick = 1 ns，每程序窗口 ns = t1 - t0
  simt : 双 barrier + CLOCK64 ticks，每程序窗口 ns = ticks / rate[vec]；
         rate 由同一进程内 R1 对 R128 的轮数差分标定（profiler Duration）

所有实验脚本共同遵守的约定：
  * TIME 缓冲区每个程序 16 个 int64 槽（128 字节，独占一条 cache line）：[16*pid] = t0，
    [16*pid+1] = t1。kernel 里写 TIME + pid * 16。
  * 窗口内要用的操作数（地址、mask、要写的值）一律在第一个 barrier **之前**算好。
    TTIR 的操作顺序就是源码顺序，读钟在内联汇编里、排在 barrier 之后，不会被提到它们前面。
    **不要用归约去"钉"读钟**（曾写成 t0 = clk() + anchor(x)）：编译出来是先读钟、后归约，
    归约整个落在计时窗口里（2026-11-27 在 37 上由 TTIR 确认；simd store 的 fp32/fp16/bf16
    因此多量了约 0.1 ns/元素）。窗口外算好、但窗口里的操作不依赖它的值（例如只为预热而读的
    load），在窗口之后用掉它（sink store）来保活。
  * 每个变体编译后，共享模块解析 TTIR，把两个 barrier 之间的操作名记进结果行的 window_ops。
  * 一个对照组里的各个变体共用同一副骨架，只允许被研究的那一处不同。
  * 每个点取各程序窗口的 ppmax（各程序多次 launch 取中位后的最大值）。

--dry-run ：只编译不启动。每个变体用 kernel.warmup 编译一遍，不分配显存、不发射
            kernel、不标频；用来在上机前确认所有变体都能编过。
--passes N：测量遍数。第 1 遍边编译边测只作参考；之后各遍没有编译间隔，结论用最后一遍。
"""
import argparse
import csv
import json
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import triton
import triton.language as tl

CLK_ASM = "MOV $0, SYS_CNT"
PATCH_RE = re.compile(r'tt\.elementwise_inline_asm "MOV \$0, SYS_CNT"[^>]*-> i64')
INLINE_ASM_REASON = "inline elementwise assembly"
NUM_VECTOR_CORES = 56
# TIME 槽的哨兵：按"等于这个值"判断某个槽有没有被写，不能按"是负数"判断。
# CLOCK64 的读数高位因核而异，有的核读成 int64 是负数（2026-11-27 在 37 上确认：
# 同一个核两次读数高位相同、差值正常，不同核高位不同）。曾用 min(t) < 0 判断，
# 结果 grid=1 时调度到"负数核"上的变体被误判成没写，grid>1 时必然误判。
TIME_UNWRITTEN = -(2 ** 63)
# 每个程序在 TIME 缓冲区里占 16 个 int64 槽（128 字节），只用前两个。
# 不能每个程序只占 2 个槽：t0 是读完立刻存的（见下），多程序时 56 个程序的 t0 会挤进
# 同几条 cache line，写与写互相串行化，而第二个 barrier 要等它们完成——窗口里多出
# 200~700 ns 的争用（2026-11-27 第 4 轮 S5：simd store 1KB 在 grid=56 是 637 ns，
# grid=1 是 228；第 3 轮 t0 还是在窗口之后才存的时候是 210 对 207）。独占一条 line 就没有争用。
TIME_SLOTS = 16
# 每种 dtype 一个数据池。cold 轮换一圈后旧数据必已被挤出 L2（约 128MB）：
# 1GB 是为了容纳最大的配置（例如 S7 grid=56、k=64 时每次 launch 读约 59MB），
# 池太小的话两三次 launch 就绕回一圈，"不在 L2"就没有保证了
POOL_BYTES = 1024 * 1024 * 1024
# bishengir 对每个 SIMT VF 打印的一行，实测形如：
#   [BISHENG] SIMT VF Function properties for xxx: Stack size: 0 bytes, Used register number: 20
# Stack size > 0 即用了私栈（寄存器溢出）。
SIMT_RES = re.compile(r"Stack size:\s*(\d+)\s*bytes,\s*Used register number:\s*(\d+)")
# 输出里其它可能表示溢出 / 私栈的关键词（兜底用）
RESOURCE_HINT = re.compile(r"spill|stack|\bSTK\b|\bLDK\b|local memory|private", re.I)
DTYPES = {
    "int8": torch.int8, "fp16": torch.float16, "bf16": torch.bfloat16,
    "fp32": torch.float32, "int32": torch.int32, "int64": torch.int64,
}

_STATE = {"tag": "", "out_dir": None, "dump_ir": False, "compiles": [], "dry_run": False}
# 编译标志登记表：(kernel 名, 启动参数, constexpr, 参数类型签名) -> 标志。
# 第 2 遍测量时 kernel 命中编译缓存、没有新的编译记录，标志要从这里沿用。
_FLAGS = {}


# --------------------------------------------------------------------------
# 时钟；以及检查"计时窗口里到底有什么"
# --------------------------------------------------------------------------
@triton.jit
def clk():
    # 注意：汇编串必须写字面量。@triton.jit 函数里不能引用模块级的普通全局变量
    # （会报 "Cannot access global variable ... from within @jit'ed function"）。
    return tl.inline_asm_elementwise("MOV $0, SYS_CNT", "=l,~{memory}", [], dtype=tl.int64, is_pure=False, pack=1)


def window_ops(ttir):
    """TTIR 里第一个和第二个 gpu.barrier 之间的操作：返回 (操作名列表, 这一段原文)。

    操作名按出现顺序去重；多行的操作（归约的区域）里各行的操作名各算一个。
    找不到两个 barrier 时返回 (None, "")。用来核对"窗口里只有想测的东西"。
    """
    lines = [ln for ln in (ttir or "").splitlines() if not ln.lstrip().startswith("#loc")]
    bars = [i for i, ln in enumerate(lines) if ln.strip().startswith("gpu.barrier")]
    if len(bars) < 2:
        return None, ""
    seg = lines[bars[0] + 1:bars[1]]
    ops = []
    for ln in seg:
        m = re.match(r'\s*(?:%[\w.$-]+ = )?("?[\w.$-]+"?)', ln)
        if not m:
            continue
        name = m.group(1).strip('"')
        if name not in ops:
            ops.append(name)
    return ops, "\n".join(seg)


def window_problem(ttir):
    """窗口里有不该有的东西时返回说明文字，否则返回空串。

    曾经的 anchor() 的特征：窗口里有归约（tt.reduce），归约结果与常量 -1e30 比较
    （arith.cmpf），再扩成 int64（arith.extui）。常量本身定义在函数开头、不在窗口那一段里，
    所以要分两处看。整数 dtype 下这个归约会被整个折叠掉，窗口是干净的——这正是当时只有
    fp32/fp16/bf16 的 store 多量了归约的原因。
    """
    ops, seg = window_ops(ttir)
    if ops is None:
        return ""
    if "tt.reduce" in ops and "arith.cmpf" in ops and "arith.extui" in ops \
            and "-1.000000e+30" in (ttir or ""):
        return ('anchor() 的归约落在计时窗口里（tt.reduce + cmpf -1e30 + extui）：'
                '操作数要在第一个 barrier 之前算好，不要钉读钟')
    # t0 必须读完立刻存进 TIME：窗口里的第一条访存必须是存 t0 的那一条 store（标量 int64 指针）。
    # simt 下 clock64 是纯函数，不在窗口开头用掉的话会被编译器下沉到窗口操作之后。
    mem = [ln.strip() for ln in seg.splitlines() if re.search(r"\btt\.(load|store)\b", ln)]
    if not mem:
        return "窗口里没有存 t0 的 store：读完 t0 要立刻 tl.store(TIME + pid * 16, t0)"
    if not (mem[0].startswith("tt.store") and re.search(r":\s*!tt\.ptr<i64>\s*(loc\(.*\))?$", mem[0])):
        return ("窗口里的第一条访存不是存 t0 的 store：读完 t0 要立刻 tl.store(TIME + pid * 16, t0)"
                "（simt 下否则 t0 会被编译器下沉到窗口操作之后）")
    return ""


# --------------------------------------------------------------------------
# 编译钩子：simt 下把时钟占位符换成 clock64，并留下编译记录
# --------------------------------------------------------------------------
_orig_run = subprocess.run


def _as_text(x):
    """triton 调 bishengir 时有的带 text=True、有的不带（拿到的是 bytes），两种都保留。"""
    if isinstance(x, bytes):
        return x.decode(errors="replace")
    return x if isinstance(x, str) else ""


def _save_compile(record):
    _STATE["compiles"].append(record)
    out_dir = _STATE["out_dir"]
    if out_dir:
        (out_dir / "compile_logs").mkdir(parents=True, exist_ok=True)
        n = len(_STATE["compiles"])
        text = [f"tag: {record['tag']}", f"cmd: {record['cmd']}", f"rc: {record['rc']}",
                f"pure_simt: {record['pure_simt']}  patched: {record['patched']}",
                f"auto_blockify_loop: {record['auto_blockify_loop']}  {record['super_block_factor']}",
                "---- stdout ----", record["stdout"] or "", "---- stderr ----", record["stderr"] or ""]
        (out_dir / "compile_logs" / f"{n:03d}_{record['tag'].replace('/', '__').replace('#', '_')}.log").write_text("\n".join(text))


def _hooked_run(cmd, *a, **kw):
    if not (isinstance(cmd, (list, tuple)) and cmd and "bishengir" in os.path.basename(str(cmd[0]))):
        return _orig_run(cmd, *a, **kw)
    args = [str(c) for c in cmd]
    if "--help" in args:
        return _orig_run(cmd, *a, **kw)
    pure_simt = any(c == "--pure-simt" or c.startswith("--pure-simt=") for c in args)
    record = {
        "tag": _STATE["tag"], "cmd": " ".join(args), "pure_simt": pure_simt, "patched": 0,
        "auto_blockify_loop": any(c == "--enable-auto-blockify-loop" for c in args),
        "super_block_factor": next((c.split("=")[-1] for c in args if c.startswith("--super-block-factor=")), ""),
        "stdout": "", "stderr": "", "rc": None,
    }
    for arg in cmd[1:]:
        p = Path(str(arg))
        if p.suffix in (".mlir", ".ttir", ".ll") and p.is_file():
            text = p.read_text()
            if CLK_ASM in text:
                if _STATE["dump_ir"] and _STATE["out_dir"]:
                    (_STATE["out_dir"] / "ir").mkdir(parents=True, exist_ok=True)
                    (_STATE["out_dir"] / "ir" / (_STATE["tag"].replace("/", "__").replace("#", "_") + ".ttir.mlir")).write_text(text)
                if pure_simt:
                    new, n = PATCH_RE.subn("ascend_dpx.clock64", text)
                    if n:
                        p.write_text(new)
                        record["patched"] = n
            break
    try:
        res = _orig_run(cmd, *a, **kw)
    except subprocess.CalledProcessError as e:
        record["rc"] = e.returncode
        record["stdout"] = _as_text(e.stdout)
        record["stderr"] = _as_text(e.stderr)
        _save_compile(record)
        raise
    record["rc"] = res.returncode
    record["stdout"] = _as_text(res.stdout)
    record["stderr"] = _as_text(res.stderr)
    _save_compile(record)
    return res


def allow_auto_blockify_for_clock_kernels():
    """备用手段：让带时钟占位符的 kernel 不被 AutoBlockify 黑名单拦下。默认不要开。

    实测（显式 compile_mode="simt_only"，编译检查）：带时钟占位符的 kernel 本来就会带
    --enable-auto-blockify-loop，superblock_factor > 1 时也会带 --super-block-factor，
    并不需要放开黑名单；而 enable_auto_blockify=False 会被忽略，V1 关不掉。
    所以本函数只在"发现 --super-block-factor 没有传下去"时才拿来兜底。
    用了它就必须先过 check_program_ids 自检。
    """
    import importlib
    _ut = importlib.import_module("triton.backends.ascend.utils")
    importlib.import_module("triton.backends.ascend.compiler")
    orig = _ut._get_auto_blockify_blacklist_reasons
    if getattr(orig, "_ldst_patched", False):
        return
    fn = orig

    def reasons(ir_text):
        r = fn(ir_text)
        if CLK_ASM in ir_text:
            r = [x for x in r if x != INLINE_ASM_REASON]
        return r
    reasons._ldst_patched = True
    # 凡是按名字 import 了这个函数的模块，逐个替换，避免漏掉某一处引用
    for name, mod in list(sys.modules.items()):
        if mod is not None and getattr(mod, "_get_auto_blockify_blacklist_reasons", None) is fn:
            mod._get_auto_blockify_blacklist_reasons = reasons


def set_tag(tag):
    _STATE["tag"] = tag


def err_text(e):
    """异常链最底层的"类型: 原因"。triton 的 CompilationError 外层只有出错位置，
    真正的原因挂在 __cause__ / __context__ 上，所以要一路走到底。"""
    c, seen = e, 0
    while (c.__cause__ or c.__context__) is not None and seen < 8:
        c = c.__cause__ or c.__context__
        seen += 1
    return f"{type(e).__name__} <- {type(c).__name__}: {str(c).strip()[-300:]}"


def last_compiles(tag):
    """某个 tag 对应的编译记录（不含命令行与输出正文）。"""
    return [{k: v for k, v in r.items() if k not in ("cmd", "stdout", "stderr")}
            for r in _STATE["compiles"] if r["tag"] == tag]


def _records_flags(recs):
    """从若干条编译记录里汇总标志：纯 simt、时钟补丁数、AutoBlockify、superblock factor、
    SIMT VF 的私栈大小与寄存器数（多个 VF 取最大）。"""
    stack, regs, hits = [], [], []
    for r in recs:
        text = (r["stdout"] or "") + "\n" + (r["stderr"] or "")
        for m in SIMT_RES.finditer(text):
            stack.append(int(m.group(1)))
            regs.append(int(m.group(2)))
        for line in text.splitlines():
            if RESOURCE_HINT.search(line):
                s = line.strip()
                if s not in hits:
                    hits.append(s)
    return {"pure_simt": any(r["pure_simt"] for r in recs),
            "clock_patched": sum(r["patched"] for r in recs),
            "auto_blockify_loop": any(r["auto_blockify_loop"] for r in recs),
            "super_block_factor": (recs[0]["super_block_factor"] if recs else ""),
            "stack_bytes": (max(stack) if stack else None),
            "used_regs": (max(regs) if regs else None),
            "resource_hits": hits[:6]}


def flags_for(key, n0):
    """第 n0 条之后是本次调用期间新增的编译记录；有就登记，没有（命中缓存）就沿用同 key 的。"""
    recs = _STATE["compiles"][n0:]
    if recs:
        _FLAGS[key] = _records_flags(recs)
    return dict(_FLAGS.get(key, _records_flags([])))


def _kernel_key(kernel, kw, cexpr, args):
    sig = []
    for a in args:
        if isinstance(a, torch.dtype):
            sig.append(str(a))
        elif torch.is_tensor(a):
            sig.append(str(a.dtype))
        else:
            sig.append(type(a).__name__)
    return (getattr(kernel, "__name__", str(kernel)), repr(sorted(kw.items())),
            repr(sorted(cexpr.items())), tuple(sig))


def resource_hits(tag, limit=6):
    """某个 tag 的编译输出里可能是溢出 / 私栈的行。"""
    return _records_flags([r for r in _STATE["compiles"] if r["tag"] == tag])["resource_hits"][:limit]


def resource_summary(tag):
    """某个 tag 的私栈字节数与寄存器数（stack_bytes > 0 即寄存器溢出）。"""
    f = _records_flags([r for r in _STATE["compiles"] if r["tag"] == tag])
    return {"stack_bytes": f["stack_bytes"], "used_regs": f["used_regs"]}


def setup(device=0, dump_ir=False, superblock_clock=False, dry_run=False):
    import torch_npu  # noqa: F401
    if subprocess.run is not _hooked_run:
        subprocess.run = _hooked_run
    if not dry_run:
        torch_npu.npu.set_device(device)
    if superblock_clock:
        allow_auto_blockify_for_clock_kernels()
    return {"host": socket.gethostname(), "device": device, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "dry_run": dry_run}


# --------------------------------------------------------------------------
# 数据池：cold 轮换 / hot 复用
# --------------------------------------------------------------------------
_POOLS = {}


def get_pool(dtype):
    key = str(dtype)
    if key not in _POOLS:
        n = POOL_BYTES // torch.tensor([], dtype=dtype).element_size()
        t = torch.empty(n, dtype=dtype, device="npu")
        if dtype.is_floating_point:
            t.uniform_(0.0, 1.0)
        else:
            t.random_(0, 127)
        _POOLS[key] = {"t": t, "cur": 0}
    return _POOLS[key]


class Slicer:
    """一次 launch 用到的数据切片。cold：每次换一段（不在 L2）；hot：始终从同一组固定偏移取，且同一次 launch 内各切片互不重叠。

    默认按 4096B 对齐以消除 <=4KB 访存的 addr mod 1KB/4KB 相位跳变。
    dry-run 下不分配显存，直接返回 dtype（给 kernel.warmup 当占位参数用）。
    """

    def __init__(self, residency="cold", align_bytes=4096):
        if residency not in ("cold", "hot"):
            raise ValueError(f"residency must be cold/hot, got {residency}")
        self.residency = residency
        self.align_bytes = align_bytes
        self._hot_cur = {}

    def get(self, nelem, dtype):
        if _STATE["dry_run"]:
            return dtype
        esize = torch.tensor([], dtype=dtype).element_size()
        align = max(1, self.align_bytes // esize)
        p = get_pool(dtype)
        if self.residency == "hot":
            key = str(dtype)
            cur = self._hot_cur.get(key, 0)
            cur = (cur + align - 1) // align * align
            if cur + nelem > p["t"].numel():
                raise RuntimeError(f"hot slice {cur}+{nelem} exceeds pool {p['t'].numel()}")
            sl = p["t"][cur:cur + nelem]
            self._hot_cur[key] = cur + nelem
            return sl
        cur = (p["cur"] + align - 1) // align * align
        if cur + nelem > p["t"].numel():
            cur = 0
        sl = p["t"][cur:cur + nelem]
        p["cur"] = cur + nelem
        return sl


# --------------------------------------------------------------------------
# TIME 缓冲区：分配、清成哨兵、检查哪些槽没被写
# --------------------------------------------------------------------------
def time_buffer(grid):
    """TIME 缓冲区：每个程序 TIME_SLOTS 个 int64 槽，初值是哨兵 TIME_UNWRITTEN。"""
    return torch.full((grid * TIME_SLOTS,), TIME_UNWRITTEN, dtype=torch.int64, device="npu")


def clear_time(buf):
    """把 TIME 缓冲区全部填回哨兵，并等到填完。"""
    buf.fill_(TIME_UNWRITTEN)
    torch.npu.synchronize()


def used_slots(grid):
    """grid 个程序真正用到的 TIME 下标：每个程序 16*pid 和 16*pid+1。"""
    return [i for p in range(grid) for i in (TIME_SLOTS * p, TIME_SLOTS * p + 1)]


def unwritten_slots(t, grid=None):
    """TIME 数组（已读到主机）里仍然等于哨兵的下标；非空说明有的程序没写。

    给了 grid 时只看用到的槽（每个程序 16 个槽里只用 2 个，其余的永远是哨兵）。"""
    idx = used_slots(grid) if grid else range(len(t))
    return [i for i in idx if t[i] == TIME_UNWRITTEN]


def read_time(t, grid):
    """TIME 数组（已读到主机）-> 每个程序的窗口 ticks [t1 - t0]。有用到的槽没被写就抛 RuntimeError。"""
    miss = unwritten_slots(t, grid)
    if miss:
        raise RuntimeError(f"kernel did not write every TIME slot; unwritten {miss[:8]}")
    return [t[TIME_SLOTS * p + 1] - t[TIME_SLOTS * p] for p in range(grid)]


# --------------------------------------------------------------------------
# 启动参数
# --------------------------------------------------------------------------
def launch_kwargs(mode, grid, num_warps=4, factor=1):
    if mode == "simd":
        return {"compile_mode": "simd"}
    kw = {"compile_mode": "simt_only", "num_warps": num_warps,
          "logical_program_count_hint": grid, "physical_vector_core_count_hint": NUM_VECTOR_CORES}
    if factor != 1:
        kw["superblock_factor"] = factor
    return kw


# --------------------------------------------------------------------------
# 标频：同一进程内 R1 对 R128 轮数差分
# --------------------------------------------------------------------------
@triton.jit(do_not_specialize=["rounds"])
def rate_load(X, OUT, TIME, rounds, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    for _ in range(rounds):
        acc += tl.load(X + offs)
        tl.debug_barrier()
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, acc)
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit(do_not_specialize=["rounds"])
def rate_store(D, TIME, rounds, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = (offs + 1).to(tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    for _ in range(rounds):
        tl.store(D + offs, v)
        tl.debug_barrier()
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


def _dry_rate(op, grid, num_warps, factor):
    """dry-run 下不标频，给一个占位的 rate 让脚本能走完编译流程。"""
    return {"op": op, "grid": grid, "num_warps": num_warps, "factor": factor, "rcal": 128, "pairs": 8,
            "rate": [1000.0] * grid, "rate_med": 1000.0, "rate_min": 1000.0, "rate_max": 1000.0,
            "prof_1_us": 0.0, "prof_R_us": 0.0, "win_R_ns_med": 0.0, "win_over_prof": 0.0, "dry_run": True}


# 标频的可信带：窗口 ns / profiler ns。g=1 下 load 约 0.84~0.90、store 约 0.95；g=56 的 load 约 0.72。
# 共享卡上别的进程会让 profiler 里的 Duration 变长（核在排队，或核频在会话中间变了），
# 差分出来的 rate 就不可信：2026-11-27 在 37 上见过 0.05、0.21、0.23，对应的 rate 偏离 30%~45%。
WIN_OVER_PROF_MIN, WIN_OVER_PROF_MAX = 0.65, 1.05
WIN_OVER_PROF_MIN_MULTI = 0.60            # grid > 1 时 load 的合法值只有 0.63~0.75
# rate 的下限：生产状态的核钟约 1600~1760 tick/us。明显低于 1000 说明卡处于深闲低频态
# （空闲卡上是 100），或者这一次标频的 profiler 时长被编译后的首次 launch 搞乱了
# （2026-11-27 第 4 轮 S5 补跑的第 0 遍里，grid=4 / 8 的 store 标频得到 182 / 192 tick/us，
# 窗口/profiler 却在带内）。两种情况下的 rate 都不代表生产状态。
RATE_MIN = 1000.0


def calibrate_rate(op, grid, num_warps=4, factor=1, rcal=128, pairs=8, residency="cold"):
    """返回 {"rate": [每 vec 的 tick/us], "rate_med", ...}。op 取 "load" 或 "store"。

    每次标完检查 win_over_prof 是否在可信带内（grid=1：[0.65, 1.05]；grid>1 的下限是 0.60）；不在就重标，
    最多 3 次。3 次后按下面的规则收尾：
      * rate_med ≥ RATE_MIN 且离带最近的那个 win/prof ≥ 0.30 → 返回它并带 rate_suspect=True。
        共享卡长期高负载时这是拿到 simt 数据的唯一办法；同一次实验内部的相对比较用 ticks，
        不受 rate 误差影响，绝对 ns 有与偏差同量的系统误差，分析时要看 rate_suspect。
      * rate_med < RATE_MIN 或 win/prof < 0.30 → 抛 RuntimeError（深闲态 / profiler 被搞乱的垃圾标频）。
    """
    last = None
    best = None                        # (离带的距离, 结果)——三次都不在带内时的兜底候选
    for attempt in range(1, 4):
        r = _calibrate_rate_once(op, grid, num_warps, factor, rcal, pairs, residency)
        if _STATE["dry_run"]:
            return r
        wop = r["win_over_prof"]
        r["attempts"] = attempt
        if r["rate_med"] < RATE_MIN:
            print(f"  [WARN] rate({op}, g={grid}, W={num_warps}) 第 {attempt} 次：rate_med={r['rate_med']:.0f} tick/us "
                  f"低于 {RATE_MIN:.0f}（核处于深闲低频态，或 profiler 时长被搞乱），这次标频不可信"
                  + ("，重标" if attempt < 3 else ""), flush=True)
            last = r
            continue
        # grid > 1 时取中位的那个 vector 的窗口比 profiler 记的（最慢的 vector）短，
        # load 的合法值只有 0.63~0.75，下限放宽
        wmin = WIN_OVER_PROF_MIN if grid == 1 else WIN_OVER_PROF_MIN_MULTI
        if wmin <= wop <= WIN_OVER_PROF_MAX:
            if attempt > 1:
                print(f"  [rate {op} g={grid} W={num_warps}] 第 {attempt} 次标频才在带内：窗口/profiler={wop:.3f}",
                      flush=True)
            return r
        print(f"  [WARN] rate({op}, g={grid}, W={num_warps}) 第 {attempt} 次：窗口/profiler={wop:.3f} 不在 "
              f"[{wmin}, {WIN_OVER_PROF_MAX}]，这次标频不可信" + ("，重标" if attempt < 3 else ""),
              flush=True)
        dist = max(0.0, wmin - wop) + max(0.0, wop - WIN_OVER_PROF_MAX)
        if best is None or dist < best[0]:
            best = (dist, r)
        last = r
    if best is not None and best[1]["win_over_prof"] >= 0.30:
        r = best[1]
        r["rate_suspect"] = True
        print(f"  [WARN] rate({op}, g={grid}, W={num_warps})：3 次都不在带内，返回离带最近的一次并标 "
              f"rate_suspect（win/prof={r['win_over_prof']:.3f}，rate_med={r['rate_med']:.0f}）。"
              f"同趟内部的相对比较用 ticks 不受影响；绝对 ns 有系统偏差，分析时看 rate_suspect。", flush=True)
        return r
    raise RuntimeError(f"rate calibration suspect (op={op}, g={grid}, W={num_warps}): win/prof="
                       f"{last['win_over_prof']:.3f} outside [{WIN_OVER_PROF_MIN_MULTI if grid > 1 else WIN_OVER_PROF_MIN}, "
                       f"{WIN_OVER_PROF_MAX}] after 3 attempts")


def _calibrate_rate_once(op, grid, num_warps=4, factor=1, rcal=128, pairs=8, residency="cold"):
    """一次标频：同一 profiler session 内交错跑 rounds=1 与 rounds=rcal，按差分求 rate。"""
    import torch_npu.profiler as np_prof
    from torch_npu.profiler import ProfilerActivity
    fn = rate_load if op == "load" else rate_store
    name = fn.__name__
    kw = launch_kwargs("simt", grid, num_warps, factor)
    if _STATE["dry_run"]:
        set_tag(f"rate_{op}_g{grid}")
        try:
            if op == "load":
                rate_load.warmup(torch.float32, torch.float32, torch.int64, 128, grid=(grid,), BLOCK=8, **kw)
            else:
                rate_store.warmup(torch.float32, torch.int64, 128, grid=(grid,), BLOCK=8, **kw)
        except Exception as e:
            print(f"[COMPILE FAIL] rate_{op}_g{grid}: {err_text(e)}", flush=True)
        return _dry_rate(op, grid, num_warps, factor)
    time_buf = time_buffer(grid)
    blk = 8

    def go(r):
        sl = Slicer(residency)
        clear_time(time_buf)
        if op == "load":
            x = sl.get(grid * blk, torch.float32)
            o = sl.get(grid * blk, torch.float32)
            fn[(grid,)](x, o, time_buf, r, BLOCK=blk, **kw)
        else:
            d = sl.get(grid * blk, torch.float32)
            fn[(grid,)](d, time_buf, r, BLOCK=blk, **kw)
        torch.npu.synchronize()
        return read_time(time_buf.cpu().tolist(), grid)

    set_tag(f"rate_{op}_g{grid}")
    for _ in range(2):
        for r in (1, rcal):
            go(r)
    trace = Path(tempfile.mkdtemp(prefix="ldst_prof_"))
    ticks = {1: [], rcal: []}
    with np_prof.profile(activities=[ProfilerActivity.NPU],
                         on_trace_ready=np_prof.tensorboard_trace_handler(str(trace))):
        for _ in range(pairs):
            for r in (1, rcal):
                ticks[r].append(go(r))
    durs = []
    for f in sorted(trace.rglob("kernel_details.csv")):
        with open(f) as fh:
            durs += [float(row["Duration(us)"]) for row in csv.DictReader(fh)
                     if (row.get("Name") or "").startswith(name)]
    shutil.rmtree(trace, ignore_errors=True)
    if len(durs) != 2 * pairs:
        raise RuntimeError(f"rate calibration: csv rows {len(durs)} != {2 * pairs} (op={op})")
    prof = {1: statistics.median(durs[0::2]), rcal: statistics.median(durs[1::2])}
    med = {r: [statistics.median(c) for c in zip(*ticks[r])] for r in (1, rcal)}
    dp = prof[rcal] - prof[1]
    if dp <= 0:
        raise RuntimeError(f"rate calibration: prof delta {dp} <= 0 (op={op})")
    rate = [(b - a) / dp for a, b in zip(med[1], med[rcal])]
    # 同理乘 1000：win_r 是纳秒；win_over_prof 是"窗口 ns / profiler ns"
    win_r = statistics.median([t / r * 1000.0 for t, r in zip(med[rcal], rate)])
    return {"op": op, "grid": grid, "num_warps": num_warps, "factor": factor, "rcal": rcal,
            "pairs": pairs, "rate": rate, "rate_med": statistics.median(rate),
            "rate_min": min(rate), "rate_max": max(rate),
            "prof_1_us": prof[1], "prof_R_us": prof[rcal], "win_R_ns_med": win_r,
            "win_over_prof": win_r / (prof[rcal] * 1000.0)}


# --------------------------------------------------------------------------
# 测量
# --------------------------------------------------------------------------
class Runner:
    """mode = "simd" | "simt"。simt 必须先 calibrate_rate 并把结果传给 rate=。"""

    def __init__(self, mode, grid, num_warps=4, factor=1, n_launch=10, warmup=2,
                 residency="cold", rate=None, exp=""):
        if mode not in ("simd", "simt"):
            raise ValueError(mode)
        self.mode, self.grid, self.num_warps, self.factor = mode, grid, num_warps, factor
        self.n_launch, self.warmup, self.residency, self.rate, self.exp = n_launch, warmup, residency, rate, exp
        self.rows = []
        self._bufs = {}

    def kw(self, grid=None):
        return launch_kwargs(self.mode, grid or self.grid, self.num_warps, self.factor)

    def time_buf(self, grid):
        if _STATE["dry_run"]:
            return torch.int64          # 占位：warmup 会把它当成一个 int64 指针参数
        if grid not in self._bufs:
            self._bufs[grid] = time_buffer(grid)
        return self._bufs[grid]

    def run(self, kernel, make_args, tag, constexpr=None, rate=None, grid=None, kw_extra=None, **meta):
        """make_args(time_buf, slicer) -> kernel 的位置参数元组（TIME 由调用方放进元组）。

        返回结果行（dict）。meta 里的键值原样并入结果行（可覆盖 mode/grid/num_warps 等默认字段）。
        """
        grid = grid or self.grid
        rate = rate or self.rate
        kw = self.kw(grid)
        if kw_extra:
            kw.update(kw_extra)
        cexpr = dict(constexpr or {})
        full = f"{self.exp}/{tag}" if self.exp else tag
        n0 = len(_STATE["compiles"])
        if _STATE["dry_run"]:
            return self._compile_only(kernel, make_args, tag, grid, kw, cexpr, full, meta, n0)
        if self.mode == "simt" and rate is None:
            raise RuntimeError("simt needs rate: call H.calibrate_rate first")
        time_buf = self.time_buf(grid)
        set_tag(full)
        ret = None
        wops = None
        try:
            for i in range(self.warmup + self.n_launch):
                if i == self.warmup:
                    set_tag(full + "#measure")
                sl = Slicer(self.residency)
                clear_time(time_buf)
                args = make_args(time_buf, sl)
                if i == 0:
                    key = _kernel_key(kernel, kw, cexpr, args)
                ret = kernel[(grid,)](*args, **cexpr, **kw)
                torch.npu.synchronize()
                if i == 0:
                    wops = self._window(ret)       # 窗口里有不该有的东西就在这里抛错
                if i < self.warmup:
                    self._dump_asm(ret, full)
                    continue
                ticks = read_time(time_buf.cpu().tolist(), grid)
                if i == self.warmup:
                    per_launch = []
                per_launch.append(ticks)
        except Exception as e:  # 单个变体失败不影响其它变体
            row = dict(status="error", error=err_text(e), tag=tag)
            row.update(meta)
            print(f"[FAIL] {full}: {row['error']}", flush=True)
            self.rows.append(row)
            return row
        med = [statistics.median(c) for c in zip(*per_launch)]
        pp_launch = [max(x) for x in per_launch]
        ppmax_ticks = max(med)
        s_launch = sorted(pp_launch)
        # 先构造再 update：meta 里可能带有 num_warps、grid 这类同名关键字
        row = dict(status="ok", tag=tag, mode=self.mode, grid=grid, num_warps=self.num_warps,
                   factor=self.factor, residency=self.residency, n_launch=self.n_launch,
                   ppmax_ticks=ppmax_ticks, pmed_ticks=statistics.median(med), min_ticks=min(med),
                   ppmax_ticks_per_launch=pp_launch,
                   # 逐 launch 的 p25 与最小值：共享卡上别的进程会成片地拖慢 launch，
                   # 这两个数比中位数更接近"没有干扰时"的值
                   pp_p25_ticks=s_launch[int(0.25 * (len(s_launch) - 1))], ppmin_ticks=s_launch[0],
                   ppmax_ticks_launch_min=min(pp_launch), ppmax_ticks_launch_max=max(pp_launch),
                   ticks_med=med, window_ops=wops)
        row.update(flags_for(key, n0))
        if self.mode == "simd":
            row.update(ppmax_ns=ppmax_ticks, pmed_ns=statistics.median(med),
                       ns_per_program=med, rate_med=None)
        else:
            rv = rate["rate"] if len(rate["rate"]) == grid else None
            rm = rate["rate_med"]
            # rate 的单位是 tick/us，ticks / rate 得到的是微秒，乘 1000 才是纳秒
            ns = [t / (rv[p] if rv else rm) * 1000.0 for p, t in enumerate(med)]
            row.update(ppmax_ns=max(ns), pmed_ns=statistics.median(ns), ns_per_program=ns,
                       ppmax_ns_rate_med=ppmax_ticks / rm * 1000.0, rate_med=rm,
                       rate_op=rate["op"], rate_grid=rate["grid"],
                       rate_suspect=bool(rate.get("rate_suspect")))
        row.update(meta)
        self.rows.append(row)
        self._print(row)
        return row

    def _window(self, ret):
        """这个变体的 TTIR 里，计时窗口（第一、二个 barrier 之间）内的操作名列表。

        拿不到 TTIR 时返回 None。窗口里有不该有的东西（见 window_problem）就抛 RuntimeError，
        由 run() 记成这个变体的 error 行。
        """
        asm = getattr(ret, "asm", None)
        ttir = _as_text(asm.get("ttir")) if isinstance(asm, dict) else ""
        if not ttir:
            return None
        prob = window_problem(ttir)
        if prob:
            raise RuntimeError(f"timing window is polluted: {prob}")
        return window_ops(ttir)[0]

    def _compile_only(self, kernel, make_args, tag, grid, kw, cexpr, full, meta, n0):
        """--dry-run：只编译，不启动。"""
        set_tag(full)
        try:
            args = make_args(torch.int64, Slicer(self.residency))
            key = _kernel_key(kernel, kw, cexpr, args)
            ret = kernel.warmup(*args, grid=(grid,), **cexpr, **kw)
            wops = self._window(ret)
        except Exception as e:
            row = dict(status="compile_error", error=err_text(e), tag=tag)
            row.update(meta)
            print(f"[COMPILE FAIL] {full}: {row['error']}", flush=True)
            self.rows.append(row)
            return row
        row = dict(status="compiled", tag=tag, mode=self.mode, grid=grid,
                   num_warps=self.num_warps, factor=self.factor, window_ops=wops)
        row.update(flags_for(key, n0))
        row.update(meta)
        print(f"  [compiled] {full}  pure_simt={row['pure_simt']} patched={row['clock_patched']} "
              f"abl={row['auto_blockify_loop']} sbf={row['super_block_factor'] or '-'} "
              f"stack={row['stack_bytes']} regs={row['used_regs']}  window={','.join(wops or [])}", flush=True)
        self.rows.append(row)
        return row

    def _print(self, row):
        if row["status"] != "ok":
            return
        extra = {k: v for k, v in row.items()
                 if k in ("dtype", "bytes", "elements", "I", "R", "k", "mask", "op", "stack_bytes", "used_regs")}
        print(f"  {row['tag']:<44s} ppmax={row['ppmax_ns']:>12.1f} ns  pmed={row['pmed_ns']:>12.1f} ns  "
              f"ticks={row['ppmax_ticks']:>9.1f}" + (f"  rate={row['rate_med']:.0f}" if row.get("rate_med") else "")
              + (f"  {extra}" if extra else "")
              + (f"  window={','.join(row['window_ops'])}" if row.get("window_ops") else ""), flush=True)

    def _dump_asm(self, ret, full):
        if not (_STATE["dump_ir"] and _STATE["out_dir"] and ret is not None and hasattr(ret, "asm")):
            return
        d = _STATE["out_dir"] / "ir"
        d.mkdir(parents=True, exist_ok=True)
        asm = ret.asm
        items = asm.items() if isinstance(asm, dict) else []
        for stage, text in items:
            if isinstance(text, str) and text:
                (d / f"{full.replace('/', '__').replace('#', '_')}.{stage}").write_text(text)


# --------------------------------------------------------------------------
# superblock 自检
# --------------------------------------------------------------------------
@triton.jit
def pid_probe(OUT, TIME):
    pid = tl.program_id(0)
    pid64 = pid.to(tl.int64)
    tl.store(OUT + pid, pid)
    tl.store(TIME + pid * 16, pid64 * 10)
    tl.store(TIME + pid * 16 + 1, pid64 * 10 + 1)


def check_program_ids(grid, kw):
    """确认 grid 个逻辑程序各有自己的 program_id，并且每个程序的 TIME 槽都写到了。

    superblock 把多个逻辑程序并进一个物理程序；如果 program_id 不再是逻辑程序号，
    计时槽会互相覆盖，测出来的窗口就是错的。返回 (ok, 说明)。
    dry-run 下只编译探针并报告编译标志（自检要等真正上机）。
    """
    n0 = len(_STATE["compiles"])
    key = ("pid_probe", repr(sorted(kw.items())))
    set_tag("pid_probe")
    if _STATE["dry_run"]:
        try:
            pid_probe.warmup(torch.int32, torch.int64, grid=(grid,), **kw)
        except Exception as e:
            return False, "dry-run: pid_probe compile failed: " + err_text(e)
        f = flags_for(key, n0)
        return True, (f"dry-run（只编译，未自检） auto_blockify_loop={f['auto_blockify_loop']}"
                      f" super_block_factor={f['super_block_factor'] or '-'}"
                      f" clock_patched={f['clock_patched']}")
    out = torch.full((grid,), -1, dtype=torch.int32, device="npu")
    time_buf = time_buffer(grid)
    try:
        pid_probe[(grid,)](out, time_buf, **kw)
        torch.npu.synchronize()
    except Exception as e:
        return False, f"pid_probe launch failed: {err_text(e)}"
    ids_ok = torch.equal(out.cpu(), torch.arange(grid, dtype=torch.int32))
    t = time_buf.cpu().tolist()
    slots_ok = all(t[TIME_SLOTS * p] == p * 10 and t[TIME_SLOTS * p + 1] == p * 10 + 1 for p in range(grid))
    f = flags_for(key, n0)
    return ids_ok and slots_ok, (f"ids_ok={ids_ok} slots_ok={slots_ok}"
                                 f" auto_blockify_loop={f['auto_blockify_loop']}"
                                 f" super_block_factor={f['super_block_factor'] or '-'}")


# --------------------------------------------------------------------------
# 命令行、输出
# --------------------------------------------------------------------------
def add_common_args(ap):
    ap.add_argument("--device", type=int, default=0, help="ASCEND_RT_VISIBLE_DEVICES 之后的逻辑卡号")
    ap.add_argument("--n-launch", type=int, default=10, help="每个变体的测量 launch 数")
    ap.add_argument("--warmup", type=int, default=5,
                    help="编译后丢弃的预热 launch 数（默认 5：编译后头几次 launch 的 ticks 明显不同，要丢掉）")
    ap.add_argument("--residency", choices=["cold", "hot"], default="cold", help="数据不在 L2 / 一直在 L2")
    ap.add_argument("--quick", action="store_true", help="只跑最小的一组取值，用来冒烟")
    ap.add_argument("--passes", type=int, default=4,
                    help="测量遍数（默认 4）：第 1 遍边编译边测、只作参考；之后各遍没有编译间隔。"
                         "分析时每个格子取各遍里中位数最小的一遍（H.best_rows）")
    ap.add_argument("--dry-run", action="store_true", help="只编译不启动：检查每个变体能否编过")
    ap.add_argument("--out-dir", default="", help="结果目录，默认是脚本所在目录下的 results/")
    ap.add_argument("--dump-ir", action="store_true", help="保存各变体的 TTIR / TTAdapter / NPUIR")
    ap.add_argument("--keep-cache", action="store_true", help="保留本次运行的 triton 编译缓存")
    return ap


def begin(args, exp, superblock_clock=False):
    out_dir = Path(args.out_dir) if args.out_dir else Path(sys.argv[0]).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    # 每次运行用全新的编译缓存：避免上一次编出来的二进制被复用
    cache = out_dir / f"_triton_cache_{os.getpid()}"
    os.environ["TRITON_CACHE_DIR"] = str(cache)
    ctx = setup(device=args.device, dump_ir=args.dump_ir, superblock_clock=superblock_clock,
                dry_run=getattr(args, "dry_run", False))
    if getattr(args, "dry_run", False):
        args.passes = 1          # 只编译不测量，不需要第二遍
    ctx.update(exp=exp, out_dir=str(out_dir), cache_dir=str(cache), passes=args.passes,
               keep_cache=bool(getattr(args, "keep_cache", False)))
    _STATE.update(out_dir=out_dir, dump_ir=args.dump_ir, dry_run=getattr(args, "dry_run", False))
    print(f"== {exp} == host={ctx['host']} device={ctx['device']} time={ctx['time']} "
          f"residency={args.residency} n_launch={args.n_launch} quick={args.quick} passes={args.passes} "
          f"dry_run={_STATE['dry_run']}", flush=True)
    return ctx


def save_rows(ctx, rows, rates=()):
    out_dir = Path(ctx["out_dir"])
    (out_dir / "results").mkdir(parents=True, exist_ok=True)
    suffix = "_dryrun" if _STATE["dry_run"] else ""
    path = out_dir / "results" / f"{ctx['exp']}{suffix}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"_header": ctx, "rates": list(rates)}, ensure_ascii=False) + "\n")
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "compile_records.jsonl", "w", encoding="utf-8") as fh:
        for r in _STATE["compiles"]:
            fh.write(json.dumps({k: v for k, v in r.items() if k not in ("stdout", "stderr")},
                                ensure_ascii=False) + "\n")
    return path


def finish(ctx, rows, rates=(), keep_cache=None):
    """存结果、清编译缓存。返回退出码：至少有一个变体成功（ok / compiled）为 0。"""
    path = save_rows(ctx, rows, rates)
    ok = [r for r in rows if r.get("status") in ("ok", "compiled")]
    bad = [r for r in rows if r.get("status") not in ("ok", "compiled", "skipped_precheck")]
    print(f"\n== {ctx['exp']} done: ok={len(ok)} error={len(bad)} -> {path}", flush=True)
    if keep_cache is None:
        keep_cache = ctx.get("keep_cache", False)
    if not keep_cache:
        shutil.rmtree(ctx["cache_dir"], ignore_errors=True)
    return 0 if ok else 1


# 结果行里标识"是哪一个变体"的字段：best_rows 用它们加 tag 组成格子的键
CELL_FIELDS = ("mode", "op", "dtype", "bytes", "group", "mask", "variant", "kind", "name", "grid", "num_warps",
               "factor", "W", "F", "E", "I", "R", "k", "K", "residency", "n_valid", "block", "elements", "NL", "NS", "C",
               "addr", "alias", "dep", "mask_ratio", "shape_2d", "stride_kind", "red_kind", "with_clk")


def cell_of(r):
    """格子的键：tag + 结果行里所有标识变体的字段（不含随遍数变化的字段）。"""
    return (r.get("tag"),) + tuple((k, r[k]) for k in CELL_FIELDS if k in r)


def best_rows(rows, passes, how="median"):
    """给分析用的行：每个格子在各遍（不含含编译的第 0 遍）里选一遍，标成最后一遍。

    共享卡上别的进程会成片地拖慢 launch，干扰只会让时间变大。同一个格子多测几遍，按 how 选一遍：
      how="median"（默认）：取各遍 ppmax_ns 的中位。三遍里有一遍被干扰，选中的仍是没被干扰的那遍；
          store 的窗口是双相的（同一格在不同遍里可能落在快相或慢相），取中位选的是多数遍所在的相。
      how="min"：取最小的一遍。更抗干扰，但对双相的格子会系统性地偏快（2026-11-27 第 4 轮 S2 里
          simt 4KB 的无 mask store：各遍是 374 / 626 / 632，取最小是 374，而冷热、冒烟实验里
          同一配置单遍取中位是 622 / 603）。
    各实验的分析本来就只看 pass_idx == 最后一遍 的行，所以把选中的行的 pass_idx 改成最后一遍即可，
    选自第几遍记在 chosen_pass 里。
    返回：第 0 遍的行原样保留（有的分析要拿它看重复性）+ 所有失败的行 + 每个格子选中的那一行。
    格子由 tag 加上结果行里所有标识变体的字段（k、bytes、C、NL、NS……见 CELL_FIELDS）共同确定：
    有的实验 tag 里不含迭代次数这类维度（S7 的 tag 没有 k），只按 tag 分会把不同的点并成一个格子。
    只有一遍时就是原来的"只用最后一遍"。
    """
    last = passes - 1
    keep = [dict(r) for r in rows if r.get("pass_idx", 0) == 0 or r.get("status") != "ok"]
    cand = {}
    for r in rows:
        p = r.get("pass_idx", 0)
        if p < 1 or r.get("status") != "ok" or r.get("ppmax_ns") is None:
            continue
        cand.setdefault(cell_of(r), []).append(r)
    chosen = []
    for rs in cand.values():
        rs.sort(key=lambda r: r["ppmax_ns"])
        r = rs[0] if how == "min" else rs[(len(rs) - 1) // 2]       # 偶数个时取偏小的那个中位
        chosen.append(r)
    for r in chosen:
        c = dict(r)
        c["chosen_pass"] = r.get("pass_idx")
        c["pass_idx"] = last
        keep.append(c)
    return keep


def next_pow2(n):
    return 1 << (n - 1).bit_length()


def dtype_of(name):
    return DTYPES[name]
