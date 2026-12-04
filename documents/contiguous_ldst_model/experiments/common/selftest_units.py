"""ldst_common 的无设备自测（只用标准库 + 假的 torch / triton / torch_npu）。

目的：不碰 NPU 就检查测量模块自己的算术和控制流——
  * 单位换算：simt 的 rate 是 tick/us，ticks / rate 得到 us，结果行必须是 ns；
  * 逐 vec rate、标频得到的 rate、窗口 / profiler 比值；
  * 命中编译缓存（没有新的编译记录）时，编译标志与私栈 / 寄存器数是否沿用；
  * simd 行 ticks 即 ns；结果行字段是否齐全；
  * CLOCK64 的读数可以是负数（高位因核而异、符号位为 1 的核）：这样的行必须照常算窗口，
    不能被当成"没写 TIME"；
  * 计时窗口的内容检查：从 TTIR 里读出两个 barrier 之间的操作，认出落在窗口里的归约
    （用三段真实编译输出的结构做样例）。
它**不**验证任何 Triton 语义或硬件行为。

做法：注入一个已知的时钟模型（每个程序的窗口 = 轮数 × NS_ROUND + p × 0.5 纳秒，
CLOCK64 走速 = RATE_TPUS tick/us，profiler Duration = 最慢程序的窗口 + OVERHEAD_US），
假的 kernel 按这个模型填 TIME，假的 profiler 按它写 kernel_details.csv，
然后核对 ldst_common 算出来的数。

用法（本机即可，任何 Python 3.8+）：
    python common/selftest_units.py
全部通过打印 ALL PASSED 并返回 0；任何一项不过抛 AssertionError。
"""
import contextlib
import csv
import sys
import types
from pathlib import Path

RATE_TPUS = 1600.0        # 注入的 CLOCK64 走速：tick / us（即每纳秒 1.6 tick）
NS_ROUND = 40.0           # 注入的模型：每轮 40 ns
NS_PER_PID = 0.5          # 注入的模型：第 p 个程序比第 0 个多 p × 0.5 ns（让 ppmax ≠ pmed）
OVERHEAD_US = 1.0         # 注入的模型：profiler Duration 比最慢程序的窗口多出的固定开销
T0_BASE = 1000            # 注入的 t0 基值
# "负数核"的读数基值：取自 2026-11-27 在 37 上的真实读数。偶数程序用一个正的大数、
# 奇数程序用一个负的大数，同一个程序两次读数的高位相同。NEG_CLOCK[0] 为 True 时启用。
NEG_BASES = (9092762009522119077, -4647925916509214927)
NEG_CLOCK = [False]

# 三段 TTIR：2026-11-27 在 37 上用 simd 模式编译 4KB 的 store 得到，去掉了 loc 信息、
# 只留窗口前后的结构。旧骨架是 t0 = clk() + anchor(v)：浮点 dtype 下归约落在窗口里，
# 整数 dtype 下被折叠掉；新骨架是 t0 = clk()。
TTIR_OLD_ANCHOR_FP32 = """module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @st_anchor_v(%D: !tt.ptr<f32>, %TIME: !tt.ptr<i64>) {
    %t0 = arith.constant -1.000000e+30 : f32
    %v_4 = arith.sitofp %v_3 : tensor<1024xi32> to tensor<1024xf32>
    gpu.barrier
    %t0_5 = tt.elementwise_inline_asm "MOV $0, SYS_CNT" {constraints = "=l,~{memory}", packed_element = 1 : i32, pure = false} -> i64
    %s = "tt.reduce"(%v_4) <{axis = 0 : i32}> ({
    ^bb0(%s_9: f32, %s_10: f32):
      %s_11 = arith.maxnumf %s_9, %s_10 : f32
      tt.reduce.return %s_11 : f32
    }) : (tensor<1024xf32>) -> f32
    %t0_6 = arith.cmpf oeq, %s, %t0 : f32
    %t0_7 = arith.extui %t0_6 : i1 to i64
    %t0_8 = arith.addi %t0_5, %t0_7 : i64
    %0 = tt.splat %D : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %1 = tt.addptr %0, %offs_2 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    tt.store %1, %v_4 : tensor<1024x!tt.ptr<f32>>
    gpu.barrier
    %t1 = tt.elementwise_inline_asm "MOV $0, SYS_CNT" {constraints = "=l,~{memory}", packed_element = 1 : i32, pure = false} -> i64
    tt.store %3, %t0_8 : !tt.ptr<i64>
    tt.return
  }
}
"""
TTIR_OLD_ANCHOR_INT8 = """module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @st_anchor_v(%D: !tt.ptr<i8>, %TIME: !tt.ptr<i64>) {
    %v_4 = arith.trunci %v_3 : tensor<4096xi32> to tensor<4096xi8>
    gpu.barrier
    %t0 = tt.elementwise_inline_asm "MOV $0, SYS_CNT" {constraints = "=l,~{memory}", packed_element = 1 : i32, pure = false} -> i64
    %0 = tt.splat %D : !tt.ptr<i8> -> tensor<4096x!tt.ptr<i8>>
    %1 = tt.addptr %0, %offs_2 : tensor<4096x!tt.ptr<i8>>, tensor<4096xi32>
    tt.store %1, %v_4 : tensor<4096x!tt.ptr<i8>>
    gpu.barrier
    %t1 = tt.elementwise_inline_asm "MOV $0, SYS_CNT" {constraints = "=l,~{memory}", packed_element = 1 : i32, pure = false} -> i64
    tt.store %3, %t0 : !tt.ptr<i64>
    tt.return
  }
}
"""
TTIR_NEW_STORE = TTIR_OLD_ANCHOR_INT8.replace("tensor<4096xi8>", "tensor<1024xf32>").replace(
    "!tt.ptr<i8>", "!tt.ptr<f32>").replace("arith.trunci %v_3 : tensor<1024xi32> to tensor<1024xf32>",
                                           "arith.sitofp %v_3 : tensor<1024xi32> to tensor<1024xf32>")
# 现在的骨架：读完 t0 立刻存进 TIME，窗口里第一条访存就是它；然后才是被测的 load。
TTIR_FIXED_STORE = """module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @fixed(%X: !tt.ptr<f32>, %OUT: !tt.ptr<f32>, %TIME: !tt.ptr<i64>) {
    %c16_i32 = arith.constant 16 : i32
    %offs_2 = arith.addi %offs_1, %offs_0 : tensor<1024xi32>
    gpu.barrier
    %t0 = tt.elementwise_inline_asm "MOV $0, SYS_CNT" {constraints = "=l,~{memory}", packed_element = 1 : i32, pure = false} -> i64
    %2 = arith.muli %pid, %c16_i32 : i32
    %3 = tt.addptr %TIME, %2 : !tt.ptr<i64>, i32
    tt.store %3, %t0 : !tt.ptr<i64> loc(#loc24)
    %0 = tt.splat %X : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %1 = tt.addptr %0, %offs_2 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %x = tt.load %1 : tensor<1024x!tt.ptr<f32>>
    gpu.barrier
    %t1 = tt.elementwise_inline_asm "MOV $0, SYS_CNT" {constraints = "=l,~{memory}", packed_element = 1 : i32, pure = false} -> i64
    tt.store %OUT, %x : tensor<1024x!tt.ptr<f32>>
    tt.return
  }
}
"""

LAUNCHES = []             # 本次进程里所有的 launch：(kernel 名, 最慢程序的窗口 ns)
_LAST_TRACE = [""]
_COMPILED = set()         # 已经"编译"过的 key，用来模拟命中缓存


# --------------------------------------------------------------------------
# 假的 torch
# --------------------------------------------------------------------------
class DType:
    def __init__(self, name, size, floating):
        self.name, self.size, self.is_floating_point = name, size, floating

    def __str__(self):
        return "torch." + self.name

    __repr__ = __str__


class T:
    """假张量。大张量（数据池）不真的存数据，只有带 values 的小张量（TIME）能 tolist。"""

    def __init__(self, length, dtype, values=None):
        self.length, self.dtype, self.values = length, dtype, values

    def fill_(self, v):
        if self.values is not None or self.length <= 1 << 20:
            self.values = [v] * self.length
        return self

    def cpu(self):
        return self

    def tolist(self):
        assert self.values is not None and self.length <= 1 << 20, "不应读取大张量的内容"
        return list(self.values)

    def numel(self):
        return self.length

    def element_size(self):
        return self.dtype.size

    def __getitem__(self, sl):
        if isinstance(sl, slice):
            return T((sl.stop or self.length) - (sl.start or 0), self.dtype)
        return self

    def uniform_(self, a, b):
        return self

    def random_(self, a, b):
        return self


def _make_torch():
    torch = types.ModuleType("torch")
    torch.dtype = DType
    for name, size, fl in (("int8", 1, False), ("float16", 2, True), ("bfloat16", 2, True),
                           ("float32", 4, True), ("int32", 4, False), ("int64", 8, False)):
        setattr(torch, name, DType(name, size, fl))
    torch.tensor = lambda data=(), dtype=None: T(len(data), dtype)
    _len = lambda shape: shape[0] if isinstance(shape, (tuple, list)) else shape
    torch.empty = lambda shape, dtype=None, device=None: T(_len(shape), dtype)
    torch.full = lambda shape, v, dtype=None, device=None: T(_len(shape), dtype, [v] * _len(shape))
    torch.is_tensor = lambda a: isinstance(a, T)
    npu = types.ModuleType("torch.npu")
    npu.set_device = lambda device: None
    npu.synchronize = lambda: None
    torch.npu = npu
    return torch


def _make_torch_npu():
    torch_npu = types.ModuleType("torch_npu")
    torch_npu.npu = types.ModuleType("torch.npu")
    torch_npu.npu.set_device = lambda device: None
    torch_npu.npu.synchronize = lambda: None
    prof = types.ModuleType("torch_npu.profiler")

    class ProfilerActivity:
        NPU = "NPU"

    prof.ProfilerActivity = ProfilerActivity

    def tensorboard_trace_handler(path):
        _LAST_TRACE[0] = path
        return None

    @contextlib.contextmanager
    def profile(activities=None, on_trace_ready=None):
        n0 = len(LAUNCHES)
        yield
        d = Path(_LAST_TRACE[0]) / "x"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "kernel_details.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["Name", "Duration(us)"])
            for name, ns in LAUNCHES[n0:]:
                w.writerow([name, "%.6f" % (ns / 1000.0 + OVERHEAD_US)])

    prof.profile = profile
    prof.tensorboard_trace_handler = tensorboard_trace_handler
    torch_npu.profiler = prof
    torch_npu.__path__ = []            # 让 "import torch_npu.profiler" 能找到子模块
    return torch_npu, prof


# --------------------------------------------------------------------------
# 假的 triton：kernel 不执行函数体，只按注入的时钟模型填 TIME
# --------------------------------------------------------------------------
H = [None]        # 稍后放入 ldst_common


def _model_ns(name, p, rounds):
    return NS_ROUND * rounds + p * NS_PER_PID


def _ticks_of(ns):
    return int(round(ns * RATE_TPUS / 1000.0))


def _back_ns(name, p, rounds):
    """注入的窗口折算成整数 tick、再按走速除回来得到的 ns（带 <1 ns 的量化误差）。"""
    return _ticks_of(_model_ns(name, p, rounds)) * 1000.0 / RATE_TPUS


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2.0


def _launch(name, grid, args, kw):
    tb = next(a for a in args if isinstance(a, T) and a.dtype.size == 8
              and a.length == H[0].TIME_SLOTS * grid and not a.dtype.is_floating_point)
    # rate_* kernel 的参数里有一个运行时标量 rounds（load 在第 4 个、store 在第 3 个位置）
    rounds = 1
    if name.startswith("rate_"):
        rounds = next(a for a in args if isinstance(a, int) and not isinstance(a, bool))
    if "nowrite" in name:
        return None                  # 模拟"kernel 没写 TIME"：TIME 里留着填充的哨兵值
    # 每个程序 16 个槽，只用前两个，其余一直是哨兵：read_time 只能用到的槽来判断"写没写"
    vals = [H[0].TIME_UNWRITTEN] * (H[0].TIME_SLOTS * grid)
    # simt 下 CLOCK64 每纳秒走 RATE_TPUS/1000 个 tick；simd 下 SYS_CNT 固定 1 GHz，1 tick 就是 1 ns
    tick_per_ns = RATE_TPUS / 1000.0 if kw.get("compile_mode") == "simt_only" else 1.0
    for p in range(grid):
        ticks = int(round(_model_ns(name, p, rounds) * tick_per_ns))
        base = (NEG_BASES[p % 2] if NEG_CLOCK[0] else T0_BASE) + p
        vals[H[0].TIME_SLOTS * p] = base
        vals[H[0].TIME_SLOTS * p + 1] = base + ticks
    tb.values = vals
    LAUNCHES.append((name, _model_ns(name, grid - 1, rounds)))
    _note_compile(name, kw, len(args))


def _note_compile(name, kw, nargs):
    """模拟编译：同一个 (kernel, 启动参数, 参数个数) 只编译一次，并留下一条编译记录。"""
    key = (name, repr(sorted(kw.items())), nargs)
    if key not in _COMPILED:
        _COMPILED.add(key)
        simt = kw.get("compile_mode") == "simt_only"
        H[0]._STATE["compiles"].append(dict(
            tag=H[0]._STATE["tag"], cmd="bishengir-compile kernel.ttir.mlir" + (" --pure-simt" if simt else ""),
            pure_simt=simt, patched=(2 if simt else 0), auto_blockify_loop=simt,
            super_block_factor=(str(kw["superblock_factor"]) if kw.get("superblock_factor", 1) > 1 else ""),
            stdout=("[BISHENG] SIMT VF Function properties for f: Stack size: %d bytes, Used register number: 20"
                    % (8 if name == "s00_spill" else 0)) if simt else "",
            stderr="", rc=0))


class FakeJitFn:
    def __init__(self, fn):
        self.fn = fn
        self.__name__ = fn.__name__

    def warmup(self, *a, **k):
        _note_compile(self.__name__, k, len(a))     # dry-run：只"编译"，不 launch
        return None

    def __getitem__(self, grid):
        g = grid[0] if isinstance(grid, (tuple, list)) else grid
        return lambda *args, **kw: _launch(self.__name__, g, args, kw)


def _make_triton():
    triton = types.ModuleType("triton")

    def jit(*a, **k):
        if a and callable(a[0]) and not k:
            return FakeJitFn(a[0])
        return lambda f: FakeJitFn(f)

    triton.jit = jit
    tl = types.ModuleType("triton.language")
    tl.constexpr = type("constexpr", (), {})
    triton.language = tl
    return triton


def install_fakes():
    torch = _make_torch()
    sys.modules["torch"] = torch
    triton = _make_triton()
    sys.modules["triton"] = triton
    sys.modules["triton.language"] = triton.language
    torch_npu, prof = _make_torch_npu()
    sys.modules["torch_npu"] = torch_npu
    sys.modules["torch_npu.profiler"] = prof
    return torch, triton


# --------------------------------------------------------------------------
# 测试
# --------------------------------------------------------------------------
def close(a, b, rel=1e-3, what=""):
    assert abs(a - b) <= rel * max(abs(b), 1e-9), "%s: got %r, expected %r" % (what, a, b)


def main():
    torch, triton = install_fakes()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ldst_common as H
    globals()["H"][0] = H
    tl = triton.language

    @triton.jit
    def s00_load(X, OUT, TIME, BLOCK: tl.constexpr):
        pass

    @triton.jit
    def s00_store(D, TIME, BLOCK: tl.constexpr):
        pass

    @triton.jit
    def s00_spill(D, TIME, BLOCK: tl.constexpr):
        pass

    ctx = H.setup(device=0)
    assert ctx["dry_run"] is False
    g = 4

    # ---- 1. 标频：rate 的数值、单位，窗口 / profiler 比值 ----
    for op in ("load", "store"):
        r = H.calibrate_rate(op, g, num_warps=4, pairs=4)
        close(r["rate_med"], RATE_TPUS, 1e-6, "rate_med (" + op + ")")
        close(min(r["rate"]), RATE_TPUS, 1e-6, "rate_min")
        # R128 窗口：各程序窗口的中位数（p = 1、2 的平均）
        exp_win = _median([_back_ns(op, p, 128) for p in range(g)])
        close(r["win_R_ns_med"], exp_win, 1e-9, "win_R_ns_med")
        exp_prof_us = _model_ns(op, g - 1, 128) / 1000.0 + OVERHEAD_US
        close(r["prof_R_us"], exp_prof_us, 1e-6, "prof_R_us")
        close(r["win_over_prof"], exp_win / (exp_prof_us * 1000.0), 1e-6, "win_over_prof")
        # 比值只取决于注入的固定开销：窗口 / (窗口 + OVERHEAD_US)；这里只 sanity 一下量级
        assert 0.5 < r["win_over_prof"] < 1.0, r["win_over_prof"]
    rate = H.calibrate_rate("load", g, num_warps=4, pairs=4)
    exp_win_load = _median([_back_ns("load", p, 128) for p in range(g)])

    # ---- 2. simt 行：ticks / rate 必须得到纳秒；逐 vec rate 换算 ----
    run = H.Runner("simt", g, num_warps=4, n_launch=5, warmup=2, exp="t")
    mk_load = lambda tb, sl: (sl.get(g * 8, torch.float32), sl.get(g * 8, torch.float32), tb)
    r1 = run.run(s00_load, mk_load, "load", constexpr={"BLOCK": 8}, rate=rate, op="load")
    assert r1["status"] == "ok", r1
    exp_pp = _back_ns("s00_load", g - 1, 1)
    exp_pmed = _median([_back_ns("s00_load", p, 1) for p in range(g)])
    close(r1["ppmax_ns"], exp_pp, 1e-9, "simt ppmax_ns")
    close(r1["pmed_ns"], exp_pmed, 1e-9, "simt pmed_ns")
    assert abs(r1["ppmax_ns"] - exp_pp) < 1.0, r1["ppmax_ns"]       # 单位错了会差 1000 倍
    close(r1["ppmax_ns_rate_med"], exp_pp, 1e-9, "ppmax_ns_rate_med")
    assert r1["pure_simt"] and r1["clock_patched"] == 2 and r1["auto_blockify_loop"], r1
    assert r1["stack_bytes"] == 0 and r1["used_regs"] == 20, r1
    assert r1["ppmax_ticks"] == int(round(exp_pp * RATE_TPUS / 1000.0))
    assert len(r1["ns_per_program"]) == g and len(r1["ppmax_ticks_per_launch"]) == 5

    # ---- 3. 同一个 kernel 再跑一次（命中缓存，没有新的编译记录）：标志沿用 ----
    n_comp = len(H._STATE["compiles"])
    r2 = run.run(s00_load, mk_load, "load_again", constexpr={"BLOCK": 8}, rate=rate, op="load")
    assert len(H._STATE["compiles"]) == n_comp, "第二次不应该产生编译记录"
    assert r2["pure_simt"] and r2["clock_patched"] == 2 and r2["auto_blockify_loop"], r2
    assert r2["stack_bytes"] == 0 and r2["used_regs"] == 20, r2
    close(r2["ppmax_ns"], exp_pp, 1e-9, "simt ppmax_ns (cache hit)")

    # ---- 4. simd 行：ticks 就是 ns；不应被补丁 ----
    rs = H.Runner("simd", g, n_launch=5, warmup=2, exp="t")
    mk_store = lambda tb, sl: (sl.get(g * 8, torch.float32), tb)
    r3 = rs.run(s00_store, mk_store, "store", constexpr={"BLOCK": 8}, op="store")
    assert r3["status"] == "ok", r3
    assert not r3["pure_simt"] and r3["clock_patched"] == 0 and r3["stack_bytes"] is None, r3
    assert r3["ppmax_ns"] == r3["ppmax_ticks"] == int(round(_model_ns("s00_store", g - 1, 1))), r3   # 42 ns
    assert r3["rate_med"] is None, r3

    # ---- 5. 私栈 > 0 的行：stack_bytes 原样进结果行 ----
    r4 = run.run(s00_spill, mk_store, "spill", constexpr={"BLOCK": 8}, rate=rate, op="store")
    assert r4["stack_bytes"] == 8 and r4["used_regs"] == 20 and r4["status"] == "ok", r4

    # ---- 6. kernel 没写 TIME：记成 error 行并继续 ----
    @triton.jit
    def s00_nowrite(X, OUT, TIME, BLOCK: tl.constexpr):
        pass

    r5 = run.run(s00_nowrite, mk_load, "bad", constexpr={"BLOCK": 8}, rate=rate)
    assert r5["status"] == "error" and "TIME" in r5["error"], r5

    # ---- 7. grid 与 rate 的逐 vec 个数对不上：回落到 rate_med ----
    r6 = H.Runner("simt", 2, num_warps=4, n_launch=3, warmup=1, exp="t").run(
        s00_load, lambda tb, sl: (sl.get(16, torch.float32), sl.get(16, torch.float32), tb),
        "g2", constexpr={"BLOCK": 8}, rate=rate)
    close(r6["ppmax_ns"], _back_ns("s00_load", 1, 1), 1e-9, "simt ppmax_ns (rate_med fallback)")

    # ---- 8. dry-run：不启动、不标频，只报告编译标志 ----
    H._STATE["dry_run"] = True
    H._STATE["out_dir"] = None
    r7 = run.run(s00_load, mk_load, "dry", constexpr={"BLOCK": 16}, rate=None)
    assert r7["status"] == "compiled" and r7["pure_simt"] and r7["clock_patched"] == 2, r7
    H._STATE["dry_run"] = False

    # ---- 9. 异常链的根因 ----
    try:
        try:
            raise ValueError("inner reason")
        except ValueError as e:
            raise RuntimeError("outer") from e
    except RuntimeError as e:
        assert "inner reason" in H.err_text(e), H.err_text(e)

    # ---- 10. 读数是负数的核（CLOCK64 高位带符号位）：行必须照常成功，数值与正数时相同 ----
    NEG_CLOCK[0] = True
    try:
        r8 = run.run(s00_load, mk_load, "negclock", constexpr={"BLOCK": 8}, rate=rate, op="load")
        assert r8["status"] == "ok", r8           # 曾在这里误报 "kernel did not write every TIME slot"
        close(r8["ppmax_ns"], exp_pp, 1e-9, "simt ppmax_ns (negative clock readings)")
        close(r8["pmed_ns"], exp_pmed, 1e-9, "simt pmed_ns (negative clock readings)")
        r9 = H.calibrate_rate("load", g, num_warps=4, pairs=4)
        close(r9["rate_med"], RATE_TPUS, 1e-6, "rate_med (negative clock readings)")
        prof_load_us = _model_ns("load", g - 1, 128) / 1000.0 + OVERHEAD_US
        close(r9["win_over_prof"], exp_win_load / (prof_load_us * 1000.0), 1e-6,
              "win_over_prof (negative clock readings)")
    finally:
        NEG_CLOCK[0] = False

    # ---- 10b. 标频的两道校验：窗口/profiler 不在带内、rate 低于下限，都要重标；三次仍不过则报错 ----
    saved = (RATE_TPUS, OVERHEAD_US)
    try:
        globals()["RATE_TPUS"] = 300.0                 # 深闲低频态：rate 只有 300 tick/us
        try:
            H.calibrate_rate("load", g, num_warps=4, pairs=2)
            raise AssertionError("低频态的标频应当报错")
        except RuntimeError as e:
            assert "rate calibration suspect" in str(e), e
        globals()["RATE_TPUS"] = saved[0]
        globals()["OVERHEAD_US"] = 100.0               # 固定开销太大：窗口/profiler 掉到带外
        try:
            H.calibrate_rate("load", g, num_warps=4, pairs=2)
            raise AssertionError("窗口/profiler 不在带内时应当报错")
        except RuntimeError as e:
            assert "rate calibration suspect" in str(e), e
    finally:
        globals()["RATE_TPUS"], globals()["OVERHEAD_US"] = saved
    r_ok = H.calibrate_rate("load", g, num_warps=4, pairs=2)      # 恢复之后正常，第 1 次就在带内
    assert r_ok["attempts"] == 1 and abs(r_ok["rate_med"] - RATE_TPUS) < 1e-6

    # ---- 11. 哨兵只能按"等于"判断：-1 是合法读数，不再表示没写 ----
    assert H.unwritten_slots([H.TIME_UNWRITTEN, NEG_BASES[1], 0, -1]) == [0]
    assert H.unwritten_slots([-1, -2, NEG_BASES[1]]) == []

    # ---- 12. 计时窗口的内容：从 TTIR 里读出两个 barrier 之间的操作，认出落在窗口里的归约 ----
    # 三段 TTIR 取自 2026-11-27 在 37 上的真实编译输出（去掉 loc），只保留结构。
    ttir_old_fp32 = TTIR_OLD_ANCHOR_FP32
    ttir_old_int8 = TTIR_OLD_ANCHOR_INT8
    ttir_new = TTIR_NEW_STORE
    ops, _ = H.window_ops(ttir_old_fp32)
    assert ops == ["tt.elementwise_inline_asm", "tt.reduce", "arith.maxnumf", "tt.reduce.return",
                   "arith.cmpf", "arith.extui", "arith.addi", "tt.splat", "tt.addptr", "tt.store"], ops
    assert "anchor" in H.window_problem(ttir_old_fp32), "旧的 store 骨架（浮点）应当被认出窗口里有归约"
    ops, _ = H.window_ops(ttir_old_int8)
    assert ops == ["tt.elementwise_inline_asm", "tt.splat", "tt.addptr", "tt.store"], ops
    # 整数 dtype 下 anchor 的归约被折叠，窗口里没有归约；但 t0 是在窗口之后才存的，
    # 应当报"t0 没有立刻存"，而不是报归约
    p_int8 = H.window_problem(ttir_old_int8)
    assert "存 t0" in p_int8 and "anchor" not in p_int8, p_int8
    ops, _ = H.window_ops(ttir_new)
    assert ops == ["tt.elementwise_inline_asm", "tt.splat", "tt.addptr", "tt.store"], ops
    # t0 和 t1 一起在窗口之后才存：simt 下 t0 会被编译器下沉，现在要求读完立刻存
    assert "存 t0" in H.window_problem(ttir_new), H.window_problem(ttir_new)
    # 读完 t0 立刻存：窗口里第一条访存是存 t0 的 store（标量 int64 指针）。结构同样取自真实 TTIR。
    ttir_fixed = TTIR_FIXED_STORE
    ops, _ = H.window_ops(ttir_fixed)
    assert ops == ["tt.elementwise_inline_asm", "arith.muli", "tt.addptr", "tt.store", "tt.splat", "tt.load"], ops
    assert H.window_problem(ttir_fixed) == "", H.window_problem(ttir_fixed)
    # 数据本身是 int64 时，数据 store 的类型是 tensor<Nx!tt.ptr<i64>>，不能被当成存 t0 的那一条
    ttir_i64_bad = ttir_fixed.replace("tt.store %3, %t0 : !tt.ptr<i64> loc(#loc24)\n", "").replace(
        "tensor<1024xf32>", "tensor<1024xi64>").replace("!tt.ptr<f32>", "!tt.ptr<i64>").replace(
        "tt.load %1 : tensor<1024x!tt.ptr<i64>>", "tt.store %1, %v : tensor<1024x!tt.ptr<i64>>")
    assert "存 t0" in H.window_problem(ttir_i64_bad), H.window_problem(ttir_i64_bad)
    assert H.window_ops("gpu.barrier\ntt.return") == (None, "")

    # ---- 13. best_rows：每个格子取各遍里最小的那一遍，标成最后一遍；第 0 遍和失败的行原样保留 ----
    mk = lambda tag, p, ns, st="ok": dict(tag=tag, pass_idx=p, ppmax_ns=ns, status=st)
    rows4 = [mk("a", 0, 100.0), mk("a", 1, 500.0), mk("a", 2, 300.0), mk("a", 3, 400.0),      # 第 1 遍被干扰
             mk("b", 0, 90.0), mk("b", 1, 95.0), mk("b", 2, 80.0), mk("b", 3, "x", "error")]  # 最后一遍失败
    pick = lambda out, tag: [r for r in out if r["tag"] == tag and r["pass_idx"] == 3 and r["status"] == "ok"]
    out = H.best_rows(rows4, 4)                                   # 默认：各遍的中位
    a, b = pick(out, "a"), pick(out, "b")
    assert len(a) == 1 and a[0]["ppmax_ns"] == 400.0 and a[0]["chosen_pass"] == 3, out     # 300 / 400 / 500 → 400
    assert len(b) == 1 and b[0]["ppmax_ns"] == 80.0 and b[0]["chosen_pass"] == 2, out       # 两个候选：取偏小的中位
    assert [r["pass_idx"] for r in out if r["tag"] == "a" and r["pass_idx"] == 0] == [0]        # 第 0 遍保留
    assert [r["status"] for r in out if r["tag"] == "b" and r.get("pass_idx") == 3 and "chosen_pass" not in r] == ["error"]
    out_min = H.best_rows(rows4, 4, how="min")                    # 取最小：对双相的格子会偏快
    a = pick(out_min, "a")
    assert len(a) == 1 and a[0]["ppmax_ns"] == 300.0 and a[0]["chosen_pass"] == 2, out_min
    out2 = H.best_rows([mk("a", 0, 100.0), mk("a", 1, 500.0)], 2)                              # 一遍可选用 = 只用最后一遍
    assert [r["ppmax_ns"] for r in out2 if r["tag"] == "a" and r["pass_idx"] == 1] == [500.0]
    # tag 里不含 k 的实验（S7）：不同的 k 是不同的格子，不能并成一个
    ks = [dict(tag="t", k=k, pass_idx=p, ppmax_ns=10.0 * k + p, status="ok") for k in (1, 4, 16) for p in (0, 1, 2, 3)]
    outk = H.best_rows(ks, 4)
    got = sorted((r["k"], r["ppmax_ns"]) for r in outk if r["pass_idx"] == 3 and "chosen_pass" in r)
    assert got == [(1, 12.0), (4, 42.0), (16, 162.0)], got                  # 每个格子取 p1 / p2 的偏小中位 = p2

    print("ALL PASSED", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
