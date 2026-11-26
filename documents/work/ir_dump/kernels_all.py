# -*- coding: utf-8 -*-
"""循环域连续访存标定 kernel 全集（由 guard_examples/loop_domain/kernels.py 生成，勿手改）。

函数命名（与 manifest.json 的 fn 字段对应）：
  lp_lempty   T 次迭代的纯循环控制基线（体只有整型累加，循环外 1-lane sink）
  lp_lsink    T 次迭代，每迭代 1-lane masked sink store（LIND 的差分对照）
  lp_lind     T 次迭代，每迭代 L 条 load（x+1 后 1-lane sink store）
  lp_sind     T 次迭代，每迭代 L 条全量 store（值来自 arange）
  lp_lsind    T 次迭代，每迭代 L 组 copy（load -> store）
  lp_lcarr    T 次迭代，acc = acc + load(x_i)，循环外 sink store acc（依赖链）
  lp_gstri_l  grid-stride 写法（VGSTRI 验证组：与 range(T) 做同 traffic 等价对照）
  lp_lind_rt / lp_sind_rt / lp_lsind_rt   运行时 trips 变体（do_not_specialize，
                同一编译换任意 T；T-sweep 主力 + VCONST 等价对）
  lp_p9spec   SIMT 静态循环：masked 1024 元素 load ×L 求和 + 依赖 masked store（P9 gate）

launch 约定（runner 用）：
  grid = (grid,)；simd 固定 num_warps=4/factor=1；simt 扫 factor×warps
  compile_mode = "simd" / "simt_only"（强制）或 "simd_simt"（auto 取预测）
"""

import triton
import triton.language as tl



@triton.jit
def lp_lempty(sink_ptr, T: tl.constexpr):
    pid = tl.program_id(0)
    total = 0
    for i in range(T):
        total += i  # 整型累加：最廉价的循环体，无访存
    if pid == 0:
        tl.store(sink_ptr, total.to(sink_ptr.dtype.element_ty))



@triton.jit
def lp_lsink(sink_ptr, n, T: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for i in range(T):
        offs = (pid * T + i) * BLOCK + tl.arange(0, BLOCK)
        v = (offs).to(sink_ptr.dtype.element_ty) + 1
        sm = tl.arange(0, BLOCK) < 1
        tl.store(sink_ptr + offs, v, mask=sm)



@triton.jit
def lp_lind(in_ptr, sink_ptr, n, T: tl.constexpr, BLOCK: tl.constexpr,
            MASKED: tl.constexpr, L: tl.constexpr):
    pid = tl.program_id(0)
    for i in range(T):
        for j in tl.static_range(L):
            offs = (pid * T * L + i * L + j) * BLOCK + tl.arange(0, BLOCK)
            if MASKED:
                m = offs < n
                x = tl.load(in_ptr + offs, mask=m)
            else:
                x = tl.load(in_ptr + offs)
            x = x + 1
            sm = tl.arange(0, BLOCK) < 1
            tl.store(sink_ptr + offs, x, mask=sm)



@triton.jit
def lp_sind(out_ptr, n, T: tl.constexpr, BLOCK: tl.constexpr,
            MASKED: tl.constexpr, L: tl.constexpr):
    pid = tl.program_id(0)
    for i in range(T):
        for j in tl.static_range(L):
            offs = (pid * T * L + i * L + j) * BLOCK + tl.arange(0, BLOCK)
            v = (offs).to(out_ptr.dtype.element_ty)
            if MASKED:
                m = offs < n
                tl.store(out_ptr + offs, v, mask=m)
            else:
                tl.store(out_ptr + offs, v)



@triton.jit
def lp_lsind(in_ptr, out_ptr, n, T: tl.constexpr, BLOCK: tl.constexpr,
             MASKED: tl.constexpr, L: tl.constexpr):
    pid = tl.program_id(0)
    for i in range(T):
        for j in tl.static_range(L):
            offs = (pid * T * L + i * L + j) * BLOCK + tl.arange(0, BLOCK)
            if MASKED:
                m = offs < n
                x = tl.load(in_ptr + offs, mask=m)
                tl.store(out_ptr + offs, x, mask=m)
            else:
                x = tl.load(in_ptr + offs)
                tl.store(out_ptr + offs, x)



@triton.jit
def lp_lcarr(in_ptr, sink_ptr, n, T: tl.constexpr, BLOCK: tl.constexpr,
             MASKED: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros([BLOCK], dtype=in_ptr.dtype.element_ty)
    for i in range(T):
        offs = (pid * T + i) * BLOCK + tl.arange(0, BLOCK)
        if MASKED:
            m = offs < n
            x = tl.load(in_ptr + offs, mask=m, other=0.0)
        else:
            x = tl.load(in_ptr + offs)
        acc = acc + x  # 跨迭代依赖：下一迭代的加法等待本迭代结果
    sm = tl.arange(0, BLOCK) < 1
    tl.store(sink_ptr + pid * BLOCK + tl.arange(0, BLOCK), acc, mask=sm)



@triton.jit
def lp_gstri_l(in_ptr, sink_ptr, num_tiles, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    acc = tl.zeros([BLOCK], dtype=in_ptr.dtype.element_ty)
    for t in range(pid, num_tiles, num_programs):
        offs = t * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(in_ptr + offs)
        acc = acc + x  # 消费并跨迭代携带，防 DCE；使各迭代产生真实依赖流
    sm = tl.arange(0, BLOCK) < 1
    tl.store(sink_ptr + pid * BLOCK + tl.arange(0, BLOCK), acc, mask=sm)



@triton.jit(do_not_specialize=["trips"])
def lp_lcarr_f(in_ptr, out_ptr, n, trips, BLOCK: tl.constexpr,
               MASKED: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros([BLOCK], dtype=in_ptr.dtype.element_ty)
    for i in range(trips):
        offs = (pid * trips + i) * BLOCK + tl.arange(0, BLOCK)
        if MASKED:
            m = offs < n
            x = tl.load(in_ptr + offs, mask=m, other=0.0)
        else:
            x = tl.load(in_ptr + offs)
        acc = acc + x  # 跨迭代依赖链
    # 全宽消费：acc 的所有 lane 都被 store（阻断死道消除，强制满宽 load）
    tl.store(out_ptr + pid * BLOCK + tl.arange(0, BLOCK), acc)



@triton.jit(do_not_specialize=["trips"])
def lp_lind_rt(in_ptr, sink_ptr, n, trips, BLOCK: tl.constexpr,
               MASKED: tl.constexpr, L: tl.constexpr):
    pid = tl.program_id(0)
    for i in range(trips):
        for j in tl.static_range(L):
            offs = (pid * trips * L + i * L + j) * BLOCK + tl.arange(0, BLOCK)
            if MASKED:
                m = offs < n
                x = tl.load(in_ptr + offs, mask=m)
            else:
                x = tl.load(in_ptr + offs)
            x = x + 1
            sm = tl.arange(0, BLOCK) < 1
            tl.store(sink_ptr + offs, x, mask=sm)



@triton.jit(do_not_specialize=["trips"])
def lp_sind_rt(out_ptr, n, trips, BLOCK: tl.constexpr,
               MASKED: tl.constexpr, L: tl.constexpr):
    pid = tl.program_id(0)
    for i in range(trips):
        for j in tl.static_range(L):
            offs = (pid * trips * L + i * L + j) * BLOCK + tl.arange(0, BLOCK)
            v = (offs).to(out_ptr.dtype.element_ty)
            if MASKED:
                m = offs < n
                tl.store(out_ptr + offs, v, mask=m)
            else:
                tl.store(out_ptr + offs, v)



@triton.jit(do_not_specialize=["trips"])
def lp_lsind_rt(in_ptr, out_ptr, n, trips, BLOCK: tl.constexpr,
                MASKED: tl.constexpr, L: tl.constexpr):
    pid = tl.program_id(0)
    for i in range(trips):
        for j in tl.static_range(L):
            offs = (pid * trips * L + i * L + j) * BLOCK + tl.arange(0, BLOCK)
            if MASKED:
                m = offs < n
                x = tl.load(in_ptr + offs, mask=m)
                tl.store(out_ptr + offs, x, mask=m)
            else:
                x = tl.load(in_ptr + offs)
                tl.store(out_ptr + offs, x)



@triton.jit(do_not_specialize=["trips"])
def lp_lsum_rt(in_ptr, sink_ptr, n, trips, BLOCK: tl.constexpr,
               MASKED: tl.constexpr, L: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.zeros((), dtype=tl.float32)
    for i in range(trips):
        for j in tl.static_range(L):
            offs = (pid * trips * L + i * L + j) * BLOCK + tl.arange(0, BLOCK)
            if MASKED:
                m = offs < n
                x = tl.load(in_ptr + offs, mask=m, other=0.0)
            else:
                x = tl.load(in_ptr + offs)
            total += tl.sum(x)  # 归约消费：所有 lane 都活，阻断死道消除
    vv = tl.zeros([BLOCK], dtype=sink_ptr.dtype.element_ty) + total.to(
        sink_ptr.dtype.element_ty)
    sm = tl.arange(0, BLOCK) < 1
    tl.store(sink_ptr + (pid * trips * L) * BLOCK + tl.arange(0, BLOCK),
             vv, mask=sm)



@triton.jit(do_not_specialize=["trips"])
def lp_lsum_ctrl(sink_ptr, n, trips, BLOCK: tl.constexpr,
                 L: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.zeros((), dtype=tl.float32)
    for i in range(trips):
        for j in tl.static_range(L):
            offs = (pid * trips * L + i * L + j) * BLOCK + tl.arange(0, BLOCK)
            v = (offs).to(tl.float32)
            total += tl.sum(v)  # 与 lp_lsum_rt 相同的归约/控制，无 load
    vv = tl.zeros([BLOCK], dtype=sink_ptr.dtype.element_ty) + total.to(
        sink_ptr.dtype.element_ty)
    sm = tl.arange(0, BLOCK) < 1
    tl.store(sink_ptr + (pid * trips * L) * BLOCK + tl.arange(0, BLOCK),
             vv, mask=sm)



@triton.jit
def lp_p9spec(in_ptr, out_ptr, n, T: tl.constexpr, L: tl.constexpr,
              BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for i in range(T):
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for j in tl.static_range(L):
            offs = (pid * T * L + i * L + j) * BLOCK + tl.arange(0, BLOCK)
            m = offs < n
            x = tl.load(in_ptr + offs, mask=m, other=0.0)
            acc = acc + x
        om = offs < n  # 依赖本轮最后一条 load 的地址掩码语义（P9 要求 store 依赖 loads）
        tl.store(out_ptr + (pid * T + i) * BLOCK + tl.arange(0, BLOCK), acc,
                 mask=om)
