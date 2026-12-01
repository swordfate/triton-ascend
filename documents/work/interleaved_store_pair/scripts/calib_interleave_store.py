import json
import statistics
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def _clock():
    return tl.inline_asm_elementwise(
        asm="MOV $0, SYS_CNT",
        constraints="=l,~{memory}",
        args=[],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def probe_interleave_window(
    in1_ptr, in2_ptr, out_ptr, tick_ptr,
    R: tl.constexpr, C: tl.constexpr, W: tl.constexpr,
    MODE: tl.constexpr,
):
    """
    MODE 0: plain contiguous store of [R, 2*C] (same total bytes as paired even+odd)
    MODE 1: paired even+odd stride-2 stores of [R, C] + [R, C] -> InterleaveStatusOptimization
    MODE 2: isolated even stride-2 store of [R, C] -> StridedShort scatter
    """
    pid = tl.program_id(0)
    r = tl.arange(0, R)
    c = tl.arange(0, C)
    base_out = out_ptr + pid * R * W

    if MODE == 0:
        c2 = tl.arange(0, 2 * C)
        v = tl.load(in1_ptr + pid * R * W + r[:, None] * W + c2[None, :])
        v = v + 1.0
        tl.debug_barrier()
        t0 = _clock()
        tl.store(base_out + r[:, None] * W + c2[None, :], v)
        tl.debug_barrier()
        t1 = _clock()
    elif MODE == 1:
        v1 = tl.load(in1_ptr + pid * R * C + r[:, None] * C + c[None, :]) + 1.0
        v2 = tl.load(in2_ptr + pid * R * C + r[:, None] * C + c[None, :]) + 2.0
        tl.debug_barrier()
        t0 = _clock()
        tl.store(base_out + r[:, None] * W + c[None, :] * 2, v1)
        tl.store(base_out + r[:, None] * W + c[None, :] * 2 + 1, v2)
        tl.debug_barrier()
        t1 = _clock()
    else:
        v1 = tl.load(in1_ptr + pid * R * C + r[:, None] * C + c[None, :]) + 1.0
        tl.debug_barrier()
        t0 = _clock()
        tl.store(base_out + r[:, None] * W + c[None, :] * 2, v1)
        tl.debug_barrier()
        t1 = _clock()

    tl.store(tick_ptr + pid * 2, t0)
    tl.store(tick_ptr + pid * 2 + 1, t1)


@triton.jit
def probe_interleave_multiwave(
    in1_ptr, in2_ptr, out_ptr,
    R: tl.constexpr, C: tl.constexpr, W: tl.constexpr,
    MODE: tl.constexpr,
):
    """Whole-kernel multi-wave AutoBlockify comparison (no debug_barrier)."""
    pid = tl.program_id(0)
    r = tl.arange(0, R)
    c = tl.arange(0, C)
    base_out = out_ptr + pid * R * W
    if MODE == 0:
        c2 = tl.arange(0, 2 * C)
        v = tl.load(in1_ptr + pid * R * W + r[:, None] * W + c2[None, :]) + 1.0
        tl.store(base_out + r[:, None] * W + c2[None, :], v)
    elif MODE == 1:
        v1 = tl.load(in1_ptr + pid * R * C + r[:, None] * C + c[None, :]) + 1.0
        v2 = tl.load(in2_ptr + pid * R * C + r[:, None] * C + c[None, :]) + 2.0
        tl.store(base_out + r[:, None] * W + c[None, :] * 2, v1)
        tl.store(base_out + r[:, None] * W + c[None, :] * 2 + 1, v2)
    else:
        v1 = tl.load(in1_ptr + pid * R * C + r[:, None] * C + c[None, :]) + 1.0
        tl.store(base_out + r[:, None] * W + c[None, :] * 2, v1)


def measure_window_ns(dtype, R, C, grid, mode, repeats=15):
    W = 2 * C
    in1 = torch.randn(grid, R, W, dtype=dtype, device="npu")
    in2 = torch.randn(grid, R, C, dtype=dtype, device="npu")
    out = torch.empty(grid, R, W, dtype=dtype, device="npu")
    ticks = torch.zeros(grid * 2, dtype=torch.int64, device="npu")

    compiled = probe_interleave_window[(grid,)](
        in1, in2, out, ticks, R=R, C=C, W=W, MODE=mode,
        num_warps=4, num_stages=2, compile_mode="simd",
    )
    torch.npu.synchronize()
    ttad = compiled.asm.get("ttadapter", "")
    ins_cnt = ttad.count("tensor.insert_slice")

    for _ in range(5):
        probe_interleave_window[(grid,)](
            in1, in2, out, ticks, R=R, C=C, W=W, MODE=mode,
            num_warps=4, num_stages=2, compile_mode="simd",
        )
    torch.npu.synchronize()

    spans = []
    for _ in range(repeats):
        probe_interleave_window[(grid,)](
            in1, in2, out, ticks, R=R, C=C, W=W, MODE=mode,
            num_warps=4, num_stages=2, compile_mode="simd",
        )
        torch.npu.synchronize()
        t = ticks.cpu().view(grid, 2)
        if grid == 1:
            spans.append(float((t[0, 1] - t[0, 0]).item()))
        else:
            spans.append(float((t[:, 1].max() - t[:, 0].min()).item()))
    return statistics.median(spans), ins_cnt


def measure_multiwave_us(dtype, R, C, grid, mode, repeats=25):
    W = 2 * C
    in1 = torch.randn(grid, R, W, dtype=dtype, device="npu")
    in2 = torch.randn(grid, R, C, dtype=dtype, device="npu")
    out = torch.empty(grid, R, W, dtype=dtype, device="npu")

    compiled = probe_interleave_multiwave[(grid,)](
        in1, in2, out, R=R, C=C, W=W, MODE=mode,
        num_warps=4, num_stages=2, compile_mode="simd",
    )
    torch.npu.synchronize()
    ins_cnt = compiled.asm.get("ttadapter", "").count("tensor.insert_slice")

    for _ in range(5):
        probe_interleave_multiwave[(grid,)](
            in1, in2, out, R=R, C=C, W=W, MODE=mode,
            num_warps=4, num_stages=2, compile_mode="simd",
        )
    torch.npu.synchronize()
    ts = []
    for _ in range(repeats):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        probe_interleave_multiwave[(grid,)](
            in1, in2, out, R=R, C=C, W=W, MODE=mode,
            num_warps=4, num_stages=2, compile_mode="simd",
        )
        e.record()
        torch.npu.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0)
    return statistics.median(ts), ins_cnt


def main():
    configs = [
        # (dtype_name, torch_dtype, R, C) -> merged bytes = R * 2 * C * eb
        ("bf16", torch.bfloat16, 1, 32),   # 128 B
        ("bf16", torch.bfloat16, 1, 64),   # 256 B  (K in fused_rope_qk_mqa!)
        ("bf16", torch.bfloat16, 1, 128),  # 512 B
        ("bf16", torch.bfloat16, 4, 64),   # 1024 B
        ("bf16", torch.bfloat16, 8, 32),   # 1024 B
        ("bf16", torch.bfloat16, 8, 64),   # 2048 B (Q in fused_rope_qk_mqa!)
        ("bf16", torch.bfloat16, 8, 128),  # 4096 B
        ("bf16", torch.bfloat16, 16, 64),  # 4096 B
        ("bf16", torch.bfloat16, 32, 64),  # 8192 B
        ("fp16", torch.float16,  8, 64),   # 2048 B
        ("fp32", torch.float32,  1, 64),   # 512 B
        ("fp32", torch.float32,  8, 64),   # 4096 B
        ("fp32", torch.float32, 16, 64),   # 8192 B
    ]

    print("=== PART 1: In-kernel SYS_CNT window (g=1 and g=56), ns ===")
    print(f"{'cfg':<16} {'bytes':>6} | {'g1_ctg':>7} {'g1_intlv':>8} {'g1_diff':>8} {'g1_iso':>8} | {'g56_ctg':>7} {'g56_intlv':>9} {'g56_diff':>8} {'ins':>3}")
    rows = []
    for dname, dt, R, C in configs:
        eb = 2 if dt in (torch.bfloat16, torch.float16) else 4
        tot_b = R * 2 * C * eb
        g1_c, _ = measure_window_ns(dt, R, C, 1, 0)
        g1_i, ins1 = measure_window_ns(dt, R, C, 1, 1)
        g1_s, _ = measure_window_ns(dt, R, C, 1, 2)
        g56_c, _ = measure_window_ns(dt, R, C, 56, 0)
        g56_i, ins56 = measure_window_ns(dt, R, C, 56, 1)
        print(
            f"{dname}_{R}x{C:<10} {tot_b:6d} | "
            f"{g1_c:7.1f} {g1_i:8.1f} {g1_i-g1_c:+8.1f} {g1_s:8.1f} | "
            f"{g56_c:7.1f} {g56_i:9.1f} {g56_i-g56_c:+8.1f} {ins1:3d}"
        )
        rows.append(dict(
            dtype=dname, R=R, C=C, bytes=tot_b,
            g1_contig_ns=g1_c, g1_interleave_ns=g1_i, g1_isolated_ns=g1_s,
            g56_contig_ns=g56_c, g56_interleave_ns=g56_i, insert_slice=ins1,
        ))

    print("\n=== PART 2: Multi-wave whole-kernel Event (g=4096, 74 waves), us/wave ===")
    waves = (4096 + 55) // 56
    print(f"{'cfg':<16} {'bytes':>6} | {'ctg_us/w':>9} {'intlv_us/w':>10} {'diff_ns/w':>10} {'iso_us/w':>9}")
    for r in rows:
        dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[r["dtype"]]
        mc, _ = measure_multiwave_us(dt, r["R"], r["C"], 4096, 0)
        mi, _ = measure_multiwave_us(dt, r["R"], r["C"], 4096, 1)
        ms, _ = measure_multiwave_us(dt, r["R"], r["C"], 4096, 2)
        r["mw_contig_ns_per_wave"] = mc * 1000.0 / waves
        r["mw_interleave_ns_per_wave"] = mi * 1000.0 / waves
        r["mw_isolated_ns_per_wave"] = ms * 1000.0 / waves
        print(
            f"{r['dtype']}_{r['R']}x{r['C']:<10} {r['bytes']:6d} | "
            f"{mc/waves:9.3f} {mi/waves:10.3f} {(mi-mc)*1000/waves:+10.1f} {ms/waves:9.3f}"
        )

    Path("/root/work/exp_rope_diag/interleave_calib.json").write_text(json.dumps(rows, indent=2))
    print("Saved /root/work/exp_rope_diag/interleave_calib.json")


if __name__ == "__main__":
    main()
