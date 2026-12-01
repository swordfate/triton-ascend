import json
import os
import statistics
import torch
import torch_npu
import triton
import triton.language as tl

DEVICE = "npu:0"


@triton.jit
def k_interleave_rotloop(
    out_ptr,
    val0_ptr,
    val1_ptr,
    n_iters,
    R: tl.constexpr,
    C: tl.constexpr,
    step_elems: tl.constexpr,
    slot_mask: tl.constexpr,
):
    pid = tl.program_id(0)
    r = tl.arange(0, R)
    d = tl.arange(0, C)
    v0 = tl.load(val0_ptr + r[:, None] * C + d[None, :])
    v1 = tl.load(val1_ptr + r[:, None] * C + d[None, :])
    base_pid = pid * (slot_mask + 1) * step_elems
    for i in range(n_iters):
        slot = i & slot_mask
        base = out_ptr + base_pid + slot * step_elems + r[:, None] * (2 * C)
        tl.store(base + 2 * d[None, :], v0)
        tl.store(base + 2 * d[None, :] + 1, v1)


@triton.jit
def k_interleave_masked_rotloop(
    out_ptr,
    val0_ptr,
    val1_ptr,
    R_valid,
    n_iters,
    R: tl.constexpr,
    C: tl.constexpr,
    step_elems: tl.constexpr,
    slot_mask: tl.constexpr,
):
    pid = tl.program_id(0)
    r = tl.arange(0, R)
    d = tl.arange(0, C)
    mask = r[:, None] < R_valid
    v0 = tl.load(val0_ptr + r[:, None] * C + d[None, :], mask=mask, other=0)
    v1 = tl.load(val1_ptr + r[:, None] * C + d[None, :], mask=mask, other=0)
    base_pid = pid * (slot_mask + 1) * step_elems
    for i in range(n_iters):
        slot = i & slot_mask
        base = out_ptr + base_pid + slot * step_elems + r[:, None] * (2 * C)
        tl.store(base + 2 * d[None, :], v0, mask=mask)
        tl.store(base + 2 * d[None, :] + 1, v1, mask=mask)


@triton.jit
def k_contig_rotloop(
    out_ptr,
    val_ptr,
    n_iters,
    R: tl.constexpr,
    C2: tl.constexpr,
    step_elems: tl.constexpr,
    slot_mask: tl.constexpr,
):
    pid = tl.program_id(0)
    r = tl.arange(0, R)
    d = tl.arange(0, C2)
    v = tl.load(val_ptr + r[:, None] * C2 + d[None, :])
    base_pid = pid * (slot_mask + 1) * step_elems
    for i in range(n_iters):
        slot = i & slot_mask
        base = out_ptr + base_pid + slot * step_elems + r[:, None] * C2 + d[None, :]
        tl.store(base, v)


def time_event_us(fn, warmup=3, reps=11):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    times = []
    for _ in range(reps):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.npu.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)
    return statistics.median(times)


def measure_slope_ns(kernel_fn, grid, args_k1, args_k2, k1, k2):
    t1 = time_event_us(lambda: kernel_fn[grid](*args_k1, compile_mode="simd"))
    t2 = time_event_us(lambda: kernel_fn[grid](*args_k2, compile_mode="simd"))
    return (t2 - t1) * 1000.0 / (k2 - k1)


def main():
    torch.npu.set_device(DEVICE)
    configs = [
        ("bf16", torch.bfloat16, 2, 1, 32),
        ("bf16", torch.bfloat16, 2, 1, 64),
        ("bf16", torch.bfloat16, 2, 1, 128),
        ("bf16", torch.bfloat16, 2, 4, 64),
        ("bf16", torch.bfloat16, 2, 8, 32),
        ("bf16", torch.bfloat16, 2, 8, 64),
        ("bf16", torch.bfloat16, 2, 8, 128),
        ("bf16", torch.bfloat16, 2, 16, 64),
        ("bf16", torch.bfloat16, 2, 32, 64),
        ("bf16", torch.bfloat16, 2, 64, 64),
        ("fp16", torch.float16, 2, 8, 64),
        ("fp32", torch.float32, 4, 1, 64),
        ("fp32", torch.float32, 4, 8, 64),
        ("fp32", torch.float32, 4, 16, 64),
        ("fp32", torch.float32, 4, 32, 64),
    ]
    k1, k2 = 200, 1000
    slot_mask = 31
    results = []
    print(f"{'cfg':<14} {'pairB':>6} | {'1c_ctg':>7} {'1c_intlv':>8} {'1c_mask':>8} | {'56c_ctg':>7} {'56c_intlv':>9} {'56c_mask':>8}", flush=True)
    print("-" * 86, flush=True)
    for dname, dtype, eb, R, C in configs:
        pair_elems = R * 2 * C
        pair_bytes = pair_elems * eb
        step_elems = pair_elems
        v0 = torch.randn((R, C), dtype=dtype, device=DEVICE)
        v1 = torch.randn((R, C), dtype=dtype, device=DEVICE)
        vc = torch.randn((R, 2 * C), dtype=dtype, device=DEVICE)
        out = torch.empty((56 * (slot_mask + 1) * step_elems,), dtype=dtype, device=DEVICE)
        rec = {"dtype": dname, "eb": eb, "R": R, "C": C, "pair_bytes": pair_bytes}
        for ncores, tag in [(1, "1c"), (56, "56c")]:
            grid = (ncores,)
            rec[f"{tag}_ctg_ns"] = round(measure_slope_ns(
                k_contig_rotloop, grid,
                (out, vc, k1, R, 2 * C, step_elems, slot_mask),
                (out, vc, k2, R, 2 * C, step_elems, slot_mask),
                k1, k2,
            ), 2)
            rec[f"{tag}_intlv_ns"] = round(measure_slope_ns(
                k_interleave_rotloop, grid,
                (out, v0, v1, k1, R, C, step_elems, slot_mask),
                (out, v0, v1, k2, R, C, step_elems, slot_mask),
                k1, k2,
            ), 2)
            rec[f"{tag}_mask_ns"] = round(measure_slope_ns(
                k_interleave_masked_rotloop, grid,
                (out, v0, v1, R, k1, R, C, step_elems, slot_mask),
                (out, v0, v1, R, k2, R, C, step_elems, slot_mask),
                k1, k2,
            ), 2)
        results.append(rec)
        label = f"{dname}_{R}x{C}"
        print(
            f"{label:<14} {pair_bytes:>6} | "
            f"{rec['1c_ctg_ns']:>7.1f} {rec['1c_intlv_ns']:>8.1f} {rec['1c_mask_ns']:>8.1f} | "
            f"{rec['56c_ctg_ns']:>7.1f} {rec['56c_intlv_ns']:>9.1f} {rec['56c_mask_ns']:>8.1f}",
            flush=True,
        )
    out_path = "/root/work/exp_rope_diag/interleave_rotloop_calib.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print("Saved:", out_path, flush=True)


if __name__ == "__main__":
    main()
