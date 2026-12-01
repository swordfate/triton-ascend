import json
import statistics
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def control_kernel(out_ptr, sink_ptr, R: tl.constexpr, C: tl.constexpr, W: tl.constexpr, MODE: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, R)
    c = tl.arange(0, C)
    v1 = ((r[:, None] * C + c[None, :]) % 7).to(out_ptr.dtype.element_ty)
    v2 = ((r[:, None] * C + c[None, :] + 3) % 7).to(out_ptr.dtype.element_ty)
    base = out_ptr + pid * R * W

    if MODE == 0:
        # Reference: 1 contiguous store of [R, 2*C]
        c2 = tl.arange(0, 2 * C)
        v_full = ((r[:, None] * (2 * C) + c2[None, :]) % 7).to(out_ptr.dtype.element_ty)
        tl.store(base + r[:, None] * W + c2[None, :], v_full)
        tl.store(sink_ptr + pid, tl.sum(v_full.to(tl.float32)))
        return
    elif MODE == 1:
        # Control A: 1 isolated stride-2 store (even only)
        tl.store(base + r[:, None] * W + c[None, :] * 2, v1)
    elif MODE == 2:
        # Control B: 2 complementary stride-2 stores (even + odd) -> triggers InterleaveStatusOptimization!
        tl.store(base + r[:, None] * W + c[None, :] * 2, v1)
        tl.store(base + r[:, None] * W + c[None, :] * 2 + 1, v2)
    elif MODE == 3:
        # Control C: 2 non-complementary stride-2 stores (both even, 2 halves of rows) -> NO interleave!
        r_half = tl.arange(0, R // 2)
        vh = ((r_half[:, None] * C + c[None, :]) % 7).to(out_ptr.dtype.element_ty)
        tl.store(base + r_half[:, None] * W + c[None, :] * 2, vh)
        tl.store(base + (r_half[:, None] + R // 2) * W + c[None, :] * 2, vh)
        tl.store(sink_ptr + pid, tl.sum(vh.to(tl.float32)))
        return
    elif MODE == 4:
        # Control D: 4 stride-2 stores to SAME out_ptr (2 full-row even+odd pairs!)
        # materializeVec.size() == 4 != 2 -> InterleaveStatusOptimization SKIPS IT even though 100% row-covered!
        r_half = tl.arange(0, R // 2)
        vh1 = ((r_half[:, None] * C + c[None, :]) % 7).to(out_ptr.dtype.element_ty)
        vh2 = ((r_half[:, None] * C + c[None, :] + 3) % 7).to(out_ptr.dtype.element_ty)
        tl.store(base + r_half[:, None] * W + c[None, :] * 2, vh1)
        tl.store(base + r_half[:, None] * W + c[None, :] * 2 + 1, vh2)
        tl.store(base + (r_half[:, None] + R // 2) * W + c[None, :] * 2, vh1)
        tl.store(base + (r_half[:, None] + R // 2) * W + c[None, :] * 2 + 1, vh2)
        tl.store(sink_ptr + pid, tl.sum(vh1.to(tl.float32)))
        return
    elif MODE == 5:
        # Control E: 4 stride-4 stores covering 100% of every row (4d+0, 4d+1, 4d+2, 4d+3)
        c4 = tl.arange(0, C // 2)
        vq = ((r[:, None] * (C // 2) + c4[None, :]) % 7).to(out_ptr.dtype.element_ty)
        tl.store(base + r[:, None] * W + c4[None, :] * 4 + 0, vq)
        tl.store(base + r[:, None] * W + c4[None, :] * 4 + 1, vq)
        tl.store(base + r[:, None] * W + c4[None, :] * 4 + 2, vq)
        tl.store(base + r[:, None] * W + c4[None, :] * 4 + 3, vq)
        tl.store(sink_ptr + pid, tl.sum(vq.to(tl.float32)))
        return

    tl.store(sink_ptr + pid, tl.sum(v1.to(tl.float32)) + tl.sum(v2.to(tl.float32)))


def main():
    R, C = 8, 64
    W = 2 * C
    grid = 4096
    waves = (grid + 55) // 56
    dtype = torch.bfloat16
    out = torch.empty(grid, R, W, dtype=dtype, device="npu")
    sink = torch.empty(grid, dtype=torch.float32, device="npu")

    names = {
        0: "REF_contig_2C        (1x [8,128] stride=1)",
        1: "A_even_only          (1x [8,64]  stride=2)",
        2: "B_even_odd_pair      (2x [8,64]  stride=2, complementary)",
        3: "C_even_even_2halves  (2x [4,64]  stride=2, non-complementary)",
        4: "D_2pairs_4stores     (4x [4,64]  stride=2, 100% row-covered!)",
        5: "E_stride4_4stores    (4x [8,32]  stride=4, 100% row-covered!)",
    }

    for mode in range(6):
        compiled = control_kernel[(grid,)](
            out, sink, R=R, C=C, W=W, MODE=mode,
            num_warps=4, num_stages=2, compile_mode="simd",
        )
        torch.npu.synchronize()
        ttad = compiled.asm.get("ttadapter", "")
        ins_cnt = ttad.count("tensor.insert_slice")
        mat_cnt = ttad.count("materialize_in_destination")
        s1_cnt = ttad.count("strides: [128, 1]") + ttad.count(", 1]")
        s2_cnt = ttad.count(", 2]")
        s4_cnt = ttad.count(", 4]")

        for _ in range(5):
            control_kernel[(grid,)](
                out, sink, R=R, C=C, W=W, MODE=mode,
                num_warps=4, num_stages=2, compile_mode="simd",
            )
        torch.npu.synchronize()
        ts = []
        for _ in range(25):
            s = torch.npu.Event(enable_timing=True)
            e = torch.npu.Event(enable_timing=True)
            s.record()
            control_kernel[(grid,)](
                out, sink, R=R, C=C, W=W, MODE=mode,
                num_warps=4, num_stages=2, compile_mode="simd",
            )
            e.record()
            torch.npu.synchronize()
            ts.append(s.elapsed_time(e) * 1000.0)
        med = statistics.median(ts)
        print(
            f"MODE {mode} | {names[mode]} | "
            f"med={med:7.2f}us ({med/waves:6.3f}us/wave) | "
            f"insert_slice={ins_cnt} materialize={mat_cnt} stride2_ops={s2_cnt} stride4_ops={s4_cnt}"
        )


if __name__ == "__main__":
    main()
