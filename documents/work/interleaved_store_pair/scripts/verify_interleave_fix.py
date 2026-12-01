import glob
import json
import os
import shutil
import statistics
import tempfile
import torch
import torch_npu
import triton
import triton.language as tl

DEVICE = "npu:0"


def time_event_us(fn, warmup=5, reps=25):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(reps):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.npu.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0)
    return statistics.median(ts)


def inspect_route_and_ir(fn_call):
    dump_dir = tempfile.mkdtemp(prefix="verify_intlv_")
    os.environ["TRITON_ALWAYS_COMPILE"] = "1"
    os.environ["MLIR_ENABLE_DUMP"] = "0"
    os.environ["TRITON_KERNEL_DUMP"] = "1"
    os.environ["TRITON_DUMP_PATH"] = dump_dir
    try:
        fn_call()
        torch.npu.synchronize()
        route_files = glob.glob(os.path.join(dump_dir, "**", "*route*.json"), recursive=True)
        # Also search cache if route json is written alongside artifact
        route = None
        if route_files:
            with open(route_files[0]) as f:
                route = json.load(f)
        ttadapter_files = glob.glob(os.path.join(dump_dir, "**", "*.ttadapter.mlir"), recursive=True)
        insert_slice = -1
        if ttadapter_files:
            with open(ttadapter_files[0]) as f:
                txt = f.read()
            insert_slice = txt.count("tensor.insert_slice")
        return route, insert_slice
    finally:
        os.environ.pop("TRITON_ALWAYS_COMPILE", None)
        os.environ.pop("TRITON_KERNEL_DUMP", None)
        os.environ.pop("TRITON_DUMP_PATH", None)
        shutil.rmtree(dump_dir, ignore_errors=True)


def extract_pair_flags(route):
    flags = []
    if not route:
        return flags
    stages = route.get("stage_model", {}).get("stages", [])
    for st in stages:
        for acc in st.get("workload", {}).get("memory_accesses", []):
            if acc.get("store"):
                flags.append(bool(acc.get("simd_interleaved_store_pair", False)))
    return flags


def run_with_report(kernel, grid, args, **kwargs):
    report_path = tempfile.mktemp(suffix=".route.json")
    os.environ["TRITON_ALWAYS_COMPILE"] = "1"
    dump_dir = tempfile.mkdtemp(prefix="verify_ir_")
    os.environ["TRITON_KERNEL_DUMP"] = "1"
    os.environ["TRITON_DUMP_PATH"] = dump_dir
    try:
        kernel[grid](
            *args,
            compile_mode="simd_simt",
            auto_simt_scope_mode="auto",
            auto_simt_scope_dump=report_path,
            logical_program_count_hint=grid[0],
            **kwargs,
        )
        torch.npu.synchronize()
        with open(report_path) as f:
            lines = [ln for ln in f.read().splitlines() if ln.strip()]
        route = json.loads(lines[-1])
        shutil.rmtree(dump_dir, ignore_errors=True)
        dump_dir = tempfile.mkdtemp(prefix="verify_ir_simd_")
        os.environ["TRITON_DUMP_PATH"] = dump_dir
        kernel[grid](*args, compile_mode="simd", **kwargs)
        torch.npu.synchronize()
        ttadapter_files = glob.glob(os.path.join(dump_dir, "**", "*.ttadapter.mlir"), recursive=True)
        insert_slice = -1
        if ttadapter_files:
            with open(ttadapter_files[0]) as f:
                insert_slice = f.read().count("tensor.insert_slice")
        return route, insert_slice
    finally:
        os.environ.pop("TRITON_ALWAYS_COMPILE", None)
        os.environ.pop("TRITON_KERNEL_DUMP", None)
        os.environ.pop("TRITON_DUMP_PATH", None)
        shutil.rmtree(dump_dir, ignore_errors=True)
        if os.path.exists(report_path):
            os.remove(report_path)


# --- 1. fused_rope_qk_mqa_kernel_opt ---
@triton.jit
def fused_rope_qk_mqa_kernel_opt(
    query_ptr, key_ptr, cos_sin_ptr, out_q_ptr, out_k_ptr,
    stride_qt, stride_qh, stride_kt, stride_kh, stride_ct,
    stride_oqt, stride_oqh, stride_okt, stride_okh,
    HQ: tl.constexpr, HK: tl.constexpr, D_HALF: tl.constexpr,
    IS_NEOX_STYLE: tl.constexpr,
):
    pid_t = tl.program_id(0)
    d = tl.arange(0, D_HALF)
    if IS_NEOX_STYLE:
        idx1 = d
        idx2 = d + D_HALF
    else:
        idx1 = 2 * d
        idx2 = 2 * d + 1
    cos = tl.load(cos_sin_ptr + pid_t * stride_ct + d)
    sin = tl.load(cos_sin_ptr + pid_t * stride_ct + D_HALF + d)

    h_q = tl.arange(0, HQ)
    q_base = query_ptr + pid_t * stride_qt + h_q[:, None] * stride_qh
    q1 = tl.load(q_base + idx1[None, :]).to(tl.float32)
    q2 = tl.load(q_base + idx2[None, :]).to(tl.float32)
    q_out1 = q1 * cos[None, :] - q2 * sin[None, :]
    q_out2 = q1 * sin[None, :] + q2 * cos[None, :]
    oq_base = out_q_ptr + pid_t * stride_oqt + h_q[:, None] * stride_oqh
    tl.store(oq_base + idx1[None, :], q_out1.to(out_q_ptr.dtype.element_ty))
    tl.store(oq_base + idx2[None, :], q_out2.to(out_q_ptr.dtype.element_ty))

    h_k = tl.arange(0, HK)
    k_base = key_ptr + pid_t * stride_kt + h_k[:, None] * stride_kh
    k1 = tl.load(k_base + idx1[None, :]).to(tl.float32)
    k2 = tl.load(k_base + idx2[None, :]).to(tl.float32)
    k_out1 = k1 * cos[None, :] - k2 * sin[None, :]
    k_out2 = k1 * sin[None, :] + k2 * cos[None, :]
    ok_base = out_k_ptr + pid_t * stride_okt + h_k[:, None] * stride_okh
    tl.store(ok_base + idx1[None, :], k_out1.to(out_k_ptr.dtype.element_ty))
    tl.store(ok_base + idx2[None, :], k_out2.to(out_k_ptr.dtype.element_ty))


# --- 2. Control kernels MODE 0..7 ---
@triton.jit
def k_ctrl_m0_contig(in_ptr, out_ptr, R: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, R)
    d = tl.arange(0, 2 * C)
    base = pid * R * (2 * C) + r[:, None] * (2 * C) + d[None, :]
    x = tl.load(in_ptr + base)
    tl.store(out_ptr + base, x + 1.0)


@triton.jit
def k_ctrl_m1_single_even(in_ptr, out_ptr, R: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, R)
    d = tl.arange(0, C)
    base = pid * R * (2 * C) + r[:, None] * (2 * C)
    x0 = tl.load(in_ptr + base + 2 * d[None, :])
    tl.store(out_ptr + base + 2 * d[None, :], x0 + 1.0)


@triton.jit
def k_ctrl_m2_even_odd_pair(in_ptr, out_ptr, R: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, R)
    d = tl.arange(0, C)
    base = pid * R * (2 * C) + r[:, None] * (2 * C)
    x0 = tl.load(in_ptr + base + 2 * d[None, :])
    x1 = tl.load(in_ptr + base + 2 * d[None, :] + 1)
    tl.store(out_ptr + base + 2 * d[None, :], x0 + 1.0)
    tl.store(out_ptr + base + 2 * d[None, :] + 1, x1 + 1.0)


@triton.jit
def k_ctrl_m3_even_even(in_ptr, out_ptr, R: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, R // 2)
    d = tl.arange(0, C)
    base0 = pid * R * (2 * C) + r[:, None] * (2 * C)
    base1 = pid * R * (2 * C) + (r[:, None] + R // 2) * (2 * C)
    x0 = tl.load(in_ptr + base0 + 2 * d[None, :])
    x1 = tl.load(in_ptr + base1 + 2 * d[None, :])
    tl.store(out_ptr + base0 + 2 * d[None, :], x0 + 1.0)
    tl.store(out_ptr + base1 + 2 * d[None, :], x1 + 1.0)


@triton.jit
def k_ctrl_m4_2pairs_4stores(in_ptr, out_ptr, R: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, R // 2)
    d = tl.arange(0, C)
    base0 = pid * R * (2 * C) + r[:, None] * (2 * C)
    base1 = pid * R * (2 * C) + (r[:, None] + R // 2) * (2 * C)
    x0 = tl.load(in_ptr + base0 + 2 * d[None, :])
    x1 = tl.load(in_ptr + base0 + 2 * d[None, :] + 1)
    x2 = tl.load(in_ptr + base1 + 2 * d[None, :])
    x3 = tl.load(in_ptr + base1 + 2 * d[None, :] + 1)
    tl.store(out_ptr + base0 + 2 * d[None, :], x0 + 1.0)
    tl.store(out_ptr + base0 + 2 * d[None, :] + 1, x1 + 1.0)
    tl.store(out_ptr + base1 + 2 * d[None, :], x2 + 1.0)
    tl.store(out_ptr + base1 + 2 * d[None, :] + 1, x3 + 1.0)


@triton.jit
def k_ctrl_m5_stride4(in_ptr, out_ptr, R: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, R)
    d = tl.arange(0, C // 2)
    base = pid * R * (2 * C) + r[:, None] * (2 * C)
    x0 = tl.load(in_ptr + base + 4 * d[None, :])
    x1 = tl.load(in_ptr + base + 4 * d[None, :] + 1)
    x2 = tl.load(in_ptr + base + 4 * d[None, :] + 2)
    x3 = tl.load(in_ptr + base + 4 * d[None, :] + 3)
    tl.store(out_ptr + base + 4 * d[None, :], x0 + 1.0)
    tl.store(out_ptr + base + 4 * d[None, :] + 1, x1 + 1.0)
    tl.store(out_ptr + base + 4 * d[None, :] + 2, x2 + 1.0)
    tl.store(out_ptr + base + 4 * d[None, :] + 3, x3 + 1.0)


@triton.jit
def k_ctrl_m6_masked_outer_pair(in_ptr, out_ptr, R_valid, R: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, R)
    d = tl.arange(0, C)
    mask = r[:, None] < R_valid
    base = pid * R * (2 * C) + r[:, None] * (2 * C)
    x0 = tl.load(in_ptr + base + 2 * d[None, :], mask=mask, other=0)
    x1 = tl.load(in_ptr + base + 2 * d[None, :] + 1, mask=mask, other=0)
    tl.store(out_ptr + base + 2 * d[None, :], x0 + 1.0, mask=mask)
    tl.store(out_ptr + base + 2 * d[None, :] + 1, x1 + 1.0, mask=mask)


@triton.jit
def k_ctrl_m7_masked_inner_dyn_pair(in_ptr, out_ptr, C_valid, R: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, R)
    d = tl.arange(0, C)
    mask = d[None, :] < C_valid
    base = pid * R * (2 * C) + r[:, None] * (2 * C)
    x0 = tl.load(in_ptr + base + 2 * d[None, :], mask=mask, other=0)
    x1 = tl.load(in_ptr + base + 2 * d[None, :] + 1, mask=mask, other=0)
    tl.store(out_ptr + base + 2 * d[None, :], x0 + 1.0, mask=mask)
    tl.store(out_ptr + base + 2 * d[None, :] + 1, x1 + 1.0, mask=mask)


def main():
    torch.npu.set_device(DEVICE)
    print("=== PART 1: fused_rope_qk_mqa_kernel_opt ===")
    rope_cases = [
        (16384, 8, 1, 128, False, torch.bfloat16, "bf16"),
        (16384, 8, 1, 128, False, torch.float16, "fp16"),
        (16384, 64, 8, 128, False, torch.bfloat16, "bf16"),
        (16384, 8, 1, 128, True, torch.bfloat16, "bf16"),
        (16384, 64, 8, 128, True, torch.bfloat16, "bf16"),
    ]
    for T, Hq, Hk, D, neox, dtype, dname in rope_cases:
        q = torch.randn((T, Hq, D), dtype=dtype, device=DEVICE)
        k = torch.randn((T, Hk, D), dtype=dtype, device=DEVICE)
        cs = torch.randn((T, D), dtype=torch.float32, device=DEVICE)
        oq = torch.empty_like(q)
        ok = torch.empty_like(k)
        args = (
            q, k, cs, oq, ok,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), cs.stride(0),
            oq.stride(0), oq.stride(1), ok.stride(0), ok.stride(1),
            Hq, Hk, D // 2, neox,
        )
        route, ins = run_with_report(fused_rope_qk_mqa_kernel_opt, (T,), args)
        eff = route.get("effective_decision_kind")
        el = route.get("candidate_elapsed_costs", {})
        simd_pred = el.get("all_simd", 0.0) / 1000.0
        simt_pred = el.get("all_simt_only", 0.0) / 1000.0
        pflags = extract_pair_flags(route)
        t_tmpl = time_event_us(lambda: fused_rope_qk_mqa_kernel_opt[(T,)](*args, compile_mode="simd_simt_template"))
        t_simt = time_event_us(lambda: fused_rope_qk_mqa_kernel_opt[(T,)](*args, compile_mode="simt_only"))
        t_auto = time_event_us(lambda: fused_rope_qk_mqa_kernel_opt[(T,)](*args, compile_mode="simd_simt", auto_simt_scope_mode="auto", logical_program_count_hint=T))
        print(
            f"T={T} Hq={Hq:<2} Hk={Hk} NEOX={str(neox):<5} {dname} | "
            f"eff={eff:<13} | pred_simd={simd_pred:>7.1f}us (meas={t_tmpl:>6.1f}us) | "
            f"pred_simt={simt_pred:>7.1f}us (meas={t_simt:>7.1f}us) | auto={t_auto:>6.1f}us | "
            f"pair_flags={pflags} insert_slice={ins}"
        )

    print("\n=== PART 2: Control Matrix MODE 0..7 (grid=4096, R=8, C=64, bf16) ===")
    G, R, C = 4096, 8, 64
    x = torch.randn((G, R, 2 * C), dtype=torch.bfloat16, device=DEVICE)
    y = torch.empty_like(x)
    ctrls = [
        ("M0_contig_2C", k_ctrl_m0_contig, (x, y, R, C)),
        ("M1_single_even", k_ctrl_m1_single_even, (x, y, R, C)),
        ("M2_even_odd_pair", k_ctrl_m2_even_odd_pair, (x, y, R, C)),
        ("M3_even_even", k_ctrl_m3_even_even, (x, y, R, C)),
        ("M4_2pairs_4stores", k_ctrl_m4_2pairs_4stores, (x, y, R, C)),
        ("M5_stride4_4stores", k_ctrl_m5_stride4, (x, y, R, C)),
        ("M6_masked_outer_pair", k_ctrl_m6_masked_outer_pair, (x, y, R, R, C)),
        ("M7_masked_inner_dyn", k_ctrl_m7_masked_inner_dyn_pair, (x, y, C, R, C)),
    ]
    for name, kern, args in ctrls:
        route, ins = run_with_report(kern, (G,), args)
        eff = route.get("effective_decision_kind")
        el = route.get("candidate_elapsed_costs", {})
        simd_pred = el.get("all_simd", 0.0) / 1000.0
        simt_pred = el.get("all_simt_only", 0.0) / 1000.0
        pflags = extract_pair_flags(route)
        t_simd = time_event_us(lambda: kern[(G,)](*args, compile_mode="simd"))
        t_simt = time_event_us(lambda: kern[(G,)](*args, compile_mode="simt_only"))
        print(
            f"{name:<22} | eff={eff:<13} | pred_simd={simd_pred:>7.1f}us (meas={t_simd:>7.1f}us) | "
            f"pred_simt={simt_pred:>6.1f}us (meas={t_simt:>6.1f}us) | "
            f"pair_flags={pflags} insert_slice={ins}"
        )


if __name__ == "__main__":
    main()
