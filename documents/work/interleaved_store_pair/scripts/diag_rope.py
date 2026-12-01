import json
import os
import statistics
import tempfile
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def fused_rope_qk_mqa_kernel_opt(
    query_ptr, key_ptr, cos_sin_ptr, out_q_ptr, out_k_ptr,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_ct, stride_cd,
    stride_oqt, stride_oqh, stride_oqd,
    stride_okt, stride_okh, stride_okd,
    Hq: tl.constexpr, Hk: tl.constexpr,
    D_HEAD: tl.constexpr, D_ROPE: tl.constexpr,
    IS_NEOX_STYLE: tl.constexpr,
):
    pid_t = tl.program_id(0)
    d = tl.arange(0, D_ROPE // 2)
    if IS_NEOX_STYLE:
        idx_even = d
        idx_odd = d + D_ROPE // 2
    else:
        idx_even = d * 2
        idx_odd = d * 2 + 1

    cos = tl.load(cos_sin_ptr + pid_t * stride_ct + d * stride_cd)
    sin = tl.load(cos_sin_ptr + pid_t * stride_ct + (d + D_ROPE // 2) * stride_cd)

    head_offs = tl.arange(0, Hq)
    q_base = query_ptr + pid_t * stride_qt
    q1 = tl.load(q_base + head_offs[:, None] * stride_qh + idx_even[None, :] * stride_qd)
    q2 = tl.load(q_base + head_offs[:, None] * stride_qh + idx_odd[None, :] * stride_qd)
    q_out1 = (q1 * cos[None, :]) - (q2 * sin[None, :])
    q_out2 = (q1 * sin[None, :]) + (q2 * cos[None, :])
    oq_base = out_q_ptr + pid_t * stride_oqt
    tl.store(oq_base + head_offs[:, None] * stride_oqh + idx_even[None, :] * stride_oqd, q_out1)
    tl.store(oq_base + head_offs[:, None] * stride_oqh + idx_odd[None, :] * stride_oqd, q_out2)

    kh_offs = tl.arange(0, Hk)
    k_base = key_ptr + pid_t * stride_kt
    k1 = tl.load(k_base + kh_offs[:, None] * stride_kh + idx_even[None, :] * stride_kd)
    k2 = tl.load(k_base + kh_offs[:, None] * stride_kh + idx_odd[None, :] * stride_kd)
    k_out1 = (k1 * cos[None, :]) - (k2 * sin[None, :])
    k_out2 = (k1 * sin[None, :]) + (k2 * cos[None, :])
    ok_base = out_k_ptr + pid_t * stride_okt
    tl.store(ok_base + kh_offs[:, None] * stride_okh + idx_even[None, :] * stride_okd, k_out1)
    tl.store(ok_base + kh_offs[:, None] * stride_okh + idx_odd[None, :] * stride_okd, k_out2)


def bench_event(fn, grid, args, kw, warmup=10, repeats=30):
    for _ in range(warmup):
        fn[grid](*args, **kw)
    torch.npu.synchronize()
    ts = []
    for _ in range(repeats):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        fn[grid](*args, **kw)
        e.record()
        torch.npu.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0)
    return statistics.median(ts)


def main():
    T, Hq, Hk, D = 16384, 8, 1, 128
    dtype = torch.bfloat16
    q = torch.randn(T, Hq, D, dtype=dtype, device="npu")
    k = torch.randn(T, Hk, D, dtype=dtype, device="npu")
    cs = torch.randn(T, D, dtype=torch.float32, device="npu")
    oq = torch.empty_like(q)
    ok = torch.empty_like(k)

    args = (
        q, k, cs, oq, ok,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        cs.stride(0), cs.stride(1),
        oq.stride(0), oq.stride(1), oq.stride(2),
        ok.stride(0), ok.stride(1), ok.stride(2),
    )
    base_kw = dict(Hq=Hq, Hk=Hk, D_HEAD=D, D_ROPE=D, IS_NEOX_STYLE=False, num_warps=4, num_stages=2)
    outdir = Path("/root/work/exp_rope_diag")
    outdir.mkdir(parents=True, exist_ok=True)

    for name, extra in [
        ("simd", dict(compile_mode="simd")),
        ("simd_simt_template", dict(compile_mode="simd_simt_template")),
        ("simt_only", dict(compile_mode="simt_only")),
        ("auto", dict(
            compile_mode="simd_simt",
            auto_simt_scope_mode="auto",
            auto_simt_scope_dump=str(outdir / "auto.route.json"),
            logical_program_count_hint=T,
        )),
    ]:
        kw = {**base_kw, **extra}
        c = fused_rope_qk_mqa_kernel_opt[(T,)](*args, **kw)
        torch.npu.synchronize()
        for k_ir in ("ttir", "ttadapter"):
            if k_ir in c.asm:
                (outdir / f"{name}.{k_ir}.mlir").write_text(c.asm[k_ir], encoding="utf-8")
        bkw = {k_: v_ for k_, v_ in kw.items() if k_ != "auto_simt_scope_dump"}
        med = bench_event(fused_rope_qk_mqa_kernel_opt, (T,), args, bkw)
        ttad = c.asm.get("ttadapter", "")
        print(
            f"[{name}] compile_mode={c.metadata.compile_mode} parallel_mode={c.metadata.parallel_mode} "
            f"event_med={med:.2f}us "
            f"insert_slice={ttad.count('tensor.insert_slice')} extract_slice={ttad.count('tensor.extract_slice')} "
            f"materialize={ttad.count('materialize_in_destination')} indirect_call={'triton_indirect' in ttad}"
        )
        if name == "auto":
            r = json.loads((outdir / "auto.route.json").read_text().strip().splitlines()[-1])
            print("  auto route:", r["effective_decision_kind"], "costs:", r["candidate_costs"], "elapsed:", r["candidate_elapsed_costs"])
            for st in r.get("stage_model", {}).get("logical_stages", []):
                for impl in st.get("implementations", []):
                    if impl.get("mode") == "simd":
                        print(
                            f"    {st.get('id')} {st.get('model')} simd_cyc={impl.get('total_system_cycles'):.1f} "
                            f"res={impl.get('resource_system_cycles')}"
                        )


if __name__ == "__main__":
    main()
