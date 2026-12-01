import json
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch_npu
import triton

sys.path.insert(0, "/tmp")
from diag_rope import fused_rope_qk_mqa_kernel_opt, bench_event


def main():
    configs = [
        (16384, 8, 1, 128, True, torch.bfloat16),
        (16384, 8, 1, 128, False, torch.bfloat16),
        (16384, 64, 8, 128, False, torch.bfloat16),
        (16384, 64, 8, 128, True, torch.bfloat16),
    ]
    with tempfile.TemporaryDirectory() as td:
        for T, Hq, Hk, D, neox, dt in configs:
            q = torch.randn(T, Hq, D, dtype=dt, device="npu")
            k = torch.randn(T, Hk, D, dtype=dt, device="npu")
            cs = torch.randn(T, D, dtype=torch.float32, device="npu")
            oq, ok = torch.empty_like(q), torch.empty_like(k)
            args = (
                q, k, cs, oq, ok,
                q.stride(0), q.stride(1), q.stride(2),
                k.stride(0), k.stride(1), k.stride(2),
                cs.stride(0), cs.stride(1),
                oq.stride(0), oq.stride(1), oq.stride(2),
                ok.stride(0), ok.stride(1), ok.stride(2),
            )
            dump = os.path.join(td, f"c_{T}_{Hq}_{Hk}_{neox}.json")
            kw = dict(Hq=Hq, Hk=Hk, D_HEAD=D, D_ROPE=D, IS_NEOX_STYLE=neox, num_warps=4, num_stages=2)
            fused_rope_qk_mqa_kernel_opt[(T,)](
                *args, **kw,
                compile_mode="simd_simt",
                auto_simt_scope_mode="auto",
                auto_simt_scope_dump=dump,
                logical_program_count_hint=T,
            )
            torch.npu.synchronize()
            r = json.loads(Path(dump).read_text().strip().splitlines()[-1])
            t_simd = bench_event(fused_rope_qk_mqa_kernel_opt, (T,), args, {**kw, "compile_mode": "simd"})
            t_simt = bench_event(fused_rope_qk_mqa_kernel_opt, (T,), args, {**kw, "compile_mode": "simt_only"})
            ps = r["candidate_elapsed_costs"]["all_simd"] / 1000.0
            pt = r["candidate_elapsed_costs"]["all_simt_only"] / 1000.0
            print(
                f"T={T} Hq={Hq:2d} Hk={Hk} NEOX={str(neox):5s} | eff={r['effective_decision_kind']:13s} | "
                f"SIMD pred={ps:7.1f}us meas={t_simd:6.1f}us ({(ps-t_simd)/t_simd*100:+6.1f}%) | "
                f"SIMT pred={pt:7.1f}us meas={t_simt:6.1f}us ({(pt-t_simt)/t_simt*100:+6.1f}%)"
            )


if __name__ == "__main__":
    main()
