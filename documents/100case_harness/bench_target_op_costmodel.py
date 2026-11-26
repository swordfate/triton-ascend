#!/usr/bin/env python3
"""Manifest driver: strip-mined over blocks, 4 independent chains x CHAIN static steps."""
from __future__ import annotations
import argparse, json, os, statistics
from pathlib import Path
import torch, triton, triton.language as tl
from triton.runtime import driver
from profile_utils import profile_kernel

@triton.jit
def target_op_kernel(x_ptr, d_ptr, out_ptr, n_elements, n_blocks,
                     BLOCK_SIZE: tl.constexpr, OP: tl.constexpr,
                     UNSIGNED: tl.constexpr, CHAIN: tl.constexpr,
                     FORM: tl.constexpr, PARALLEL: tl.constexpr):
    pid = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)
    d = tl.load(d_ptr)
    for block_id in range(pid, n_blocks, num_programs):
        offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        r0 = x
        r1 = r0 + 1
        r2 = r0 + 2
        r3 = r0 + 3
        for k in tl.static_range(0, CHAIN):
            if OP == 0:
                r0 = tl.exp(r0); r1 = tl.exp(r1); r2 = tl.exp(r2); r3 = tl.exp(r3)
            elif OP == 1:
                r0 = tl.log(r0); r1 = tl.log(r1); r2 = tl.log(r2); r3 = tl.log(r3)
            else:
                if UNSIGNED:
                    if FORM == 0:
                        r0 = (r0.to(tl.uint32, bitcast=True) + (k + 1)).to(tl.int32, bitcast=True) % d
                        r1 = (r1.to(tl.uint32, bitcast=True) + (k + 2)).to(tl.int32, bitcast=True) % d
                        r2 = (r2.to(tl.uint32, bitcast=True) + (k + 3)).to(tl.int32, bitcast=True) % d
                        r3 = (r3.to(tl.uint32, bitcast=True) + (k + 4)).to(tl.int32, bitcast=True) % d
                    else:
                        r0 = (r0.to(tl.uint32, bitcast=True) * 1664525 + 1013904223).to(tl.int32, bitcast=True) % d
                        r1 = (r1.to(tl.uint32, bitcast=True) * 1664525 + 1013904225).to(tl.int32, bitcast=True) % d
                        r2 = (r2.to(tl.uint32, bitcast=True) * 1664525 + 1013904227).to(tl.int32, bitcast=True) % d
                        r3 = (r3.to(tl.uint32, bitcast=True) * 1664525 + 1013904229).to(tl.int32, bitcast=True) % d
                else:
                    if FORM == 2:
                        r0 = r0 * 1664525 + 1013904223
                        r1 = r1 * 1664525 + 1013904225
                        r2 = r2 * 1664525 + 1013904227
                        r3 = r3 * 1664525 + 1013904229
                    elif FORM == 0:
                        r0 = (r0 + k + 1) % d
                        r1 = (r1 + k + 2) % d
                        r2 = (r2 + k + 3) % d
                        r3 = (r3 + k + 4) % d
                    else:
                        r0 = (r0 * 1664525 + 1013904223) % d
                        r1 = (r1 * 1664525 + 1013904225) % d
                        r2 = (r2 * 1664525 + 1013904227) % d
                        r3 = (r3 * 1664525 + 1013904229) % d
        tl.store(out_ptr + offsets, r0 + r1 + r2 + r3, mask=mask)
OPS = ("exp", "log", "rem")

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", choices=("auto", "simd", "simt_only"), required=True)
    ap.add_argument("--op", choices=OPS, required=True)
    ap.add_argument("--unsigned", action="store_true")
    ap.add_argument("--num-warps", type=int, default=4)
    ap.add_argument("--n-elements", type=int, default=1048576)
    ap.add_argument("--block-size", type=int, default=1024)
    ap.add_argument("--chain", type=int, default=8)
    ap.add_argument("--form", choices=("plain", "lcg"), default="plain")
    ap.add_argument("--grid", type=int, default=0)
    ap.add_argument("--factor", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--profile-dir", type=Path)
    args = ap.parse_args()
    opid = OPS.index(args.op)
    int_mode = args.op == "rem"
    torch.manual_seed(0)
    if int_mode:
        x = torch.randint(-2**31, 2**31 - 1, (args.n_elements, ), dtype=torch.int32, device="npu")
        d = torch.tensor([97], dtype=torch.int32, device="npu")
        out = torch.zeros(args.n_elements, dtype=torch.int32, device="npu")
    else:
        x = torch.rand(args.n_elements, dtype=torch.float32, device="npu") + 1.5
        d = torch.tensor([1.0], dtype=torch.float32, device="npu")
        out = torch.zeros(args.n_elements, dtype=torch.float32, device="npu")
    n_blocks = (args.n_elements + args.block_size - 1) // args.block_size
    cores = int(driver.active.utils.get_device_properties(torch.npu.current_device())["num_vectorcore"])
    grid = args.grid if args.grid > 0 else min(n_blocks, cores)
    compile_mode = "simd_simt" if args.route == "auto" else args.route
    forced = os.environ.get("FORCE_ROUTE", "").strip()
    if forced:
        compile_mode = forced
    def launch() -> None:
        target_op_kernel[(grid, )](x, d, out, args.n_elements, n_blocks,
            BLOCK_SIZE=args.block_size, OP=opid, UNSIGNED=bool(args.unsigned), CHAIN=args.chain, FORM=(0 if args.form == "plain" else (2 if args.form == "nomod" else 1)), PARALLEL=4,
            num_warps=args.num_warps, compile_mode=compile_mode, superblock_factor=args.factor,
            logical_program_count_hint=n_blocks, physical_vector_core_count_hint=grid,
            auto_simt_scope_mode="auto" if args.route == "auto" else "off",
            auto_simt_scope_dump=str(args.report) if args.report else "")
    launch(); torch.npu.synchronize()
    for _ in range(args.warmup): launch()
    torch.npu.synchronize()
    samples = []
    for _ in range(args.repeats):
        b = torch.npu.Event(enable_timing=True); e = torch.npu.Event(enable_timing=True)
        b.record()
        for _ in range(args.batch): launch()
        e.record(); torch.npu.synchronize()
        samples.append(float(b.elapsed_time(e)) * 1000.0 / args.batch)
    samples.sort()
    prof = profile_kernel(launch, args.profile_dir, "target_op_kernel") if args.profile_dir else None
    print(json.dumps({"case": "%s%s_c%d" % (args.op, "_uns" if args.unsigned else "", args.chain),
        "route_requested": args.route, "compile_mode": compile_mode,
        "forced_route": os.environ.get("FORCE_ROUTE", ""),
        "grid": grid, "n_blocks": n_blocks, "block_size": args.block_size,
        "num_warps": args.num_warps, "chain": args.chain, "ilp": 4,
        "elapsed_us": {"median": statistics.median(samples), "minimum": samples[0]},
        "report": str(args.report) if args.report else None, "profiler": prof}, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
