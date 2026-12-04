"""Triton-origin contiguous read/write windows, with hardware clocks inserted in backend IR."""
import argparse
import json
import hashlib
import os
import re
import subprocess
from pathlib import Path

import acl
import torch
import torch_npu
import triton
import triton.language as tl
from triton.backends.ascend import compiler


@triton.jit
def clock51():
    return tl.inline_asm_elementwise('MOV $0, SYS_CNT', '=l,~{memory}', [],
                                     dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def window51(X, Y, CHECK, TIME, BLOCK: tl.constexpr, READ: tl.constexpr, WRITE: tl.constexpr,
             SIMD: tl.constexpr):
    pid = tl.program_id(0)
    addr = pid * BLOCK + tl.arange(0, BLOCK)
    tl.debug_barrier()
    start = tl.full((), 37013, tl.int64) if SIMD else clock51()
    if not SIMD:
        # Make the start clock a scheduling dependency. The nonzero clock selects the original address.
        addr += tl.where(start != 0, 0, 1)
    if READ:
        value = tl.load(X + addr)
    if WRITE:
        if READ:
            tl.store(Y + addr, value)
        else:
            tl.store(Y + addr, tl.full((BLOCK,), -17, tl.float32))
    tl.debug_barrier()
    stop = tl.full((), 37019, tl.int64) if SIMD else clock51()
    if READ and not WRITE:
        if not SIMD:
            value = tl.where(stop > start, value, 0)
        tl.store(CHECK + addr, value)
    if SIMD:
        tl.store(TIME + pid * 16, start)
        tl.store(TIME + pid * 16 + 1, stop)
    else:
        tl.store(TIME + pid * 16, stop - start)


def install_clocks(mode, out, *, group=False):
    options = compiler.get_common_bishengir_compile_options
    compiler.get_common_bishengir_compile_options = lambda meta: [
        '--target=' + acl.get_soc_name() if opt == '--target=Ascend950' else opt for opt in options(meta)]
    orig = subprocess.run

    def run(args, *pos, **kwargs):
        if not isinstance(args, (tuple, list)) or not str(args[0]).endswith('bishengir-compile') or '--help' in args:
            return orig(args, *pos, **kwargs)
        path = Path(args[1])
        ir = path.read_text()
        before = ir
        if mode == 'simd':
            assert ir.count('gpu.barrier') >= 1 if group else ir.count('gpu.barrier') in (1, 2)
            if ir.count('gpu.barrier') == 1:
                ir = ir.replace('gpu.barrier', 'gpu.barrier\n    gpu.barrier')
            fills = []
            for idx, marker in enumerate((37013, 37019)):
                value = re.search(r'(%\w+) = arith.constant '+str(marker)+r' : i64', ir)[1]
                fill = re.search(r'^.*linalg.fill ins\('+value+r' : i64\).+$', ir, re.M)[0]
                ir = ir.replace(fill, '')
                newvalue = '%late' + str(marker)
                fills.append(fill.replace(value, newvalue))
                at = list(re.finditer('gpu.barrier', ir))[0 if idx==0 else -1].end()
                text = '\n    '+newvalue+' = llvm.inline_asm has_side_effects asm_dialect = att "MOV $0, SYS_CNT", "=l,~{memory}" : () -> i64'
                if idx == 1:
                    text += '\n'+'\n'.join(fills)
                ir = ir[:at]+text+ir[at:]
        else:
            pattern = r'tt.elementwise_inline_asm "MOV \$0, SYS_CNT" \{constraints = "=l,~\{memory\}", packed_element = 1 : i32, pure = false\} -> i64'
            ir, n = re.subn(pattern, 'ascend_dpx.clock64', ir)
            assert n == 2, n
        path.write_text(ir)
        out.mkdir(parents=True, exist_ok=True)
        (out/'before.mlir').write_text(before)
        (out/'clock.mlir').write_text(ir)
        (out/'argv.json').write_text(json.dumps(args))
        if group and mode=='simt_only' and '--num-warps=1' in args:
            from w1_lowering import compile_w1
            os.environ['LDST_W1_LATE_FENCE']='1'
            return compile_w1(args,orig,kwargs,out)
        return orig(args, *pos, **kwargs)
    subprocess.run = run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['simd','simt_only'])
    parser.add_argument('direction',choices=['load','store','copy'])
    parser.add_argument('--grid', type=int, default=56)
    parser.add_argument('--block', type=int, default=128)
    parser.add_argument('--ops',type=int,default=1)
    args = parser.parse_args()
    out = Path('results/triton51/strict') / f'{args.mode}_{args.direction}_{args.block}'
    if args.ops!=1:
        out=Path('results/triton51/packed')/f'{args.mode}_{args.direction}_{args.block}x{args.ops}'
    out.mkdir(parents=True, exist_ok=True)
    install_clocks(args.mode, out)
    torch.npu.set_device(0)
    n = args.grid * args.block * args.ops
    src = torch.arange(n, dtype=torch.float32).npu()
    dst = torch.full_like(src, -1)
    check = torch.full_like(src, -1)
    time = torch.full((args.grid*16,), -1, dtype=torch.int64, device='npu')
    call = (src, dst, check, time, args.block, args.direction != 'store', args.direction != 'load', args.mode == 'simd')
    program=window51
    if args.ops!=1:
        from triton51_packed import packed51
        program=packed51
        call+= (args.ops,)
    k = program[(args.grid,)](*call, compile_mode=args.mode, num_warps=4, superblock_factor=1)
    torch.npu.synchronize()
    assert k.metadata.auto_blockify_enabled
    for key in ('source','ttir','ttadapter'):
        if key in k.asm:
            (out/key).write_text(k.asm[key])
    (out/'kernel.o').write_bytes(k.kernel)
    (out/'metadata.txt').write_text(str(k.metadata))
    if args.direction == 'load':
        assert torch.equal(check.cpu(), src.cpu())
    else:
        expected = src.cpu() if args.direction == 'copy' else torch.full((n,), -17.)
        assert torch.equal(dst.cpu(), expected)
    ts = time.cpu().view(args.grid,16)
    delta = ts[:,1] - ts[:,0] if args.mode=='simd' else ts[:,0]
    assert torch.all(delta > 0), delta
    record = dict(binary_sha256=hashlib.sha256(k.kernel).hexdigest(), grid=args.grid,
                  clock_window=delta.tolist(), triton=triton.__file__, card=os.getenv('ASCEND_RT_VISIBLE_DEVICES'))
    (out/f'witness_g{args.grid}.json').write_text(json.dumps(record))
    print(out, record['binary_sha256'], flush=True)


if __name__ == '__main__':
    main()
