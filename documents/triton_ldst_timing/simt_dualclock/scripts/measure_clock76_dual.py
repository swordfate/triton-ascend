"""Bracket the 075 grid-one SIMT routine with an AIV system counter in the same launch."""
import argparse
import csv
import json
import os
import random
import re
import subprocess
from pathlib import Path
from statistics import median

from audit_grid03 import template
from measure_clock75_simt import ROOT, ARCH, WARPS, load
from retest_triton51_groups import exclusive
from triton51_controls import controls

OPS = ('load', 'store')
TRIPS = (1, 4, 16)
TILE = 8


def compile_aiv_bracket(base, folder, grid, symbol):
    audit = folder / 'audit'
    audit.mkdir(parents=True)
    ir = (base / 'audit/captured.ll').read_text()
    vf, = re.findall(r'^  call simt_entry void [^\n]+', ir, re.M)
    assert re.search(rf'define dso_local void @{re.escape(symbol)}\((?:ptr addrspace\(1\) %\d+, ){{2}}ptr addrspace\(1\) %2,', ir)
    clock = r'call i64 asm sideeffect "BAR.ALL\0AMOV $0, SYS_CNT", "=l,~{memory}"()'
    wrapper = [f'  %aivstart = {clock}', vf, f'  %aivstop = {clock}']
    if grid > 1:
        block, = re.findall(r'(%\d+) = call i64 @llvm.hivm.GET.BLOCK.IDX\(\)', ir[:ir.index(vf)])
        wrapper.append(f'  %stampoff = mul i64 {block}, 16')
    for index, stamp in [(grid*2*WARPS, 'aivstart'), (grid*2*WARPS+1, 'aivstop')]:
        offset = str(index)
        if grid > 1:
            offset = f'%index{index}'
            wrapper.append(f'  {offset} = add i64 %stampoff, {index}')
        wrapper.extend([f'  %slot{index} = getelementptr i64, ptr addrspace(1) %2, i64 {offset}',
                        f'  store volatile i64 %{stamp}, ptr addrspace(1) %slot{index}, align 8'])
    llvm = folder / 'dual.ll'
    llvm.write_text(ir.replace(vf, '\n'.join(wrapper)))
    cmd = json.loads(template.read_text())
    cmd.remove('-fcce-is-aicore')
    m_ll = re.search(r'-cce-link-aicore-ll-module (\S+)',
                     (base / 'audit/upstream.log').read_text())
    # 37 的 bishengir-compile stderr 不含该标记：回退到本机 libdevice
    llmod = m_ll.group(1) if m_ll else \
        '/usr/local/python3.11.15/lib/python3.11/site-packages/triton/backends/ascend/lib/libdevice.10.bc'
    cmd[cmd.index('-cce-link-aicore-ll-module')+1] = llmod
    # 63→37 路径重映射（模板与 upstream.log 携带 63 的路径；37 用本机等价物）
    REMAP = {
        '/home/h00951476/task/numwarps-superblockfactor/triton-ascend/python':
            '/usr/local/python3.11.15/lib/python3.11/site-packages',
        '/home/h00951476/AscendNPU-IR/build/lib':
            '/home/c00946898/bishengir-install/lib',
        '/home/c00946898/task/numwarps-superblockfactor/triton-ascend/python':
            '/usr/local/python3.11.15/lib/python3.11/site-packages',
    }
    for i, a in enumerate(cmd):
        if isinstance(a, str):
            for k, v in REMAP.items():
                if k in a:
                    cmd[i] = a.replace(k, v)
    cmd[-1] = str(llvm)
    for flag, output in [('-S', audit/'native.s'), ('-emit-obj', folder/'kernel.o')]:
        args = cmd.copy()
        args[args.index('-emit-obj')] = flag
        args[args.index('-o')+1] = str(output)
        lg=open(str(args[args.index(chr(45)+chr(111))+1])+".log","w");subprocess.run(args, check=True, stdout=lg, stderr=lg)
    return folder/'kernel.o'


def dual_kernel(op, folder, grid=1):
    base = ROOT / f'results/clock75/simt_{grid}_{op}'
    compile_aiv_bracket(base, folder, grid, 'clock75_simt')
    (folder / 'group.json').write_bytes((base / 'group.json').read_bytes())
    controls(folder)
    asm = (folder / 'timed_ir/active.s').read_text()
    aiv, simt = asm.split('\n\t.simt\n')
    matched = re.findall(r'\bBAR.ALL\s*\n\s*MOV\s+X\d+, SYS_CNT', aiv)
    assert len(matched) == 2
    assert re.search(r'SYS_CNT.*?\bVF_SIMT\b.*?SYS_CNT', aiv, re.S)
    old = (base / 'timed_ir/active.s').read_text().split('\n\t.simt\n')[1]
    assert simt.split('.Lfunc_end1:')[0] == old.split('.Lfunc_end1:')[0], 'SIMT instructions changed'
    k = load(base, op, True)
    k.kernel = (folder/'timed_ir/active.exec.o').read_bytes()
    return k


def run(out):
    import torch
    import torch_npu
    import acl
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    assert acl.get_soc_name() == ARCH
    out.mkdir(parents=True, exist_ok=False)
    kernels = {op: dual_kernel(op, out/op) for op in OPS}
    count = max(TRIPS) * TILE
    inp = (torch.arange(count+16, dtype=torch.int32)%251).float().npu()
    dst = torch.empty_like(inp)
    check = torch.full((count+16,), -91, dtype=torch.int64, device='npu')

    def launch(op, n, ticks):
        kernels[op][(1, 1, 1)](inp if op=='load' else dst, check, ticks, n, op=='load', WARPS)

    for op in OPS:
        for n in TRIPS:
            dst.fill_(-91)
            t = torch.full((16,), -1, dtype=torch.int64, device='npu')
            launch(op, n, t)
            a = t.cpu().tolist()
            assert all(v>0 for v in a[:8:2]) and a[9]>a[8]>0 and a[10:]==[-1]*6
            expected = torch.full((count+16,), -91., dtype=torch.float)
            if op == 'store':
                expected[:n*TILE] = -17
            assert torch.equal(dst.cpu(),expected) and (check.cpu()==-91).all()
    rows = []
    cases = [(op, n) for op in OPS for n in TRIPS]
    with (out/'samples.jsonl').open('x') as stream:
        for batch in range(3):
            order = []
            rng = random.Random(76000+batch)
            for _ in range(7):
                seq = cases.copy()
                rng.shuffle(seq)
                order.extend(seq)
            stamps = torch.full((len(order),16), -1, dtype=torch.int64, device='npu')
            slots = stamps.unbind()
            torch.npu.synchronize()
            trace = out/f'trace{batch}'
            with torch_npu.profiler.profile(activities=[torch_npu.profiler.ProfilerActivity.NPU],
                    on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(trace))):
                for (op,n), t in zip(order,slots):
                    launch(op,n,t)
                torch.npu.synchronize()
            file, = trace.rglob('kernel_details.csv')
            with file.open() as f:
                tasks = [r for r in csv.DictReader(f) if 'clock75_simt' in r['Name']]
            assert len(tasks)==len(order)
            for i, ((op,n), t, task) in enumerate(zip(order,stamps.cpu().tolist(),tasks)):
                assert t[9]>t[8]>0 and all(v>0 for v in t[:8:2]) and -1 not in t[1:8:2] and t[10:]==[-1]*6
                assert int(task['Block Num'])==1 and float(task['Duration(us)'])>0
                row = dict(op=op, rounds=n, batch=batch, repeat=i//len(cases), stamps=t[:10],
                           inner_us=max(t[:8:2])/1650, outer_us=(t[9]-t[8])/1000, prof_us=float(task['Duration(us)']))
                rows.append(row)
                stream.write(json.dumps(row)+'\n')
            stream.flush()
    summary = []
    for op,n in cases:
        group = [r for r in rows if (r['op'],r['rounds'])==(op,n)]
        stats = {field:median(median(r[field] for r in group if r['batch']==b) for b in range(3)) for field in ('inner_us','outer_us','prof_us')}
        for f1,f2 in [('inner_us','outer_us'),('outer_us','prof_us')]:
            stats[f1+'_vs_'+f2+'_mape'] = sum(abs(r[f1]/r[f2]-1) for r in group)*100/len(group)
        summary.append(dict(op=op,rounds=n,n=len(group),**stats))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    card=os.environ['ASCEND_RT_VISIBLE_DEVICES']
    with exclusive(ROOT/'results/triton51/groups'/f'sample-device-{card}.lock'):
        run(args.out.resolve())
