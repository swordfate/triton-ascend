"""Compare per-block AIV and per-warp SIMT clocks with one profiled grid-56 launch."""
import argparse
import csv
import json
import os
import random
from pathlib import Path

import torch
import torch_npu
import acl
from measure_clock76_dual import ARCH, OPS, ROOT, TILE, TRIPS, WARPS, dual_kernel, exclusive

GRID = 56
INNER = GRID * 2 * WARPS
SLOTS = INNER + 16 * GRID
GUARD = 16


def decode(stamps):
    assert stamps[SLOTS:] == [-1] * GUARD
    duration = stamps[:INNER:2]
    start = stamps[INNER:SLOTS:16]
    stop = stamps[INNER+1:SLOTS:16]
    assert min(duration) > 0 and -1 not in stamps[1:INNER:2]
    assert all(y > x > 0 for x, y in zip(start, stop)), (start, stop)
    assert all(stamps[i] == -1 for i in range(INNER,SLOTS) if (i-INNER)%16 >= 2)
    return dict(inner_ticks=[max(duration[i:i+WARPS]) for i in range(0,len(duration),WARPS)],
                outer_us=[(y-x)/1000 for x,y in zip(start,stop)],
                aiv_span_us=(max(stop)-min(start))/1000)


def run(out):
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    assert acl.get_soc_name() == ARCH
    out.mkdir(parents=True, exist_ok=False)
    kernels = {op:dual_kernel(op, out/op, GRID) for op in OPS}
    pitch = max(TRIPS)*TILE
    count = GRID*pitch
    src = torch.empty(count+GUARD, dtype=torch.float32, device='npu')
    chunk = 1 << 20
    for off in range(0, src.numel(), chunk):
        end = min(src.numel(),off+chunk)
        src[off:end].copy_((torch.arange(off,end,dtype=torch.int32)%251).float())
    dst = torch.empty_like(src)
    check = torch.full((count+GUARD,),-91,dtype=torch.int64,device='npu')

    def launch(op,n,t):
        kernels[op][(GRID,1,1)](src if op=='load' else dst,check,t,n,op=='load',WARPS)

    cases = [(op,n) for op in OPS for n in TRIPS]
    for op,n in cases:
        dst.fill_(-91)
        t = torch.full((SLOTS+GUARD,),-1,dtype=torch.int64,device='npu')
        launch(op,n,t)
        decode(t.cpu().tolist())
        for off in range(0,dst.numel(),chunk):
            end = min(dst.numel(),off+chunk)
            index = torch.arange(off,end,dtype=torch.int32)
            expected = torch.full((end-off,),-91.)
            if op=='store':
                expected[(index<count)&(index%pitch<n*TILE)] = -17
            assert torch.equal(dst[off:end].cpu(),expected)
            assert (check[off:end].cpu()==-91).all()
    with (out/'samples.jsonl').open('x') as f:
        for batch in range(3):
            rng = random.Random(77000+batch)
            order = []
            for _ in range(7):
                seq = cases.copy()
                rng.shuffle(seq)
                order.extend(seq)
            stamps = torch.full((len(order),SLOTS+GUARD),-1,dtype=torch.int64,device='npu')
            slots = stamps.unbind()
            torch.npu.synchronize()
            trace = out/f'trace{batch}'
            with torch_npu.profiler.profile(activities=[torch_npu.profiler.ProfilerActivity.NPU],
                    on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(trace))):
                for (op,n),t in zip(order,slots):
                    launch(op,n,t)
                torch.npu.synchronize()
            file, = trace.rglob('kernel_details.csv')
            with file.open() as handle:
                tasks = [r for r in csv.DictReader(handle) if 'clock75_simt' in r['Name']]
            assert len(tasks)==len(order)
            for idx, ((op,n),t,task) in enumerate(zip(order,stamps.cpu().tolist(),tasks)):
                assert int(task['Block Num'])==GRID and float(task['Duration(us)'])>0
                row = dict(batch=batch,repeat=idx//len(cases),op=op,rounds=n,
                           prof_us=float(task['Duration(us)']),stamps=t[:SLOTS],**decode(t))
                f.write(json.dumps(row)+'\n')
            f.flush()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    with exclusive(ROOT/'results/triton51/groups'/f"sample-device-{os.environ['ASCEND_RT_VISIBLE_DEVICES']}.lock"):
        run(args.out.resolve())
