"""Paired device measurements for the globally clean SIMD straight-line and loop probes."""
import argparse
import ctypes as ct
import csv
import gzip
import hashlib
import itertools
import json
import os
from collections import defaultdict
from pathlib import Path
import random
from statistics import median

os.environ['TASK_QUEUE_ENABLE']='0'
import numpy as np
import torch
import torch_npu

ROOT=Path(__file__).resolve().parents[1]/'results/clean52'
FIELDS=['reads','writes','ordering','bytes','grid','inner','outer','rounds','iter_addr','pitch_kind']
class Args(ct.Structure):
    _fields_=[('ptrs',ct.c_void_p*10),('ints',ct.c_int*5)]

def geometries(part,split):
    hold=split.startswith('blind')
    sizes=([160,352,576,1152,3072,6144] if hold else [64,96,128,224,256,384,512,768,1024,1536,2048,4096,8192])
    grids=([3,11,37,55,79,103] if hold else [1,2,4,7,16,28,56,57,84,112])
    counts=[1,3,5,6] if hold else [1,2,3,4,6,8]
    if part=='pure':
        forms=[(n,0,'free') for n in counts]+[(0,n,'free') for n in counts]
    elif part=='mixed':
        ratios=[(1,1),(2,1),(3,1),(2,3)] if hold else [(1,1),(2,1),(1,2),(2,2),(4,1),(3,2),(4,2)]
        forms=[(*v,o) for v in ratios for o in ('free','fenced','value')]
    else:
        forms=[(1,0,'free'),(0,1,'free'),(2,0,'free'),(0,2,'free'),(2,1,'free'),(2,1,'value')]
        sizes=[160,576,3072] if hold else [128,512,2048]
        grids=[3,37,79] if hold else [1,8,28,56]
    if split in ('expand2','blind2','blind2_repeat'):
        confirm = split.startswith('blind')
        grids = [5,9,17,31,47,61,77,97] if confirm else [1,2,3,4,6,7,8,10,12,15,21,28,35,49,56,57,63,71,84,99,112]
        sizes = [192,288,416,544,864,1184,1664,2304,3328,4608,6656,7680] if confirm else [
            *range(64,1025,32),*range(1088,2049,64),*range(2176,4097,128),*range(4352,8193,256)]
        if part=='pure':
            forms=[(n,0,'free') for n in (1,2,3,4,5,6,8)]+[(0,n,'free') for n in (1,2,3,4,5,6,8)]
        elif part=='mixed':
            forms=[(r,w,o) for r,w in [(1,1),(2,1),(1,2),(2,2),(4,1),(3,2),(3,1),(2,3),(4,2)] for o in ('free','fenced','value')]
        result=set()
        rng=random.Random(527310+int(confirm))
        inner_options=['adjacent','repeat','half','gap','independent']
        for r,w,o in forms:
            for j in range(90 if confirm else (600 if part=='pure' else 900)):
                b=rng.choice(sizes);g=rng.choice(grids)
                inner=rng.choice(inner_options) if max(r,w)>1 and j%3!=0 else 'adjacent'
                outer='separate' if not r*w or j%3==0 else rng.choice(['separate','adjacent','gap']+(['exact','half'] if o!='free' else []))
                if outer!='separate' and inner=='independent': inner='adjacent'
                pitch=rng.choice(['packed','fixed'])
                t=1 if part!='loop' else rng.choice([1,2,3,4,6,8,12] if not confirm else [2,5,7,10])
                it=rng.choice(['reuse','next','gap']) if t>1 else 'reuse'
                result.add((r,w,o,b,g,inner,outer,t,it,pitch))
        return sorted(result)
    result=[]
    rng=random.Random(5277+int(hold))
    for r,w,o in forms:
        geom=list(itertools.product(sizes,grids));rng.shuffle(geom)
        for j,(b,g) in enumerate(geom):
            # Cover all pure tightly packed work, and sample remaining factor combinations separately.
            ordinals=[('adjacent','separate',1,'reuse','packed')]
            if max(r,w)>1:
                inner=('gap','repeat','half','independent')[j%4]
                ordinals.append((inner,'separate',1,'reuse','fixed'))
            if r and w:
                outer=['adjacent','gap']+(['exact','half'] if o!='free' else [])
                ordinals.append(('adjacent',outer[j%len(outer)],1,'reuse','fixed'))
            if part=='loop':
                ordinals=[('adjacent','separate',t,layout,'packed') for t in ([2,5] if hold else [1,3,8]) for layout in ('reuse','next','gap')]
            for v in ordinals:
                result.append((r,w,o,b,g,*v))
    return sorted(set(result))

def geometry(k):
    r,w,o,b,g,inner,outer,rounds,iteration,kind=k
    stride={'adjacent':b,'gap':b+1024,'repeat':0,'half':b//2,'independent':b}[inner]
    def extent(n):
        if not n:return 0
        if inner=='independent':return (1+4*((n-1)//4))*b
        return (n-1)*stride+b
    read_extent,write_extent=extent(r),extent(w)
    output_start={'separate':0,'adjacent':read_extent,'exact':0,'half':b//2,'gap':read_extent+2048}[outer]
    span=max(read_extent,output_start+write_extent)
    step={'reuse':0,'next':span,'gap':span+1024}[iteration]
    pitch=span+(rounds-1)*step
    if kind=='fixed':pitch=max(65536,pitch)
    return stride,output_start,step,pitch

def sample(part,split):
    output=ROOT/(part+'_'+split)
    output.mkdir(exist_ok=False)
    os.chdir(ROOT)
    api=ct.CDLL(str(ROOT/'launch.so'))
    api.register_probe.argtypes=[ct.c_int,ct.c_char_p]
    api.launch_case.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int]
    torch.npu.set_device(0)
    stream=torch.npu.current_stream().npu_stream
    ids={}
    for i,m in enumerate(json.loads((ROOT/(part+'_manifest.json')).read_text())):
        name=m['name']
        assert hashlib.sha256(Path(name+'.o').read_bytes()).hexdigest()==m['sha']
        assert api.register_probe(i,name.encode())==0
        ids[m['r'],m['w'],m['order'],m['variant']]=i
    points=geometries(part,split)
    if split.startswith('smoke'):
        points=[(r,w,o,512,56,'adjacent','separate',3 if part=='loop' else 1,'reuse','packed') for r,w,o in sorted({k[:3] for k in points})]
    (output/'design.json').write_text(json.dumps(points))
    capacity=max(geometry(k)[3]*k[4] for k in points)//4+128
    max_check=max(k[0]*k[3]*k[4] for k in points)//4+128
    gmax=max(k[4] for k in points)
    runs=5; batches=5
    src=[torch.arange(capacity,device='npu',dtype=torch.float32)+4096*i for i in range(4)]
    dst=[torch.full_like(src[0],-910.) for i in range(4)]
    check=torch.full((max_check,),-910.,device='npu')
    times=torch.empty((runs,4,gmax,8),device='npu',dtype=torch.int64)
    warm_time=torch.empty((gmax,8),device='npu',dtype=torch.int64)
    def addresses(k):
        r,w,o,b,g,inner,outer,rounds,iteration,kind=k
        stride,off,step,pitch=geometry(k)
        xs=[(src[i if inner=='independent' else 0],0 if inner=='independent' else i*stride) for i in range(4)]
        ys=[((dst[i if inner=='independent' else 0] if outer=='separate' else src[0]),off+(0 if inner=='independent' else i*stride)) for i in range(4)]
        ptrs=[a.data_ptr()+ofs for a,ofs in xs+ys]+[check.data_ptr(),warm_time.data_ptr()]
        return Args((ct.c_void_p*10)(*ptrs),(ct.c_int*5)(b,stride,pitch,rounds,step)),xs,ys
    def launch(k,v,args,tickptr):
        args.ptrs[9]=tickptr
        status=api.launch_case(ids[*k[:3],v],k[4],stream,ct.byref(args),ct.sizeof(args))
        assert status==0,(k,v,status)
    # A full non-overlapping numerical witness for each machine program; no read witness DMA in timed .text.
    for r,w,o in sorted({k[:3] for k in points}):
        k=(r,w,o,128,1,'adjacent','separate',3 if part=='loop' else 1,'next','packed')
        arg,xs,ys=addresses(k)
        stride,off,step,pitch=geometry(k)
        expected=torch.full((pitch//4+8,),-910.,device='npu')
        for it in range(k[7]):
            for j in range(w):
                idx=(it*step+j*stride)//4
                ref=(it*step+(j%r)*stride)//4 if o=='value' else 0
                expected[idx:idx+32]=src[0][ref:ref+32] if o=='value' else -17.
        for v in ('witness','both','none')+ (('read','write') if r and w else ()):
            check[:r*32+8].fill_(-910);dst[0][:len(expected)].fill_(-910)
            torch.npu.synchronize()
            launch(k,v,arg,warm_time.data_ptr())
            torch.npu.synchronize()
            correct=expected if v in ('both','witness','write') else torch.full_like(expected,-910.)
            if o=='value' and v=='write':
                correct=torch.where(expected!=-910.,-17.,expected)
            assert torch.equal(dst[0][:len(expected)],correct),(k,v,'output',dst[0][:8].tolist(),correct[:8].tolist())
            exp=torch.full((r*32+8,),-910.,device='npu')
            if v=='witness': exp[:r*32]=src[0][(k[7]-1)*step//4:(k[7]-1)*step//4+r*32]
            assert torch.equal(check[:len(exp)],exp),(k,v,'witness',check[:len(exp):8].tolist(),exp[::8].tolist())
    print('all shapes verified',len(points),'geometries',flush=True)
    saved_ptr=[[times[rep,idx].data_ptr() for idx in range(4)] for rep in range(runs)]
    sizestr=gmax*8
    rng=random.Random(52511+sum(map(ord,part+split)))
    values=defaultdict(list)
    with gzip.open(output/'pids.jsonl.gz','xt',compresslevel=1) as raw:
        for batch in range(batches):
            rng.shuffle(points)
            for k in points:
                g=k[4];args,xs,ys=addresses(k)
                variants=['none','both']+(['read','write'] if k[0] and k[1] else [])
                seq=list(range(len(variants)))
                for rep in range(runs):
                    rng.shuffle(seq)
                    for idx in seq:
                        launch(k,'both',args,warm_time.data_ptr())
                        launch(k,variants[idx],args,saved_ptr[rep][idx])
                arr=times[:,:len(variants),:g,0].cpu().numpy()
                assert arr.min()>0,(k,arr.min())
                diff=(arr[:,1:]-arr[:,:1]).max(axis=2)
                values[k].append(np.median(diff,axis=0))
                raw.write(json.dumps([batch,k,variants,arr.tolist()],separators=(',',':'))+'\n')
            raw.flush()
            print('batch',batch,len(points),flush=True)
    with (output/'points.csv').open('x') as f:
        w=csv.writer(f);w.writerow(FIELDS+['net','read_only','write_only','min_batch','max_batch'])
        for k,v in sorted(values.items()):
            a=np.array(v);cols=np.median(a,axis=0).tolist()
            w.writerow([*k,*cols,*(['',''] if len(cols)==1 else []),a[:,0].min(),a[:,0].max()])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('part');p.add_argument('split');args=p.parse_args()
    sample(args.part,args.split)
