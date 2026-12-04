"""Remeasure direct-address geometries from the native inventory with a real Triton program."""
import argparse
import csv
import gzip
import fcntl
from contextlib import contextmanager
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import traceback
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tests'))
os.environ['TASK_QUEUE_ENABLE']='0'
import torch
import torch_npu
import triton
import triton51_window
from triton51_groups import group51
from audit_triton51 import audit
from triton51_controls import controls
from clean52 import geometry

FIELDS=('reads','writes','ordering','bytes','grid','inner','outer','rounds','iter_addr','pitch_kind')
DT={'f32':torch.float32,'f16':torch.float16,'bf16':torch.bfloat16,'f64':torch.float64,
    'i64':torch.int64,'i32':torch.int32,'i16':torch.int16,'i8':torch.int8}
WIDTH={name:typ.itemsize for name,typ in DT.items()}


def check_type(p,mode):
    if mode=='simd':
        return DT[p['dtype']]
    return torch.int32 if WIDTH[p['dtype']]==8 else torch.int64


def source_geometry(file,row):
    family=file.parent.parent.name
    row=dict(row)
    if family=='strict46':
        count=row['ops']
        row.update(reads=count if row['direction']=='load' else '0',
                   writes=count if row['direction']=='store' else '0',ordering='free',
                   inner='adjacent',outer='separate',iter_addr='reuse',rounds=1,pitch_kind='packed')
    if family=='mixed48':
        row.update(rounds=1,iter_addr='reuse',pitch_kind='fixed')
        if file.parent.name=='streams':
            layout=row['input_layout']
            row.update(inner='independent' if layout=='separate' else layout,outer='separate',writes=1)
        else:
            layout=row.pop('layout')
            row.update(inner='adjacent',outer='half' if layout=='partial' else layout)
        row['protocol']={'streams':'dest','reuse_check':'repeat','warm_source_last':'dest_src',
                         'warm_destination_last':'src_dest'}.get(file.parent.name,'src')
    if family=='simt52' or ('dtype' in row and 'layout' in row):
        layout=row['layout']
        row.update(inner={'separate':'independent','packed':'adjacent','overlap':'half','gap':'gap'}[layout],
                   outer='separate',pitch_kind='packed')
    row['loop']=file.parent.name.startswith('loop_')
    row['family']=family
    return row

def parameters(row):
    r,w,o,b,g,inner,outer,trip,it,pitch_kind=(row[k] for k in FIELDS)
    r,w,b,g,trip=map(int,(r,w,b,g,trip))
    dtype=row.get('dtype','f32')
    width=WIDTH[dtype]
    stride,offset,step,pitch=geometry((r,w,o,b,g,inner,outer,trip,it,
                                     'packed' if pitch_kind=='grid_stride' else pitch_kind))
    if pitch_kind=='grid_stride':
        # Adjacent programs own adjacent blocks. The next round on the
        # same program advances past every program's block in this grid.
        span=b+(max(r,w)-1)*stride
        if inner=='independent' and max(r,w)<=4:
            span=b
        pitch=span
        step=g*span
    if row['family']=='mixed48':
        if row['inner']=='gap':stride=b+8192
        if row['outer']=='gap':offset=r*b+8192
        pitch=65536
    if 'layout' in row:
        stride={'packed':b,'overlap':b//2,'gap':b+256,'separate':0}[row['layout']]
        span=b+(max(r,w)-1)*stride
        step={'reuse':0,'next':span,'gap':span+1024}[it]
        pitch=span+(trip-1)*step
    mask=row.get('masking','none')
    valid=b//width
    return dict(reads=r,writes=w,order=o,dtype=dtype,block=triton.next_power_of_2(valid),
                valid={'none':valid,'all':valid,'prefix':valid//2,'tail':max(1,valid-3)}[mask],
                mask=mask!='none' or valid.bit_count()!=1,grid=g,rounds=trip,independent=inner=='independent',
                offset=-1 if outer=='separate' else offset//width,stride=stride//width,
                step=step//width,pitch=pitch//width,loop=row.get('loop',False) or trip>1,
                warps=int(row.get('warps',4)),factor=int(row.get('factor',1)),protocol=row.get('protocol','repeat'))


def constants(p,mode):
    base=(p['block'],p['reads'],p['writes'],p['stride'],p['offset'],p['pitch'],p['step'],p['independent'],
          p['order'],p['mask'],p['loop'],mode=='simd',p.get('static_valid',0))
    return base+(p.get('stamp_warps',0),p.get('iteration_barrier',True))


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        yield


class CompileInputs:
    def __init__(self,p,mode):
        self.p=p
        self.mode=mode
        payload=DT[p['dtype']]
        self.x=[torch.empty(1,dtype=payload,device='npu') for _ in range(4)]
        self.y=[torch.empty_like(self.x[0]) for _ in range(4)]
        self.check=torch.empty(1,dtype=check_type(p,mode),device='npu')
        self.time=torch.empty(1,dtype=torch.int64,device='npu')
    def args(self,t):
        return (*self.x,*self.y,self.check,t,self.p['rounds'],self.p['valid'],*constants(self.p,self.mode))


class Inputs:
    def source_values(self,index,n,dtype,device='cpu'):
        values=torch.arange(n,dtype=torch.int32,device=device)
        p=self.p
        if (p['order'] in ('value','value_unfenced','sum') and p['writes']>1 and p['offset']<0 and not p['independent']
                and 0<p['stride']<p['valid']):
            # Two different lanes may store to one element between block barriers.
            # Give every legal writer the same bits while keeping distinct lane
            # values throughout the tile and the untouched destination sentinel.
            values=values%p['stride']
        return (values%61+index*3).to(dtype)

    def __init__(self,p,mode):
        self.p=p
        self.mode=mode
        g,b=p['grid'],p['block']
        max_offset=(g-1)*p['pitch']+(p['rounds']-1)*p['step']+max(0,p['offset'])
        max_offset+=max(0,max(p['reads'],p['writes'])-1)*p['stride']
        tile=max(p['pitch']*g,max_offset)+b+32
        typ=DT[p['dtype']]
        self.x=[self.source_values(i,tile,typ).npu() for i in range(4)]
        self.y=[torch.full_like(self.x[0],-91) for _ in range(4)]
        self.check=torch.full((b*g*max(1,p['reads'])*p['rounds']+32,),-91,device='npu',dtype=check_type(p,mode))
        self.time=torch.full(((2*p['stamp_warps'] if p.get('stamp_warps') else 16)*(g+1),),-1,dtype=torch.int64,device='npu')

    def args(self,time):
        p=self.p
        return (*self.x,*self.y,self.check,time,p['rounds'],p['valid'],*constants(p,self.mode))

    def reset(self):
        p=self.p
        if p['offset']>=0:
            for i,x in enumerate(self.x):
                x.copy_(self.source_values(i,x.numel(),x.dtype,'npu'))
        for y in self.y:
            y.fill_(-91)
        self.check.fill_(-91)
        self.time.fill_(-1)

    def expected(self):
        p=self.p
        x=[a.cpu() for a in self.x];y=[a.cpu() for a in self.y]
        check=self.check.cpu()
        touched_x=[torch.zeros_like(a,dtype=torch.bool) for a in x]
        touched_y=[torch.zeros_like(a,dtype=torch.bool) for a in y]
        for i in range(p['rounds']):
            offsets=(torch.arange(p['grid'])[:,None]*p['pitch']+i*p['step']+torch.arange(p['valid']))
            values=[]
            for j in range(p['reads']):
                pos=offsets+(j//4*4 if p['independent'] else j)*p['stride']
                value=x[j%4 if p['independent'] else 0][pos].clone()
                values.append(value)
                checkpos=(torch.arange(p['grid'])[:,None]*p['rounds']+i)*p['reads']*p['block']+j*p['block']+torch.arange(p['block'])
                full=torch.zeros((p['grid'],p['block']),dtype=x[0].dtype)
                full[:,:p['valid']]=value
                if p.get('static_valid',0)<0:
                    check[checkpos[:,:p['valid']]]=full[:,:p['valid']].to(check.dtype)
                else:
                    check[checkpos]=full.to(check.dtype)
            for j in range(p['writes']):
                if p['offset']>=0:
                    v=x[0];touched=touched_x[0];pos=offsets+p['offset']+j*p['stride']
                elif p['independent']:
                    v=y[j%4];touched=touched_y[j%4];pos=offsets+j//4*4*p['stride']
                else:
                    v=y[0];touched=touched_y[0];pos=offsets+j*p['stride']
                touched[pos]=True
                if p['order']=='sum':
                    v[pos]=sum(values[1:],values[0])
                elif p['order'] in ('value','value_unfenced'):
                    v[pos]=values[j%p['reads']]
                else:
                    v[pos]=-17
        return x,y,check,touched_x,touched_y


def prepare(root,mode,p,data,*,kernel=None):
    argv=data.args(data.time)
    opts=dict(compile_mode=mode,num_warps=p['warps'],superblock_factor=p['factor'],logical_program_count_hint=p['grid'])
    request=root/'hints'/str(p['grid'])
    os.environ['TRITON_CACHE_DIR']=str(root/'cache')
    run=subprocess.run
    getopts=triton51_window.compiler.get_common_bishengir_compile_options
    old_ttir=triton51_window.compiler.make_ttir
    if p.get('static_valid',0)<0:
        from triton.compiler.compiler import parse
        def exact_module(mod,metadata,options):
            frontend=old_ttir(mod,metadata,options)
            raw=str(frontend)
            root.mkdir(parents=True,exist_ok=True)
            (root/'frontend.ttir').write_text(raw)
            padded=p['block'];extent=p['valid']
            rewritten=raw.replace(f'tensor<{padded}x',f'tensor<{extent}x')
            rewritten,count=re.subn(r'(tt.make_range \{end = )'+str(padded)+r'( : i32, start = 0)',lambda m:m[1]+str(extent)+m[2],rewritten)
            assert count>=1 and rewritten!=raw,(padded,extent)
            actual=root/'exact.ttir'
            actual.write_text(rewritten)
            return parse(str(actual),'ttir',frontend.context)
        triton51_window.compiler.make_ttir=exact_module
    try:
        triton51_window.install_clocks(mode,request,group=True)
        fn=group51 if kernel is None else kernel
        k=fn.warmup(*argv,grid=(p['grid'],),**opts)
    finally:
        subprocess.run=run
        triton51_window.compiler.make_ttir=old_ttir
        triton51_window.compiler.get_common_bishengir_compile_options=getopts
    assert k.metadata.auto_blockify_enabled and k.metadata.logical_program_count_hint==p['grid']
    if mode=='simt_only':
        assert k.metadata.num_warps==p['warps'] and k.metadata.superblock_factor==p['factor']

    request.mkdir(parents=True,exist_ok=True)
    expected=hashlib.sha256(k.kernel).hexdigest()
    saved=root/'witness.o'
    if saved.exists() and hashlib.sha256(saved.read_bytes()).hexdigest()!=expected:
        root=root/(mode+'_'+expected[:20])
    root.mkdir(parents=True,exist_ok=True)
    (request/'actual.json').write_text(json.dumps(dict(logical_program_count_hint=p['grid'],
        actual_jit_elf=expected,artifact=str(root),packed=k.packed_metadata),default=str))
    if not (root/'timed_ir/manifest.json').exists():
        import shutil
        for name in ('clock.mlir','argv.json','before.mlir'):
            if (request/name).exists(): shutil.copyfile(request/name,root/name)
        if (request/'lowering').exists() and not (root/'lowering').exists():
            (root/'lowering').symlink_to(request/'lowering',target_is_directory=True)
        (root/'group.json').write_text(json.dumps(p,indent=2))
        for stage in ('source','ttir','ttadapter'):
            if stage in k.asm:(root/stage).write_text(k.asm[stage])
        (root/'metadata.txt').write_text(str(k.metadata))
        (root/'witness.o').write_bytes(k.kernel)
        (root/'kernel.o').write_bytes(k.kernel)
        audit(root)
        controls(root)
    def load(path):
        inst=type(k)(k.src,k.metadata_group,k.hash)
        inst.kernel=path.read_bytes()
        return inst
    records=json.loads((root/'timed_ir/manifest.json').read_text())
    bins={v:load(root/'timed_ir'/(v+'.exec.o')) for v in records if v!='all_sites'}
    assert all(hashlib.sha256(t.kernel).hexdigest()==records[v]['sha256'] for v,t in bins.items())
    return k,bins,root


def program_window(stamps, mode, warps):
    if not warps:
        return stamps[...,1]-stamps[...,0] if mode=='simd' else stamps[...,0]
    pairs=stamps.unflatten(-1,(warps,2))
    duration, end=pairs[...,0],pairs[...,1]
    assert (duration>0).all() and (end!=-1).all()
    start=end-duration
    relative=start-start[...,:1]
    return (relative+duration).amax(dim=-1)-relative.amin(dim=-1)


def collect(out,mode,p,ref,bins,batches,reps,*,data=None,paired_warmup=False,record_warp_batch=None):
    if data is None:
        data=Inputs(p,mode)
    if paired_warmup:
        def duplicate_active():
            clone=type(ref)(ref.src,ref.metadata_group,ref.hash)
            clone.kernel=bins['active'].kernel
            return clone
        primer=duplicate_active()
        bins={**bins,'identical':duplicate_active()}
    g=p['grid']
    warps=p.get('stamp_warps',0)
    slots=2*warps if warps else 16
    def launch(k,t):
        k[(g,1,1)](*data.args(t))
    for name,k in [('witness',ref),*bins.items()]:
        data.reset()
        expect_x,expect_y,expect_check,touched_x,touched_y=data.expected()
        launch(k,data.time)
        torch.npu.synchronize()
        t=data.time.cpu().view(-1,slots)
        window=program_window(t[:g],mode,warps)
        assert (window>0).all() and (t[g:]==-1).all(),(name,'ticks')
        q=data.check.cpu()
        assert torch.equal(q,expect_check) if name=='witness' else (q==-91).all(),(name,'check')
        if name in ('witness','active','identical') or name=='write' and p['order'] not in ('value','value_unfenced','sum'):
            assert all(torch.equal(x.cpu(),a) for x,a in zip(data.x,expect_x)),(name,'in-place output')
            assert all(torch.equal(y.cpu(),a) for y,a in zip(data.y,expect_y)),(name,'destination')
        else:
            # A write-only value-dependent control has no defined payload after NOPing
            # the load. Check every byte outside its destination against the sentinel.
            for y,covered in zip(data.y,touched_y):
                value=y.cpu()
                if name=='write':
                    value=value[~covered]
                assert (value==-91).all(),(name,'destination bounds')
            for i,(x,covered) in enumerate(zip(data.x,touched_x)):
                value=x.cpu()
                original=data.source_values(i,x.numel(),x.dtype)
                if name=='write':
                    value,original=value[~covered],original[~covered]
                assert torch.equal(value,original),(name,'source bounds')
    data.reset()
    conditioning=data.x[0].clone() if p['protocol']!='repeat' else None
    names=list(bins)
    times=torch.empty((reps,len(names),g*slots),dtype=torch.int64,device='npu')
    rng=random.Random(5153)
    metrics=defaultdict(list)
    with gzip.open(out/'pids.jsonl.gz','wt',compresslevel=1) as raw:
        for batch in range(batches):
            for rep in range(reps):
                order=list(enumerate(names));rng.shuffle(order)
                for slot,name in order:
                    if p['protocol']=='repeat':
                        launch(primer if paired_warmup else bins['active'],data.time)
                        if paired_warmup:
                            launch(bins[name],data.time)
                    else:
                        if paired_warmup:
                            launch(bins[name],data.time)
                        for buf in p['protocol'].split('_'):
                            (data.x[0] if buf=='src' else data.y[0]).copy_(conditioning)
                    launch(bins[name],data.time)
                    times[rep,slot].copy_(data.time[:g*slots])
            cpu=times.cpu().view(reps,len(names),g,slots)
            if record_warp_batch is not None:
                record_warp_batch(batch, names, cpu.unflatten(-1, (warps, 2)))
                continue
            a=program_window(cpu,mode,warps)
            assert (a>0).all()
            raw.write(json.dumps([batch,names,a.tolist()],separators=(',',':'))+'\n')
            for j,name in enumerate(names):
                # A write-only value-dependent control has an unspecified payload,
                # but its issued stores and clock window are still measurable.
                if name in ('active', 'read', 'write'):
                    metrics[name].append(median((a[:,j,:]-a[:,names.index('empty'),:]).max(dim=1).values.tolist()))
            if paired_warmup:
                same=a[:,names.index('active'),:]-a[:,names.index('identical'),:]
                metrics['active_minus_identical'].append(median(same.max(dim=1).values.tolist()))
            if 'matched_empty' in names:
                strict=a[:,names.index('active'),:]-a[:,names.index('matched_empty'),:]
                metrics['active_minus_matched_empty'].append(median(strict.max(dim=1).values.tolist()))
    if record_warp_batch is not None:
        return
    temporary=out/'summary.partial.json'
    temporary.write_text(json.dumps({s:{'net_ticks':median(v),'batches':v} for s,v in metrics.items()}))
    temporary.replace(out/'summary.json')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--mode',required=True,choices=['simd','simt_only'])
    parser.add_argument('--limit',type=int)
    parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--nonpower',choices=['defer','tail','ir'],default='defer')
    parser.add_argument('--key-filter',default='')
    parser.add_argument('--warp-envelope',action='store_true')
    args=parser.parse_args()
    torch.npu.set_device(0)
    mode=args.mode
    if args.warp_envelope and mode!='simt_only':parser.error('--warp-envelope requires SIMT')
    base=ROOT/'results/triton51/groups'
    jobs=defaultdict(list)
    over_limit=set()
    for row in csv.DictReader(args.source.open()):
        row=source_geometry(args.source,row)
        p=parameters(row)
        if row.get('iteration_barrier')=='0':
            p['iteration_barrier']=False
        if mode=='simt_only' and p['warps']*32*p['factor']>2048:
            over_limit.add((p['warps'],p['factor']))
            continue
        nonpower=int(row['bytes']).bit_count()!=1
        if args.nonpower=='defer' and nonpower or args.nonpower!='defer' and not nonpower:
            continue
        if nonpower:
            assert row.get('masking','none')=='none'
            p['static_valid']=p['valid'] if args.nonpower=='tail' else -p['valid']
            p['mask']=args.nonpower=='tail'
        if args.warp_envelope:
            p['stamp_warps']=p['warps']
        key=json.dumps({k:v for k,v in p.items() if k not in ('grid','rounds','valid') and (k!='protocol' or v!='repeat')},sort_keys=True)
        if args.key_filter and args.key_filter not in key:continue
        jobs[key].append(p)
    collection=base/('paired_warp_span' if args.warp_envelope else 'paired_v3')/('exact_unmasked_ir' if args.nonpower=='ir' else 'by_device')
    source_dir=collection/('card'+os.environ['ASCEND_RT_VISIBLE_DEVICES'])/args.source.parent.parent.name/args.source.parent.name/mode
    source_dir.mkdir(parents=True,exist_ok=True)
    if over_limit:
        (source_dir/'launch_bound.json').write_text(json.dumps(dict(limit_threads=2048,
            excluded_warp_factor_pairs=sorted(over_limit))))
    count=0
    assert 0<=args.shard<args.shards
    for key,points in sorted(jobs.items()):
        h=hashlib.sha256(key.encode()).hexdigest()[:20]
        if int(h,16)%args.shards!=args.shard:continue
        art=base/'binaries'/('simd_' if mode=='simd' else 'simt_')/h
        # Naming the execution mode is also used by the native instruction verifier.
        art=art.parent/(('simd_' if mode=='simd' else 'simt_check64_')+h)
        prepared={}
        for p in points:
            dest=source_dir/(h+f"_g{p['grid']}_t{p['rounds']}_v{p['valid']}")
            if (dest/'summary.json').exists():continue
            if os.environ.get('LOADSTORE_BUDGETED')=='1':
                from loadstore_budget import wait_for_headroom
                wait_for_headroom()
            dest.mkdir(parents=True,exist_ok=True)
            (dest/'parameters.json').write_text(json.dumps(dict(**p,device=os.environ['ASCEND_RT_VISIBLE_DEVICES'],source=str(args.source),binary_dir=str(art))))
            try:
                if p['grid'] not in prepared:
                    with exclusive(art/'prepare.lock'):
                        ref,strict,actual_art=prepare(art,mode,p,CompileInputs(p,mode))
                        from triton56_slots import build
                        manifest=actual_art/'slot_ir/manifest.json'
                        slots=json.loads(manifest.read_text()) if manifest.is_file() else build(actual_art,mode=='simd')
                        bins={'matched_empty':strict['empty']}
                        for tag,record in slots.items():
                            k=type(ref)(ref.src,ref.metadata_group,ref.hash)
                            k.kernel=Path(record['elf']).read_bytes()
                            assert hashlib.sha256(k.kernel).hexdigest()==record['sha256']
                            bins[tag]=k
                        prepared[p['grid']]=ref,bins,actual_art
                ref,bins,actual_art=prepared[p['grid']]
                (dest/'parameters.json').write_text(json.dumps(dict(**p,logical_program_count_hint=p['grid'],
                    device=os.environ['ASCEND_RT_VISIBLE_DEVICES'],source=str(args.source),binary_dir=str(actual_art))))
                with exclusive(base/('sample-device-'+os.environ['ASCEND_RT_VISIBLE_DEVICES']+'.lock')):
                    if not (dest/'summary.json').exists():
                        collect(dest,mode,p,ref,bins,5,11,paired_warmup=True)
                print('verified',dest.name,flush=True)
            except Exception:
                (dest/'error.txt').write_text(traceback.format_exc())
                print('excluded',dest.name,traceback.format_exc().splitlines()[-1][:180],flush=True)
                break
            count+=1
            if args.limit is not None and count>=args.limit:return


if __name__=='__main__':
    main()
