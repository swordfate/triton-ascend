"""Build a matched set of binaries starting at the LLVM IR of a real Triton kernel."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from audit_grid03 import objcopy, section, template

CC = '/usr/local/Ascend/cann-9.1.0/tools/bisheng_compiler/bin/ccec'


def write_simd_ir(path, check):
    original = (path/'audit/captured.ll').read_text()
    stamps = re.findall(r'(%\d+) = call i64 asm sideeffect "MOV \$0, SYS_CNT"', original)
    assert len(stamps) == 2
    # Replace the two DMA clock writebacks with ordinary scalar global stores. Only
    # load/store under test and (in the witness) the data check now use vector DMA.
    ir = []
    count = 0
    discarded = 0
    group = json.loads((path/'group.json').read_text()) if (path/'group.json').exists() else None
    def check_output(line):
        if 'call void @store_ubuf_to_gm_1d_' not in line:
            return False
        if group is None:
            return '_load_' in path.name and '_float(' in line
        args=line[line.index('(')+1:-1].split(', ')
        return args[6]=='ptr addrspace(1) %10'
    for line in original.splitlines():
        if ('call void @store_ubuf_to_gm_1d_int64_t(' in line and
                (not group or line[line.index('(')+1:-1].split(', ')[6]=='ptr addrspace(1) %11')):
            args = line[line.index('(')+1:-1].split(', ')
            assert args[5] == args[6] and args[8:10] == ['i64 1','i64 1']
            dst = args[6]
            offset = args[7]
            ir.append(f'  %timeptr{count} = getelementptr i64, {dst}, {offset}')
            ir.append(f'  store volatile i64 {stamps[count]}, ptr addrspace(1) %timeptr{count}, align 8')
            count += 1
        elif not check and check_output(line):
            # Keep the loaded UB contents observable to the optimizer, incurring no GM transfer.
            ub = line[line.index('(')+1:].split(', ')[1]
            ir.append(f'  %observed_ub{discarded} = ptrtoint {ub} to i64')
            ir.append(f'  call void asm sideeffect "", "l,~{{memory}}"(i64 %observed_ub{discarded})')
            discarded += 1
        else:
            ir.append(line)
    assert count == 2 and (discarded>0)==(not check and (group['reads']>0 if group else '_load_' in path.name))
    result = '\n'.join(ir)+'\n'
    for name,stamp in zip(('start','stop'), stamps):
        result = result.replace(stamp+' = call i64 asm sideeffect "MOV $0, SYS_CNT"',
                                stamp+' = call i64 asm sideeffect ".Ltriton51_'+name+':\\0AMOV $0, SYS_CNT"')
    return result


def compile_simd(path, check, *, transform=None, folder=None):
    out = path/(folder or ('witness_ir' if check else 'timed_ir'))
    out.mkdir(exist_ok=True)
    ll = out/'triton.ll'
    ir = write_simd_ir(path, check)
    ll.write_text(transform(ir) if transform else ir)
    command = json.loads(template.read_text())
    command.remove('-fcce-is-aicore')
    cmdline = (path/'audit/upstream.log').read_text()
    command[command.index('-cce-link-aicore-ll-module')+1] = re.search(r'-cce-link-aicore-ll-module (\S+)',cmdline)[1]
    command[-1] = str(ll)
    for flag, ext in [('-S','s'),('-emit-obj','o')]:
        cmd = command.copy()
        cmd[cmd.index('-emit-obj')] = flag
        cmd[cmd.index('-o')+1] = str(out/('kernel.'+ext))
        subprocess.run(cmd, stdout=subprocess.DEVNULL, check=True)
    return out


def controls(path, *, witness_pair=False):
    path = path.resolve()
    simd = path.name.startswith('simd_')
    group=json.loads((path/'group.json').read_text()) if (path/'group.json').exists() else None
    if simd:
        compile_simd(path, True)
        base = path/'witness_ir' if witness_pair else compile_simd(path, False)
        out=path/'witness_pair' if witness_pair else base
        out.mkdir(exist_ok=True)
        asm = (base/'kernel.s').read_text()
        original = base/'kernel.o'
        op = re.compile(r'(?m)^([ \t]*)(MOV_(?:OUT_TO_UB|UB_TO_OUT)_ALIGN_V2[^\n]*)$')
    else:
        out = path/'timed_ir'
        out.mkdir(exist_ok=True)
        asm = (path/'audit/native.s').read_text()
        original = path/'kernel.o'
        op = re.compile(r'(?m)^([ \t]*)((?:LDG|STG)\.(?![^ \t\n]*\.b64\b)[^\n]*)$')
    if not simd and group:
        op=re.compile(r'(?m)^([ \t]*)((?:LDG|STG)\.[^\n]*)$')
    direction = ('copy' if group['reads'] and group['writes'] else 'load' if group['reads'] else 'store') if group else path.name.split('_')[-2]
    pat = r'MOV\s+X\d+, SYS_CNT' if simd else r'S2RL\s+R\d+, CLOCK'
    clocks = list(re.finditer(pat, asm))
    assert len(clocks)==2
    sites = list(op.finditer(asm))
    in_window=set()
    if not simd:
        lines=asm.splitlines()
        labels={line.strip()[:-1]:n for n,line in enumerate(lines) if line.strip().endswith(':')}
        clock_lines={asm.count('\n',0,c.start()) for c in clocks}
        def before_clock(first):
            stack=[first]
            seen=set()
            ends=set()
            while stack:
                i=stack.pop()
                if i in seen or i>=len(lines):
                    continue
                if i in clock_lines:
                    ends.add(i)
                    continue
                seen.add(i)
                line=lines[i].strip()
                if line=='.a64' or re.match(r'(?:RET|EXIT|END)\b',line):
                    continue
                branch=re.match(r'BRANCH\s+(\.L\w+)(,)?',line)
                if branch:
                    stack.append(labels[branch[1]])
                    if not branch[2]:
                        continue
                stack.append(i+1)
            return seen,ends
        first_clocks=before_clock(next(i+1 for i,l in enumerate(lines) if l.strip()=='.simt'))[1]
        start,=first_clocks
        in_window,ends=before_clock(start+1)
        assert ends==clock_lines-{start},(path,ends)
    def classify(s):
        read = s[2].startswith(('MOV_OUT_TO_UB', 'LDG'))
        if group and not simd and not read:
            inside=asm.count('\n',0,s.start()) in in_window
            if not inside and re.match(r'STG\.[^ \t]*\.b64\b',s[2]):
                return 'timestamp'
            witness_width='32' if group['dtype'] in ('i64','f64') else '64'
            if inside and re.match(r'STG\.[^ \t]*\.b'+witness_width+r'\b',s[2]):
                return 'witness'
        if simd and witness_pair and not read:
            assert direction=='load'
            return 'witness'
        if not simd and asm.count('\n',0,s.start()) not in in_window:
            assert not group and direction=='load' and not read,(path,s[2])
            return 'witness'
        return 'read' if read else 'write'
    kinds = [classify(s) for s in sites]
    expected = {'read'} if direction=='load' else {'write'} if direction=='store' else {'read','write'}
    assert set(kinds)-{'witness','timestamp'} == expected, (path,kinds)
    if simd:
        # Hot and cold blocks can be laid out in either order. Resolve the long jumps
        # emitted as MOVI/MOVK/JUMP before checking which transfer sites are timed.
        lines = asm.splitlines()
        labels = {line.strip()[:-1]:i for i,line in enumerate(lines) if line.strip().endswith(':')}
        start,stop = labels['.Ltriton51_start'], labels['.Ltriton51_stop']
        stack = [start+1]
        reached = set()
        while stack:
            index = stack.pop()
            if index in reached or index==stop:
                continue
            assert index != start and index < len(lines), (path,index)
            reached.add(index)
            line = lines[index].strip()
            branch = re.match(r'(JUMP(?:CI|I|C)?)\s+(\S+)',line)
            if branch:
                label=branch[2]
                if label.startswith('X'):
                    prev='\n'.join(lines[max(0,index-7):index])
                    found=re.findall(r'\bMOVI\s+'+label+r', (\.L\w+)',prev)
                    assert found,(index,line)
                    label=found[-1]
                stack.append(labels[label])
                if branch[1] in ('JUMP','JUMPI'):
                    continue
            stack.append(index+1)
        assert all((asm.count('\n',0,m.start()) in reached) == (classify(m)!='witness') for m in sites), (path,'transfer outside clock interval')
    section(original, out/'original.text')
    canonical = (out/'original.text').read_bytes()
    width = 4 if simd else 8
    variants = ['all_sites','active','empty'] + (['read','write'] if direction=='copy' else [])
    records = {}
    for variant in variants:
        removed = []
        def toggle(m):
            kind=classify(m)
            if kind=='timestamp' or variant=='all_sites' or variant=='active' and kind!='witness' or kind==variant:
                return m[0]
            removed.append(kind)
            if simd:
                return m[1]+'NOP'
            sched=re.search(r'wait:(0b[01]+) stall:(\d+)',m[0])
            predicate=re.search(r' @!?P\d+',m[0])
            return m[1]+f'NOP wait:{sched[1]} stall:{sched[2]}'+(predicate[0] if predicate else '')
        source = out/(variant+'.s')
        source.write_text(re.sub(r'([RS]\d+)\|(?= wait:)',r'\1',op.sub(toggle,asm)))
        obj = out/(variant+'.as.o')
        subprocess.run([CC,'-cc1as','-triple','hiipu64-hisilicon-cce','-target-cpu',
                        'dav-c310-vec','-filetype','obj','-o',obj,source],check=True,capture_output=True)
        section(obj,out/(variant+'.text'))
        raw=(out/(variant+'.text')).read_bytes()
        if variant=='all_sites':
            baseline=raw
        assert len(raw)==len(canonical)==len(baseline)
        image=bytearray(canonical)
        offsets=[]
        for i in range(0,len(raw),width):
            if raw[i:i+width]!=baseline[i:i+width]:
                assert baseline[i:i+width]==canonical[i:i+width], (path,variant,i)
                image[i:i+width]=raw[i:i+width]
                offsets.append(i)
        assert len(offsets)==len(removed), (path, variant, offsets, removed)
        textpath=out/(variant+'.exec.text')
        textpath.write_bytes(image)
        elf=out/(variant+'.exec.o')
        subprocess.run([objcopy,'--update-section','.text='+str(textpath),original,elf],check=True)
        records[variant]=dict(offsets=offsets,removed=removed,sha256=hashlib.sha256(elf.read_bytes()).hexdigest())
    (out/'manifest.json').write_text(json.dumps(records,indent=2))
    print(path.name,{v:len(r['offsets']) for v,r in records.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('paths',nargs='+',type=Path)
    p.add_argument('--witness-pair',action='store_true')
    args=p.parse_args()
    for path in args.paths:
        controls(path,witness_pair=args.witness_pair)
