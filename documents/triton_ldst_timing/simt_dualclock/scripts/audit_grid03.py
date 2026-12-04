"""Check the executed .text, then count the operations between the two hardware clocks."""
import collections, csv, hashlib, json, re, subprocess, sys, time
from pathlib import Path
root=Path('results/grid03').resolve()
template=Path(__file__).with_name('n4_command_o.json')
objcopy='/home/c00946898/bishengir-install/bin/llvm-objcopy'
def section(elf,dest):
    subprocess.run([objcopy,'--dump-section','.text='+str(dest),str(elf),str(dest)+'.elf'],check=True)
    return hashlib.sha256(dest.read_bytes()).hexdigest()
def native(cmd, folder, reference):
    cmd=cmd.copy();cmd[cmd.index('-o')+1]=str(folder/'out')
    p=subprocess.Popen(cmd,stdout=subprocess.DEVNULL,stderr=(folder/'consumer.log').open('w'))
    raw=folder/'out.ll'; ll=folder/'captured.ll'
    while p.poll() is None:
        try:
            b=raw.read_bytes()
            if b:ll.write_bytes(b)
        except FileNotFoundError: pass
        time.sleep(.002)
    assert p.returncode==0 and ll.exists()
    c=json.loads(template.read_text());c.remove('-fcce-is-aicore');i=c.index('-cce-link-aicore-ll-module')
    c[i+1]=re.search(r'-cce-link-aicore-ll-module (\S+)',str(cmd)).group(1);c[-1]=str(ll)
    for ext,flag in [('s','-S'),('o','-emit-obj')]:
        cc=c.copy();cc[cc.index('-emit-obj')]=flag;cc[cc.index('-o')+1]=str(folder/('native.'+ext))
        subprocess.run(cc,stdout=subprocess.DEVNULL,stderr=(folder/(ext+'.log')).open('w'),check=True)
    measured=section(reference,folder/'measured.bin')
    assert section(folder/'native.o',folder/'export.bin')==measured,'assembly export differs from measured .text'
    s=(folder/'native.s').read_text();ticks=list(re.finditer(r'^.*(?:S2RL\s+[^\n]*CLOCK|MOV\s+X\d+, SYS_CNT).*$',s,re.M))
    assert len(ticks)==2
    win=s[ticks[0].end():ticks[1].start()];(folder/'window.s').write_text(win)
    return dict(text_sha=measured,load=len(re.findall(r'^\s*LDG\.',win,re.M)),store=len(re.findall(r'^\s*STG\.',win,re.M)),bar=len(re.findall(r'^\s*BAR\.',win,re.M)),stack=len(re.findall(r'^\s*(?:LDL|STL)\.',win,re.M)),dma_load=win.count('MOV_OUT_TO_UB'),dma_store=win.count('MOV_UB_TO_OUT'))
def audit(group):
    folder=root/group;rows={}
    # Raw executable hashes join the archived assembly to all launch configurations.
    for f in folder.glob('*.jsonl'):
        for line in f.open():
            r=json.loads(line)
            for d,h in r.get('hash',{}).items():rows.setdefault(h,set()).add(int(d))
    for cmdfile in sorted(folder.glob('lowering/*/hivmc.json')):
        path=cmdfile.parent;actual=path/'measured.o'
        if not actual.exists():continue
        h=hashlib.sha256(actual.read_bytes()).hexdigest()
        if h not in rows:continue
        dest=folder/'audit'/h;dest.mkdir(parents=True,exist_ok=True)
        res=dest/'checks.json'
        if res.exists():continue
        r=native(json.loads(cmdfile.read_text()),dest,actual);d,=rows[h]
        r.update(direction=d,window_ok=(r['load']>0)==(d==1) and (r['store']>0)==(d==2) and r['bar']>=1 and r['stack']==0)
        res.write_text(json.dumps(r,indent=2));print(group,h[:8],r,flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:audit(name)
