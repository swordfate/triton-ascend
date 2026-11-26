"""Recover assembly for a timed Triton binary and verify .text byte-for-byte."""
import json
import re
import subprocess
import sys
from pathlib import Path

from audit_grid03 import native


def audit(path):
    path = path.resolve()
    folder = path/'audit'
    folder.mkdir(exist_ok=True)
    cmd = json.loads((path/'argv.json').read_text())
    cmd[1] = str(path/'clock.mlir')
    cmd[cmd.index('-o')+1] = str(folder/'out')
    if '--num-warps=1' in cmd and (path/'lowering').exists():
        import hashlib
        sha=hashlib.sha256((path/'kernel.o').read_bytes()).digest()
        match=next(q for q in (path/'lowering').glob('*/measured.o') if hashlib.sha256(q.read_bytes()).digest()==sha)
        result=native(json.loads((match.parent/'hivmc.json').read_text()),folder,path/'kernel.o')
        (folder/'checks.json').write_text(json.dumps(result,indent=2))
        print(path.name,result,flush=True)
        return
    p = subprocess.run(cmd+['--save-temps='+str(folder)], capture_output=True)
    (folder/'upstream.log').write_bytes(p.stderr)
    match = re.search(r'^\[ERROR\] Executing: (\S+) (.*)$', p.stderr.decode(), re.M)
    if not match:
        raise RuntimeError('Missing backend invocation, see '+str(folder/'upstream.log'))
    args = re.findall(r'--append-bisheng-options=.*?--cce-res-usage|\S+', match[2])
    result = native([match[1], *[a for a in args if not a.startswith('--save-temps')]],
                    folder, path/'kernel.o')
    (folder/'checks.json').write_text(json.dumps(result, indent=2))
    print(path.name, result, flush=True)


if __name__ == '__main__':
    for p in sys.argv[1:]:
        audit(Path(p))
