"""Build offline for the known SoC, then sample the audited ELFs with the NPU profiler."""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, CompiledKernel
import triton51_window
from clock75_simt import clock75_simt
from audit_triton51 import audit
from triton51_controls import controls

ARCH = 'Ascend950PR_9579'
WARPS = 4
CASES = [(g, op) for g in (1, 56) for op in ('load', 'store')]
ELEMENTS = 8 * 16
TICKS_PER_US = 1650


def source(op):
    signature = dict(DATA='*fp32', CHECK='*i64', TIME='*i64', rounds='i32',
                     READ='constexpr', WARPS='constexpr')
    return ASTSource(clock75_simt, signature, dict(READ=op == 'load', WARPS=WARPS))


def build(folder, grid, op):
    folder.mkdir(parents=True, exist_ok=True)
    os.environ['TRITON_CACHE_DIR'] = str(folder / 'cache')
    compiler = triton51_window.compiler
    orig_options = compiler.get_common_bishengir_compile_options
    orig_core = compiler.NPUUtils.get_device_core
    orig_run = subprocess.run
    try:
        # Specify the device model recorded by 065 even when no device can initialize.
        reference = json.loads((ROOT / "results/triton55/clocks/card2/simt_only_loop/argv.json").read_text())
        assert {"--custom-aic-number=28", "--custom-aiv-number=56", "--target=" + ARCH} <= set(reference)
        compiler.NPUUtils.get_device_core = lambda self: (28, 56)
        compiler.get_common_bishengir_compile_options = lambda meta: [
            '--target=' + ARCH if opt == '--target=Ascend950' else opt for opt in orig_options(meta)]
        triton51_window.install_clocks('simt_only', folder, group=True)
        kernel = triton.compile(source(op), target=GPUTarget('npu', ARCH, 0),
                                options=dict(compile_mode='simt_only', num_warps=WARPS,
                                             superblock_factor=1, logical_program_count_hint=grid))
    finally:
        compiler.NPUUtils.get_device_core = orig_core
        subprocess.run = orig_run
        compiler.get_common_bishengir_compile_options = orig_options
    meta = kernel.metadata
    assert meta.auto_blockify_enabled and (meta.num_warps, meta.superblock_factor, meta.logical_program_count_hint) == (WARPS, 1, grid)
    (folder / 'kernel.o').write_bytes(kernel.kernel)
    (folder / 'group.json').write_text(json.dumps(dict(reads=int(op == 'load'), writes=int(op == 'store'), dtype='f32')))
    audit(folder)
    controls(folder)
    manifest = json.loads((folder / 'timed_ir/manifest.json').read_text())
    assert set(manifest['active']['removed']) == ({'witness'} if op == 'load' else set())
    (folder / 'compiled.json').write_text(json.dumps(dict(files=kernel.metadata_group, hash=kernel.hash,
        active_sha256=manifest['active']['sha256']), indent=2))


def check_active_assembly(folder, grid, op):
    asm = (folder / 'timed_ir/active.s').read_text()
    blocks = re.split(r'^\.LBB\w+:', asm, flags=re.M)
    clocks = [block for block in blocks if re.search(r'\bS2RL\s+R\d+, CLOCK', block)]
    assert len(clocks) == 2
    assert all('BAR.THREAD_BLOCK' in block[:block.index('S2RL')] for block in clocks)
    assert asm.count('BAR.THREAD_BLOCK') == 3
    assert not re.search(r'^\s*(?:STL|LDL)\.', asm, re.M)
    reads = len(re.findall(r'^\s*LDG\.\S*\.b32\s', asm, re.M))
    writes = len(re.findall(r'^\s*STG\.\S*\.b32\s', asm, re.M))
    stamps = len(re.findall(r'^\s*STG\.\S*\.b64\s', asm, re.M))
    print("site counts:", op, reads, writes)
    assert stamps == 2
    binary = (folder / 'timed_ir/active.exec.o').read_bytes()
    return dict(grid=grid, op=op, load_sites=reads, store_sites=writes, timestamp_stores=stamps,
                barriers=3, binary_sha256=hashlib.sha256(binary).hexdigest())


def load(folder, op, measured):
    record = json.loads((folder / 'compiled.json').read_text())
    kernel = CompiledKernel(source(op), record['files'], record['hash'])
    if measured:
        binary = (folder / 'timed_ir/active.exec.o').read_bytes()
        assert hashlib.sha256(binary).hexdigest() == record['active_sha256']
        kernel.kernel = binary
    return kernel


def decode(raw, grid):
    durations = raw[:grid * WARPS * 2:2]
    ends = raw[1:grid * WARPS * 2:2]
    assert len(ends) == grid * WARPS and all(t > 0 for t in durations)
    assert -1 not in ends and all(t == -1 for t in raw[grid * WARPS * 2:])
    starts = [end - duration for end, duration in zip(ends, durations)]
    spans = [max(ends[i:i+WARPS]) - min(starts[i:i+WARPS]) for i in range(0, len(ends), WARPS)]
    return max(spans) / TICKS_PER_US, (max(ends) - min(starts)) / TICKS_PER_US


def sample(root, run):
    import torch
    import torch_npu
    import acl
    from retest_triton51_groups import exclusive

    device = os.environ['ASCEND_RT_VISIBLE_DEVICES']
    with exclusive(ROOT / 'results/triton51/groups' / f'sample-device-{device}.lock'):
        torch.set_num_threads(1)
        torch.npu.set_device(0)
        assert acl.get_soc_name() == ARCH
        prop = torch.npu.get_device_properties(0)
        assert (prop.cube_core_num, prop.vector_core_num) == (28, 56)
        run.mkdir(parents=True, exist_ok=False)
        (run / 'device.json').write_text(json.dumps(dict(device=device, arch=ARCH,
            clock_ticks_per_us=TICKS_PER_US, warps=WARPS, factor=1)))
        kernels = {}
        total = 56 * ELEMENTS
        guard = 64
        src = torch.empty(total + guard, device='npu', dtype=torch.float32)
        chunk = 1 << 20
        for off in range(0, src.numel(), chunk):
            end = min(src.numel(), off + chunk)
            src[off:end].copy_((torch.arange(off, end, dtype=torch.int32) % 251).float())
        dst = torch.empty_like(src)
        check = torch.empty(total + guard, device='npu', dtype=torch.int64)
        room = (56 + 1) * WARPS * 2
        stamps = torch.full((room,), -1, device='npu', dtype=torch.int64)

        def launch(case, timed, stamp):
            grid, op = case
            kernels[case, timed][(grid, 1, 1)](src if op == 'load' else dst, check,
                                                stamp, 16, op == 'load', WARPS)

        for case in CASES:
            grid, op = case
            folder = root / f'simt_{grid}_{op}'
            for timed in (False, True):
                kernels[case, timed] = load(folder, op, timed)
                dst.fill_(-91)
                check.fill_(-91)
                stamps.fill_(-1)
                launch(case, timed, stamps)
                decode(stamps.cpu().tolist(), grid)
                for off in range(0, total + guard, chunk):
                    end = min(total + guard, off + chunk)
                    index = torch.arange(off, end, dtype=torch.int32)
                    valid = index < grid * ELEMENTS
                    expect = torch.full((end - off,), -91, dtype=torch.int64)
                    if op == 'load' and not timed:
                        expect[valid] = (index[valid] % 251).long()
                    assert torch.equal(check[off:end].cpu(), expect), (case, timed, 'check', off)
                    expect.fill_(-91)
                    if op == 'store':
                        expect[valid] = -17
                    assert torch.equal(dst[off:end].cpu(), expect.float()), (case, timed, 'dst', off)
            for _ in range(3):
                launch(case, True, stamps)
        torch.npu.synchronize()
        measurements = []
        with (run / 'samples.jsonl').open('x') as stream:
            for batch in range(3):
                order = []
                rng = random.Random(75000 + batch)
                for _ in range(7):
                    seq = CASES.copy()
                    rng.shuffle(seq)
                    order.extend(seq)
                trace = run / f'trace{batch}'
                stamps = torch.full((len(order), room), -1, device='npu', dtype=torch.int64)
                buffers = stamps.unbind()
                torch.npu.synchronize()
                with torch_npu.profiler.profile(activities=[torch_npu.profiler.ProfilerActivity.NPU],
                        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(trace))):
                    for case, buf in zip(order, buffers):
                        launch(case, True, buf)
                    torch.npu.synchronize()
                report, = trace.rglob('kernel_details.csv')
                with report.open() as f:
                    rows = [r for r in csv.DictReader(f) if 'clock75_simt' in r['Name']]
                assert len(rows) == len(order)
                host = stamps.cpu().tolist()
                for i, ((grid, op), row) in enumerate(zip(order, rows)):
                    prof = float(row['Duration(us)'])
                    assert prof > 0 and int(row.get('Block Num') or row['Block Dim']) == grid
                    slow, span = decode(host[i], grid)
                    rec = dict(batch=batch, rep=i//len(CASES), grid=grid, op=op, profiler_us=prof,
                               slowest_program_us=slow, grid_span_us=span, profiler_start_us=row['Start Time(us)'].strip(), profiler_name=row['Name'],
                               warp_duration_end_ticks=host[i][:grid*WARPS*2])
                    stream.write(json.dumps(rec) + '\n')
                    measurements.append(rec)
                stream.flush()
        summary = []
        for grid, op in CASES:
            record = dict(grid=grid, op=op)
            data = [r for r in measurements if (r['grid'], r['op']) == (grid, op)]
            for field in ('profiler_us', 'slowest_program_us', 'grid_span_us'):
                record[field] = median(median(r[field] for r in data if r['batch'] == batch) for batch in range(3))
                if field != 'profiler_us':
                    paired = [100 * abs(r[field] / r['profiler_us'] - 1) for r in data]
                    record[field + '_paired_mean_abs_pct'] = sum(paired) / len(paired)
                    record[field + '_within_10pct'] = sum(v <= 10 for v in paired)
            summary.append(record)
        (run / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'sample'))
    parser.add_argument('--root', type=Path, default=ROOT / 'results/clock75')
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == 'build':
        for grid, op in CASES:
            build(root / f'simt_{grid}_{op}', grid, op)
        checks = [check_active_assembly(root / f'simt_{g}_{op}', g, op) for g, op in CASES]
        (root / 'static_checks.json').write_text(json.dumps(checks, indent=2))
    else:
        if args.run is None:
            parser.error('sampling requires a new --run directory')
        sample(root, args.run.resolve())


if __name__ == '__main__':
    main()
