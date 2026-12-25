"""Summarize BF16 ROCtx windows and inspect the device image that was profiled."""

import argparse
import csv
import json
import re
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

LLVM = Path('/opt/rocm/llvm/bin')


def isa(library):
    # llvm-objdump extracts offload bundles next to its input, so use a copy.
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copyfile(library, Path(tmp) / 'linear.so')
        def llvm(tool, *args):
            return subprocess.check_output([LLVM / tool, *args], cwd=tmp, text=True)
        llvm('llvm-objdump', '--offloading', 'linear.so')
        image, = Path(tmp).glob('linear.so.*gfx1030')
        text = llvm('llvm-objdump', '-d', '--mcpu=gfx1030', image)
        notes = llvm('llvm-readelf', '-n', image)
    symbols = dict(re.findall(r'^\w+ <(\w+)>:\n(.*?)(?=^\w+ <|\Z)', text, re.M | re.S))
    result = {}
    for block in notes.split('  - .args:'):
        match = re.search(r'\.name:\s+(\w*linear_tileILi(\d+)ELb([01])ELb([01])E\d+hip_bfloat16\w*)', block)
        if not match:
            continue
        symbol, rows, a, b = match.groups()
        role = {('0', '0'): 'forward', ('0', '1'): 'dx', ('1', '1'): 'dw'}[a, b]
        fields = ('vgpr_count', 'sgpr_count', 'vgpr_spill_count', 'sgpr_spill_count',
                  'group_segment_fixed_size', 'private_segment_fixed_size')
        data = {k: int(re.search(rf'\.{k}:\s+(\d+)', block)[1]) for k in fields}
        ops = Counter(re.findall(r'^\s*([a-z][a-z0-9_]+)\b', symbols[symbol], re.M))
        data['static_instructions'] = {k: v for k, v in ops.items() if k.startswith(
            ('v_fma', 'v_perm', 'ds_read', 'global_load', 's_barrier', 'scratch_'))}
        result[f'{role}_{rows}'] = data
    if not {'forward_64', 'dx_64', 'dw_64'} <= result.keys():
        raise ValueError('missing BF16 training symbols in device image')
    return result


def group(name, phase):
    if phase == 'optimizer':
        return 'optimizer'
    if 'linear_tile<' in name or name.startswith('Cijk_A'):
        return 'projection' if phase == 'forward' else 'gradient_projection'
    if 'copy_kernel' in name or 'copyBuffer' in name:
        return 'cast' if 'converting_copy' in name else 'copy'
    if 'silu' in name:
        return 'activation'
    if 'reduce_kernel' in name or 'PostGSU' in name:
        return 'reduction'
    if 'mse' in name:
        return 'loss'
    return 'other'


def trace_summary(directory):
    def events(kind):
        file, = directory.rglob(f'*_{kind}_trace.csv')
        with file.open() as stream:
            return list(csv.DictReader(stream))

    kernels, transfers = events('kernel'), events('memory_copy')
    times = defaultdict(lambda: defaultdict(Counter))
    details = defaultdict(Counter)
    for mark in events('marker_api'):
        if not mark['Function'].startswith('bf16:'):
            continue
        _, idx, backend, phase = mark['Function'].split(':')
        begin, end = int(mark['Start_Timestamp']), int(mark['End_Timestamp'])
        def inside(row):
            return begin <= int(row['Start_Timestamp']) and int(row['End_Timestamp']) <= end
        stats = details[backend]
        stats['transfer_events'] += sum(map(inside, transfers))
        for row in filter(inside, kernels):
            name = row['Kernel_Name']
            kind = group(name, phase)
            ns = int(row['End_Timestamp']) - int(row['Start_Timestamp'])
            times[backend][idx][kind] += ns
            stats[kind] += 1
            if kind in ('projection', 'gradient_projection'):
                short = name.split('>(')[0].split('_SN_')[0].split('_SE_')[0]
                stats['symbol:' + short[:95]] += ns
    result = {}
    for backend in ('stock', 'adapter'):
        samples = list(times[backend].values())
        if len(samples) != 5 or any(not all(s[k] for k in ('projection', 'gradient_projection', 'optimizer'))
                                    for s in samples):
            raise ValueError(f'incomplete ROCtx ranges for {backend}')
        totals = [sum(s.values()) for s in samples]
        medians = {k: round(median(s[k] for s in samples) / 1e6, 5) for k in sorted(set().union(*samples))}
        result[backend] = {
            'median_dispatch_sum_ms': median(totals) / 1e6,
            'median_ms_by_group': medians,
            'projection_share_pct': 100 * sum(s['projection'] + s['gradient_projection'] for s in samples) / sum(totals),
            'dispatch_counts': {k: v for k, v in details[backend].items() if not k.startswith('symbol:')},
            'projection_total_ms_by_symbol': {k[7:]: v / 1e6 for k, v in details[backend].items() if k.startswith('symbol:')},
            'samples_ns_by_group': samples,
        }
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    args = parser.parse_args()
    print(json.dumps({'precision': 'bf16', 'dispatch': trace_summary(args.trace),
                      'isa': isa(Path(__file__).with_name('linear.so'))}, indent=2))
