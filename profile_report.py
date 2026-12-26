"""Summarize BF16 ROCtx windows and inspect the device image that was profiled."""

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

LLVM = Path('/opt/rocm/llvm/bin')
_ROLES = {('0', '0'): 'forward', ('0', '1'): 'dx', ('1', '1'): 'dw'}
_META_FIELDS = (
    'vgpr_count', 'sgpr_count', 'vgpr_spill_count', 'sgpr_spill_count',
    'group_segment_fixed_size', 'private_segment_fixed_size',
)
_OPTIONAL_META_FIELDS = ('wavefront_size', 'max_flat_workgroup_size')
_SYM_RE = re.compile(
    r'\.name:\s+(\w*linear_tile(_occ)?ILi(\d+)ELb([01])ELb([01])E\d+hip_bfloat16'
    r'Li(\d+)ELi(\d+)ELi(\d+)ELb([01])E(?:Lb([01])ELb([01])E(?:Li(\d+)E)?)?E\w*)'
)


def _normalize_config(expected_config):
    if len(expected_config) == 5:
        r, rr, rc, u, pf = expected_config
        return (int(r), int(rr), int(rc), int(u), bool(pf), False, False, 64, False)
    if len(expected_config) == 7:
        r, rr, rc, u, pf, ve, fp32 = expected_config
        return (int(r), int(rr), int(rc), int(u), bool(pf), bool(ve), bool(fp32), 64, False)
    if len(expected_config) == 8:
        r, rr, rc, u, pf, ve, fp32, cols = expected_config
        return (int(r), int(rr), int(rc), int(u), bool(pf), bool(ve), bool(fp32), int(cols), False)
    if len(expected_config) == 9:
        r, rr, rc, u, pf, ve, fp32, cols, occ = expected_config
        return (int(r), int(rr), int(rc), int(u), bool(pf), bool(ve), bool(fp32), int(cols), bool(occ))
    raise ValueError(f'expected 5-, 7-, 8-, or 9-tuple config, got {expected_config!r}')


def _config_key(role, cfg):
    r, rr, rc, u, pf, ve, fp32, cols, occ = cfg
    key = f'{role}_r{r}_rr{rr}_rc{rc}_u{u}_pf{int(pf)}'
    if ve or fp32 or cols != 64 or occ:
        key += f'_ve{int(ve)}_fp32{int(fp32)}'
    if cols != 64:
        key += f'_c{cols}'
    if occ:
        key += '_occ'
    return key


def _first_lds_read_excerpt(disasm, count=24):
    lines = [line.split('//')[0].strip() for line in disasm.splitlines() if line.strip()]
    for idx, line in enumerate(lines):
        if line.startswith('ds_read'):
            return lines[idx:idx + count]
    return []


def _validate_single_config(isa_info, cfg):
    rows, rr, rc, u, pf, ve, fp32, cols, occ = cfg
    expected_wg = (rows // rr) * (cols // rc)
    lds_rows = 32 if fp32 else 16
    expected_lds = lds_rows * (rows + 4 + cols + 4) * 4
    kernels = isa_info['kernels']
    for role in ('forward', 'dx', 'dw'):
        key = _config_key(role, cfg)
        if key not in kernels:
            raise ValueError(f'missing expected kernel key: {key}')
        k = kernels[key]
        if k.get('wavefront_size') != 32:
            raise ValueError(f'{key}: expected wavefront_size=32, got {k.get("wavefront_size")}')
        if k.get('max_flat_workgroup_size') != expected_wg:
            raise ValueError(
                f'{key}: expected max_flat_workgroup_size={expected_wg}, '
                f'got {k.get("max_flat_workgroup_size")}'
            )
        if k['vgpr_spill_count'] != 0 or k['sgpr_spill_count'] != 0:
            raise ValueError(
                f'{key}: nonzero register spills ({k["vgpr_spill_count"]}/{k["sgpr_spill_count"]})'
            )
        if k['private_segment_fixed_size'] != 0:
            raise ValueError(f'{key}: nonzero private_segment_fixed_size={k["private_segment_fixed_size"]}')
        if k['group_segment_fixed_size'] != expected_lds:
            raise ValueError(
                f'{key}: expected LDS={expected_lds} B, got {k["group_segment_fixed_size"]} B'
            )
        if bool(k.get('bounded_occ', False)) != occ:
            raise ValueError(f'{key}: expected bounded_occ={occ}, got {k.get("bounded_occ")}')


def validate_isa_resources(isa_info, expected_config):
    """Enforce zero-spill, wavefront, workgroup, and LDS resource invariants.

    For adaptive 128-row / 128-col configs, also validates the unbounded 64x64 fallback roles.
    """
    cfg = _normalize_config(expected_config)
    _validate_single_config(isa_info, cfg)
    rows, rr, rc, u, pf, ve, fp32, cols, _occ = cfg
    if rows == 128 or cols == 128:
        fb_cfg = (64, rr, rc, u, pf, ve, fp32, 64, False)
        _validate_single_config(isa_info, fb_cfg)


def parse_isa(notes, text, *, expected_config=None, code_object_sha256=None):
    """Parse gfx1030 ELF notes and disassembly for BF16 linear_tile symbols.

    expected_config is a 5-tuple: (rows, reg_rows, reg_cols, unroll, lds_prefetch).
    """
    symbols = dict(re.findall(r'^\w+ <(\w+)>:\n(.*?)(?=^\w+ <|\Z)', text, re.M | re.S))
    kernels = {}
    roles_by_config = defaultdict(set)
    for block in notes.split('  - .args:'):
        match = _SYM_RE.search(block)
        if not match:
            continue
        symbol, occ_tag, rows, a, b, reg_rows, reg_cols, unroll, pf, ve, fp32, cols = match.groups()
        if (a, b) not in _ROLES:
            raise ValueError(f'unsupported transpose flags ({a}, {b}) in symbol {symbol}')
        role = _ROLES[a, b]
        if symbol not in symbols:
            raise ValueError(f'missing disassembly for symbol {symbol}')
        meta = {}
        for field in _META_FIELDS:
            field_match = re.search(rf'\.{field}:\s+(\d+)', block)
            if not field_match:
                raise ValueError(f'missing metadata field .{field} for symbol {symbol}')
            meta[field] = int(field_match[1])
        for field in _OPTIONAL_META_FIELDS:
            field_match = re.search(rf'\.{field}:\s+(\d+)', block)
            if field_match:
                meta[field] = int(field_match[1])
        disasm = symbols[symbol]
        ops = Counter(re.findall(r'^\s*([a-z][a-z0-9_]+)\b', disasm, re.M))
        pf_bool = bool(int(pf))
        ve_bool = bool(int(ve)) if ve is not None else False
        fp32_bool = bool(int(fp32)) if fp32 is not None else False
        cols_int = int(cols) if cols is not None else 64
        occ_bool = occ_tag is not None
        cfg = (int(rows), int(reg_rows), int(reg_cols), int(unroll), pf_bool, ve_bool, fp32_bool, cols_int, occ_bool)
        data = {
            'role': role,
            'rows': int(rows),
            'cols': cols_int,
            'reg_rows': int(reg_rows),
            'reg_cols': int(reg_cols),
            'unroll': int(unroll),
            'lds_prefetch': pf_bool,
            'vec_epilogue': ve_bool,
            'lds_fp32': fp32_bool,
            'bounded_occ': occ_bool,
            **meta,
            'disasm_sha256': hashlib.sha256(disasm.encode()).hexdigest(),
            'static_instructions': {k: v for k, v in ops.items() if k.startswith(
                ('v_fma', 'v_perm', 'v_lshl', 'v_lshr', 'v_and', 'v_bfe',
                 'ds_read', 'ds_write', 'global_load', 'global_store', 's_barrier', 's_waitcnt', 'scratch_'))},
            'first_lds_read_excerpt': _first_lds_read_excerpt(disasm),
        }
        key = _config_key(role, cfg)
        if key in kernels:
            raise ValueError(f'duplicate BF16 ISA key: {key}')
        kernels[key] = data
        roles_by_config[cfg].add(role)
    if expected_config is not None:
        cfg = _normalize_config(expected_config)
        missing = {'forward', 'dx', 'dw'} - roles_by_config.get(cfg, set())
        if missing:
            raise ValueError(
                f'missing expected BF16 training roles {sorted(missing)} for config {cfg}'
            )
    elif not any({'forward', 'dx', 'dw'} <= roles for roles in roles_by_config.values()):
        raise ValueError('missing BF16 training symbols in device image')
    return {
        'code_object_sha256': code_object_sha256,
        'kernels': kernels,
    }


def isa(library, *, expected_config=None):
    # llvm-objdump extracts offload bundles next to its input, so use a copy.
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copyfile(library, Path(tmp) / 'linear.so')
        def llvm(tool, *args):
            return subprocess.check_output([LLVM / tool, *args], cwd=tmp, text=True)
        llvm('llvm-objdump', '--offloading', 'linear.so')
        images = sorted(Path(tmp).glob('linear.so.*gfx103*'))
        if len(images) != 1:
            raise ValueError(f'expected 1 RDNA 2 code object in {library}, found {len(images)}')
        image = images[0]
        mcpu_match = re.search(r'(gfx103\d)', image.name)
        if not mcpu_match:
            raise ValueError(f'could not parse RDNA 2 arch from {image.name}')
        code_hash = hashlib.sha256(image.read_bytes()).hexdigest()
        text = llvm('llvm-objdump', '-d', f'--mcpu={mcpu_match.group(1)}', image)
        notes = llvm('llvm-readelf', '-n', image)
    return parse_isa(notes, text, expected_config=expected_config, code_object_sha256=code_hash)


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
    parser.add_argument('--library', type=Path, default=Path(__file__).with_name('linear.so'))
    args = parser.parse_args()
    print(json.dumps({'precision': 'bf16', 'dispatch': trace_summary(args.trace),
                      'isa': isa(args.library)}, indent=2))
