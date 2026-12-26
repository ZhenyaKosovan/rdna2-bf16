"""One-factor BF16 training sweep with hwmon telemetry and ISA inspection.

Candidate builds never overwrite linear.so.
"""

import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import math
from functools import partial
from pathlib import Path
import shutil
from statistics import fmean, median, pstdev, quantiles
import subprocess
import tempfile

import torch

from profile_bf16 import sample_hwmon
from profile_report import isa, validate_isa_resources
import rdna2_build
from train_bf16 import (BF16Linear, EPS, LR, MAX_LOSS_GAP, ROUNDS, SEED, STEPS, WARMUP,
                        autoencoder, evaluate, measure, preflight, train_step, validate_update)

ROOT = Path(__file__).resolve().parent
BASE_FLAGS = ['-O3', '-Wall', '-Wextra', '-std=c++17', '-fPIC', '-shared']
FLAGS = [*BASE_FLAGS, '--offload-arch=gfx1030']
# Each candidate differs from the 64 x 64, 4 x 4, unroll-4 control by one knob.
# 'control' builds the exact same kernel in the temporary directory for A/A calibration.
CANDIDATES = {
    'control': (),
    'rows32': ('-DBF16_ROWS=32',),
    'reg8': ('-DBF16_REG_ROWS=8',),
    'unroll8': ('-DBF16_UNROLL=8',),
    'reg8x8': ('-DBF16_REG_ROWS=8', '-DBF16_REG_COLS=8'),
    'lds_prefetch': ('-DBF16_LDS_PREFETCH=1',),
    'reg8x8_epi': ('-DBF16_REG_ROWS=8', '-DBF16_REG_COLS=8', '-DBF16_VEC_EPILOGUE=1'),
    'reg8x8_m128': ('-DBF16_ROWS=128', '-DBF16_REG_ROWS=8', '-DBF16_REG_COLS=8'),
    'reg8x8_lds32': ('-DBF16_REG_ROWS=8', '-DBF16_REG_COLS=8', '-DBF16_LDS_FP32=1'),
    'reg8x8_m128_epi': ('-DBF16_ROWS=128', '-DBF16_REG_ROWS=8', '-DBF16_REG_COLS=8', '-DBF16_VEC_EPILOGUE=1'),
    'reg8x8_m128_epi_occ': (
        '-DBF16_ROWS=128', '-DBF16_REG_ROWS=8', '-DBF16_REG_COLS=8',
        '-DBF16_VEC_EPILOGUE=1', '-DBF16_MIN_WAVES_PER_EU=6',
    ),
    'm128': (
        '-DBF16_ROWS=128', '-DBF16_REG_ROWS=8', '-DBF16_REG_COLS=8',
        '-DBF16_VEC_EPILOGUE=1', '-DBF16_MIN_WAVES_PER_EU=6',
    ),
    'reg8x8_n128_epi': ('-DBF16_ROWS=64', '-DBF16_COLS=128', '-DBF16_REG_ROWS=8', '-DBF16_REG_COLS=8', '-DBF16_VEC_EPILOGUE=1'),
    'reg8x8_lds32_epi': ('-DBF16_REG_ROWS=8', '-DBF16_REG_COLS=8', '-DBF16_LDS_FP32=1', '-DBF16_VEC_EPILOGUE=1'),
    'reg8x8_m128n128': ('-DBF16_ROWS=128', '-DBF16_COLS=128', '-DBF16_REG_ROWS=8', '-DBF16_REG_COLS=8'),
    'reg8x8_m128n128_epi': ('-DBF16_ROWS=128', '-DBF16_COLS=128', '-DBF16_REG_ROWS=8', '-DBF16_REG_COLS=8', '-DBF16_VEC_EPILOGUE=1'),
}
# (rows, reg_rows, reg_cols, unroll, lds_prefetch[, vec_epilogue, lds_fp32[, cols[, bounded_occ]]])
EXPECTED_CONFIG = {
    'control': (64, 4, 4, 4, False),
    'rows32': (32, 4, 4, 4, False),
    'reg8': (64, 8, 4, 4, False),
    'unroll8': (64, 4, 4, 8, False),
    'reg8x8': (64, 8, 8, 4, False),
    'lds_prefetch': (64, 4, 4, 4, True),
    'reg8x8_epi': (64, 8, 8, 4, False, True, False),
    'reg8x8_m128': (128, 8, 8, 4, False, False, False),
    'reg8x8_lds32': (64, 8, 8, 4, False, False, True),
    'reg8x8_m128_epi': (128, 8, 8, 4, False, True, False),
    'reg8x8_m128_epi_occ': (128, 8, 8, 4, False, True, False, 64, True),
    'm128': (128, 8, 8, 4, False, True, False, 64, True),
    'reg8x8_n128_epi': (64, 8, 8, 4, False, True, False, 128),
    'reg8x8_lds32_epi': (64, 8, 8, 4, False, True, True),
    'reg8x8_m128n128': (128, 8, 8, 4, False, False, False, 128),
    'reg8x8_m128n128_epi': (128, 8, 8, 4, False, True, False, 128),
}

# Frozen predeclared clock-matching rules (v2) for paired rounds.
# Time-weighted mean SCLK uses trapezoidal integration across [t_first, t_last]
# using sample midpoints without extrapolating outside observed sample times.
CLOCK_MATCHED_RULE = {
    'version': 2,
    'sclk_statistic': 'time_weighted_mean',
    'min_samples_per_side': 5,
    'min_sample_span_fraction': 0.75,
    'max_sample_gap_ms': 12.0,
    'max_pair_sclk_diff_pct': 5.0,
    'min_matched_pairs': 4,
    'require_both_orders': True,
}


def build(directory, candidate_flags, *, module_name='rdna2_candidate', arch=None):
    # The binding resolves linear.so relative to __file__. Load a private copy
    # of the unmodified binding so both shared objects can run interleaved.
    target_arch = rdna2_build.validate_arch(arch) if arch is not None else rdna2_build.detect_arch()
    source = shutil.copy(ROOT / 'rdna2.py', directory)
    lib_path = Path(directory) / rdna2_build.library_filename('control', target_arch)
    flags = [*BASE_FLAGS, f'--offload-arch={target_arch}']
    cmd = [rdna2_build.find_hipcc(), *flags, *candidate_flags, str(ROOT / 'linear.hip'), '-o', str(lib_path)]
    subprocess.run(cmd, check=True)
    spec = importlib.util.spec_from_file_location(module_name, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, lib_path


def _percentile(sorted_vals, frac):
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = frac * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _distribution(values):
    q1, med, q3 = quantiles(values, n=4, method='inclusive')
    lo, hi = min(values), max(values)
    return {
        'min': lo,
        'q1': q1,
        'median': med,
        'q3': q3,
        'max': hi,
        'iqr': q3 - q1,
        'spread_pct': 100 * (hi - lo) / med if med else 0.0,
    }


def _time_weighted_mean(points):
    """Trapezoidal time-weighted mean over (t_ns, value) pairs.

    Integrates over [t_0, t_{n-1}] without extrapolating past edge samples.
    """
    if not points:
        return None
    if len(points) == 1:
        return points[0][1]
    span = points[-1][0] - points[0][0]
    if span <= 0:
        return fmean(v for _, v in points)
    area = 0.0
    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        area += 0.5 * (v0 + v1) * (t1 - t0)
    return area / span


def validate_recorder(round_windows, times, rounds=ROUNDS, steps=STEPS, *, reverse_start=False):
    """Verify recorder entries match expected alternating pairs and round_ms."""
    if len(round_windows) != 2 * rounds:
        raise ValueError(f'expected {2 * rounds} recorded windows, got {len(round_windows)}')
    seen = set()
    prev_end = None
    for idx, (round_idx, backend, start, end) in enumerate(round_windows):
        if round_idx != idx // 2:
            raise ValueError(f'out-of-order round index {round_idx} at position {idx}')
        expected = ('control', 'candidate')
        if (round_idx % 2 == 1) != bool(reverse_start):
            expected = expected[::-1]
        if backend != expected[idx % 2]:
            raise ValueError(f'unexpected backend order at position {idx}: got {backend}, expected {expected[idx % 2]}')
        key = (round_idx, backend)
        if key in seen:
            raise ValueError(f'duplicate window for {key}')
        seen.add(key)
        if end <= start:
            raise ValueError(f'nonpositive duration for {key}: {start}..{end}')
        if prev_end is not None and start < prev_end:
            raise ValueError(f'overlapping windows at {key}: {start} < {prev_end}')
        prev_end = end
        recorded_ms = (end - start) / (steps * 1e6)
        if abs(recorded_ms - times[backend][round_idx]) > 1e-6:
            raise ValueError(
                f'timing mismatch for {key}: recorder={recorded_ms} vs round_ms={times[backend][round_idx]}'
            )


def _finite_or_none(val):
    return val if isinstance(val, (int, float)) and math.isfinite(val) else None


def summarize_telemetry(round_windows, raw_samples, steps=STEPS):
    """Join raw hwmon samples strictly inside each recorded round window."""
    if not raw_samples:
        raise RuntimeError('No readable hwmon samples')
    t0 = min(raw_samples[0][0], round_windows[0][2])
    raw_out = [
        {'start_ns': a - t0, 'end_ns': b - t0, **{k: _finite_or_none(v) for k, v in vals.items()}}
        for a, b, vals in raw_samples
    ]
    by_round = {}
    round_entries = []
    seen_in_round = {}
    for round_idx, backend, start, end in round_windows:
        order_in_round = seen_in_round.get(round_idx, 0)
        seen_in_round[round_idx] = order_in_round + 1
        win_samples = [(a, b, v) for a, b, v in raw_samples if start <= a and b <= end]
        win_dur_ns = end - start
        entry = {
            'round': round_idx,
            'backend': backend,
            'order_in_round': order_in_round,
            'start_ns': start - t0,
            'end_ns': end - t0,
            'step_ms': win_dur_ns / (steps * 1e6),
            'samples': len(win_samples),
            'clock_valid': False,
        }
        if win_samples:
            mids = [0.5 * (a + b) for a, b, _ in win_samples]
            first_offset_ms = (mids[0] - start) / 1e6
            last_offset_ms = (end - mids[-1]) / 1e6
            span_frac = (mids[-1] - mids[0]) / win_dur_ns if len(mids) >= 2 and win_dur_ns > 0 else 0.0
            gaps_ms = [first_offset_ms, last_offset_ms] + [
                (mids[j + 1] - mids[j]) / 1e6 for j in range(len(mids) - 1)
            ]
            sclk = [v.get('sclk_mhz') for _, _, v in win_samples]
            mclk = [v.get('mclk_mhz') for _, _, v in win_samples]
            power = [v.get('power_w') for _, _, v in win_samples]
            junc = [v.get('junction_c') for _, _, v in win_samples]
            sclk_valid = all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in sclk)
            entry.update({
                'clock_valid': sclk_valid,
                'sample_span_fraction': span_frac,
                'first_sample_offset_ms': first_offset_ms,
                'last_sample_offset_ms': last_offset_ms,
                'max_sample_gap_ms': max(gaps_ms),
            })
            if sclk_valid:
                sclk_sorted = sorted(sclk)
                sclk_med = median(sclk)
                sclk_mean = fmean(sclk)
                sclk_tw = _time_weighted_mean(list(zip(mids, sclk)))
                sclk_spread = sclk_sorted[-1] - sclk_sorted[0]
                entry.update({
                    'sclk_median_mhz': sclk_med,
                    'sclk_mean_mhz': sclk_mean,
                    'sclk_time_weighted_mean_mhz': sclk_tw,
                    'sclk_std_mhz': pstdev(sclk) if len(sclk) >= 2 else 0.0,
                    'sclk_p10_mhz': _percentile(sclk_sorted, 0.10),
                    'sclk_p90_mhz': _percentile(sclk_sorted, 0.90),
                    'sclk_min_mhz': sclk_sorted[0],
                    'sclk_max_mhz': sclk_sorted[-1],
                    'sclk_spread_mhz': sclk_spread,
                    'sclk_spread_pct': 100 * sclk_spread / sclk_med,
                })
            else:
                for field in ('sclk_median_mhz', 'sclk_mean_mhz', 'sclk_time_weighted_mean_mhz',
                              'sclk_std_mhz', 'sclk_p10_mhz', 'sclk_p90_mhz',
                              'sclk_min_mhz', 'sclk_max_mhz', 'sclk_spread_mhz', 'sclk_spread_pct'):
                    entry[field] = None
            for prefix, vals, suffix in (('mclk', mclk, 'mhz'), ('power', power, 'w'), ('junction', junc, 'c')):
                finite_vals = [x for x in vals if isinstance(x, (int, float)) and math.isfinite(x)]
                if len(finite_vals) == len(vals):
                    entry[f'{prefix}_median_{suffix}'] = median(finite_vals)
                    entry[f'{prefix}_min_{suffix}'] = min(finite_vals)
                    entry[f'{prefix}_max_{suffix}'] = max(finite_vals)
                else:
                    entry[f'{prefix}_median_{suffix}'] = None
                    entry[f'{prefix}_min_{suffix}'] = None
                    entry[f'{prefix}_max_{suffix}'] = None
        round_entries.append(entry)
        by_round.setdefault(round_idx, {})[backend] = entry
    return round_entries, by_round, raw_out


def summarize_order_effects(times, by_round=None, round_windows=None, rounds=ROUNDS):
    """Stratify paired reductions by whether control or candidate ran first."""
    groups = {'control_first': [], 'candidate_first': []}
    for i in range(rounds):
        if by_round is not None:
            ctrl_first = by_round[i]['control']['order_in_round'] == 0
        else:
            first_backend = round_windows[2 * i][1]
            ctrl_first = first_backend == 'control'
        red = 100 * (1 - times['candidate'][i] / times['control'][i])
        key = 'control_first' if ctrl_first else 'candidate_first'
        groups[key].append((i, red, times['candidate'][i] < times['control'][i]))
    out = {}
    for key, items in groups.items():
        reds = [r for _, r, _ in items]
        out[key] = {
            'rounds': [i for i, _, _ in items],
            'count': len(items),
            'median_paired_reduction_pct': median(reds) if reds else None,
            'wins': sum(w for _, _, w in items),
        }
    return out


def clock_matched_summary(times, by_round, *, rule=CLOCK_MATCHED_RULE, rounds=ROUNDS):
    """Apply frozen v2 clock-matching criteria and return diagnostics for every pair."""
    min_samples = rule['min_samples_per_side']
    min_span = rule['min_sample_span_fraction']
    max_gap = rule['max_sample_gap_ms']
    max_diff = rule['max_pair_sclk_diff_pct']
    min_pairs = rule['min_matched_pairs']
    require_both_orders = rule['require_both_orders']
    stat_key = {
        'time_weighted_mean': 'sclk_time_weighted_mean_mhz',
        'mean': 'sclk_mean_mhz',
        'median': 'sclk_median_mhz',
    }[rule['sclk_statistic']]

    matched = []
    pair_diagnostics = []
    for i in range(rounds):
        ctrl = by_round[i]['control']
        cand = by_round[i]['candidate']
        ctrl_first = ctrl['order_in_round'] == 0
        reasons = []
        if ctrl['samples'] < min_samples or cand['samples'] < min_samples:
            reasons.append('insufficient_samples')
        if not ctrl.get('clock_valid') or not cand.get('clock_valid'):
            if ctrl['samples'] > 0 or cand['samples'] > 0:
                reasons.append('invalid_clock')
        if ctrl['samples'] > 0 and cand['samples'] > 0:
            if (ctrl['sample_span_fraction'] < min_span or
                    cand['sample_span_fraction'] < min_span):
                reasons.append('insufficient_sample_span')
            if (ctrl['max_sample_gap_ms'] > max_gap or
                    cand['max_sample_gap_ms'] > max_gap):
                reasons.append('excess_sample_gap')

        pair_diff_pct = None
        pair_signed_diff_pct = None
        ctrl_sclk = ctrl.get(stat_key)
        cand_sclk = cand.get(stat_key)
        if ctrl.get('clock_valid') and cand.get('clock_valid') and ctrl_sclk and cand_sclk:
            hi_sclk = max(ctrl_sclk, cand_sclk)
            pair_diff_pct = 100 * abs(cand_sclk - ctrl_sclk) / hi_sclk
            pair_signed_diff_pct = 100 * (cand_sclk - ctrl_sclk) / ctrl_sclk
            if pair_diff_pct > max_diff:
                reasons.append('pair_clock_mismatch')
        elif 'insufficient_samples' not in reasons and 'invalid_clock' not in reasons:
            reasons.append('invalid_clock')

        is_matched = not reasons
        if is_matched:
            matched.append(i)

        def _diff(field):
            a, b = ctrl.get(field), cand.get(field)
            return (b - a) if (a is not None and b is not None) else None

        pair_diagnostics.append({
            'round': i,
            'control_first': ctrl_first,
            'control_samples': ctrl['samples'],
            'candidate_samples': cand['samples'],
            'control_sclk_mhz': ctrl_sclk,
            'candidate_sclk_mhz': cand_sclk,
            'pair_sclk_diff_pct': pair_diff_pct,
            'pair_sclk_signed_diff_pct': pair_signed_diff_pct,
            'pair_power_diff_w': _diff('power_median_w'),
            'pair_mclk_diff_mhz': _diff('mclk_median_mhz'),
            'pair_junction_diff_c': _diff('junction_median_c'),
            'paired_reduction_pct': 100 * (1 - times['candidate'][i] / times['control'][i]),
            'matched': is_matched,
            'reasons': reasons,
        })

    matched_orders = {by_round[i]['control']['order_in_round'] == 0 for i in matched}
    if len(matched) < min_pairs:
        status = 'insufficient_pairs'
    elif require_both_orders and len(matched_orders) < 2:
        status = 'single_order_only'
    else:
        status = 'ok'

    summary = {
        'rule': rule,
        'status': status,
        'matched_rounds': matched,
        'count': len(matched),
        'matched_control_first_count': sum(by_round[i]['control']['order_in_round'] == 0 for i in matched),
        'matched_candidate_first_count': sum(by_round[i]['control']['order_in_round'] != 0 for i in matched),
        'median_ms': None,
        'step_reduction_pct': None,
        'median_paired_reduction_pct': None,
        'wins': None,
        'pair_diagnostics': pair_diagnostics,
    }
    if status == 'ok':
        ctrl_vals = [times['control'][i] for i in matched]
        cand_vals = [times['candidate'][i] for i in matched]
        ctrl_med, cand_med = median(ctrl_vals), median(cand_vals)
        paired = [100 * (1 - c / b) for b, c in zip(ctrl_vals, cand_vals, strict=True)]
        summary.update({
            'median_ms': {'control': ctrl_med, 'candidate': cand_med},
            'step_reduction_pct': 100 * (1 - cand_med / ctrl_med),
            'median_paired_reduction_pct': median(paired),
            'wins': sum(c < b for b, c in zip(ctrl_vals, cand_vals, strict=True)),
        })
    return summary


def read_ac_online():
    for supply in sorted(Path('/sys/class/power_supply').glob('*')):
        type_file = supply / 'type'
        online_file = supply / 'online'
        if type_file.exists() and online_file.exists():
            try:
                if type_file.read_text().strip() == 'Mains':
                    return online_file.read_text().strip() == '1'
            except OSError:
                pass
    return None


def _provenance():
    def run_text(cmd):
        try:
            return subprocess.check_output(cmd, cwd=ROOT, text=True, stderr=subprocess.STDOUT).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    git_commit = run_text(['git', 'rev-parse', 'HEAD'])
    git_status = run_text(['git', 'status', '--porcelain'])
    hipcc_out = run_text(['hipcc', '--version'])
    hipcc_version = hipcc_out.splitlines()[0] if hipcc_out else None
    ac_online = read_ac_online()
    sources = {}
    for name in ('linear.hip', 'rdna2.py', 'rdna2_ops.py', 'train_bf16.py', 'profile_bf16.py',
                 'profile_report.py', 'sweep_bf16.py', 'confirm_bf16.py',
                 'train_gated_bf16.py', 'train_transformer_bf16.py', 'autoresearch.sh'):
        path = ROOT / name
        if path.exists():
            sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        'git_commit': git_commit,
        'git_dirty': bool(git_status) if git_status is not None else None,
        'source_sha256': sources,
        'torch': torch.__version__,
        'hip': torch.version.hip,
        'hipcc_version': hipcc_version,
        'ac_online': ac_online,
    }


def compare(candidate_layer, batch, sample_interval_s, *,
            baseline_layer=partial(BF16Linear, kernel='control'),
            telemetry_enabled=True, reverse_start=False, steps_per_round=STEPS):
    torch.manual_seed(SEED)
    x = torch.randn(batch, 1024, device='cuda')
    reference = autoencoder()
    with torch.no_grad():
        initial = torch.nn.functional.mse_loss(reference(x), x).item()
    models = {'control': autoencoder(baseline_layer), 'candidate': autoencoder(candidate_layer)}
    errors = {}
    for key, model in models.items():
        model.load_state_dict(reference.state_dict())
        errors[key] = preflight({'stock': reference, 'adapter': model}, x)
    opts = {key: torch.optim.AdamW(m.parameters(), lr=LR, eps=EPS) for key, m in models.items()}
    round_windows = []
    ops = {key: partial(train_step, m, opts[key], x) for key, m in models.items()}
    capture = None
    if telemetry_enabled:
        with sample_hwmon(sample_interval_s) as capture:
            times, _ = measure(ops, recorder=round_windows, reverse_start=reverse_start,
                               steps=steps_per_round)
    else:
        times, _ = measure(ops, recorder=round_windows, reverse_start=reverse_start,
                           steps=steps_per_round)
    validate_recorder(round_windows, times, steps=steps_per_round, reverse_start=reverse_start)

    expected_updates = WARMUP + ROUNDS * steps_per_round
    losses, medians, dists, validation = {}, {}, {}, {}
    for key, model in models.items():
        losses[key] = evaluate(reference, model, x)
        validation[key] = validate_update(model, opts[key], initial, losses[key],
                                          expected_steps=expected_updates)
        medians[key] = median(times[key])
        dists[key] = _distribution(times[key])
    rel_mse_gap = abs(losses['candidate'] - losses['control']) / max(losses['control'], 1e-12)
    if rel_mse_gap > MAX_LOSS_GAP:
        raise RuntimeError(f'excess loss gap: {losses} (rel={rel_mse_gap})')
    paired_reduction = [
        100 * (1 - c / b) for b, c in zip(times['control'], times['candidate'], strict=True)
    ]
    pq1, pmed, pq3 = quantiles(paired_reduction, n=4, method='inclusive')
    run_result = {
        'batch': batch,
        'steps_per_round': steps_per_round,
        'preflight_rel_l2': errors,
        'preflight_max_rel_l2': {k: max(v.values()) for k, v in errors.items()},
        'initial_mse': initial,
        'final_mse': losses,
        'relative_mse_gap': rel_mse_gap,
        'validation': validation,
        'round_ms': times,
        'median_ms': medians,
        'distribution_ms': dists,
        'paired_reduction_pct': paired_reduction,
        'paired_reduction_quartiles_pct': {'q1': pq1, 'median': pmed, 'q3': pq3},
        'median_paired_reduction_pct': pmed,
        'step_reduction_pct': 100 * (1 - medians['candidate'] / medians['control']),
        'wins': sum(c < b for b, c in zip(times['control'], times['candidate'], strict=True)),
    }
    if telemetry_enabled:
        round_telemetry, by_round, raw_out = summarize_telemetry(round_windows, capture.samples,
                                                                steps=steps_per_round)
        run_result.update({
            'hwmon_device': capture.device_info,
            'sampler_health': capture.health(),
            'order_stratified': summarize_order_effects(times, by_round=by_round),
            'clock_matched': clock_matched_summary(times, by_round),
            'round_telemetry': round_telemetry,
            'raw_samples': raw_out,
        })
    else:
        run_result.update({
            'hwmon_device': None,
            'sampler_health': None,
            'order_stratified': summarize_order_effects(times, round_windows=round_windows),
            'clock_matched': None,
            'round_telemetry': None,
            'raw_samples': None,
        })
    return run_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=CANDIDATES)
    parser.add_argument('--baseline', choices=CANDIDATES, default='control',
                        help='baseline variant to compare against (default: control)')
    parser.add_argument('--batch', type=int, nargs='+', choices=(128, 512, 1024),
                        default=[128, 512, 1024])
    parser.add_argument('--sample-interval-ms', type=float, default=5.0,
                        help='hwmon polling interval in milliseconds (default: 5.0)')
    parser.add_argument('--no-telemetry', action='store_true',
                        help='disable hwmon background polling (for perturbation checks)')
    parser.add_argument('--reverse-start', action='store_true',
                        help='start warmup and round 0 with candidate before control')
    parser.add_argument('--steps-per-round', type=int, default=STEPS,
                        help=f'updates per timed round (default: {STEPS}, primary 45-update protocol; '
                             'non-default runs are tagged as diagnostic)')
    args = parser.parse_args()
    if not math.isfinite(args.sample_interval_ms) or args.sample_interval_ms <= 0:
        parser.error('--sample-interval-ms must be finite and positive')
    if args.steps_per_round <= 0:
        parser.error('--steps-per-round must be positive')
    props = torch.cuda.get_device_properties(0)
    if not torch.version.hip or not rdna2_build.is_rdna2_arch(props.gcnArchName):
        parser.error(f'expected an RDNA 2 ROCm GPU, got {props.name} ({props.gcnArchName})')
    profile_path = Path('/sys/firmware/acpi/platform_profile')
    baseline_flags = CANDIDATES[args.baseline]
    candidate_flags = CANDIDATES[args.variant]
    protocol = (
        'primary_45_updates'
        if args.steps_per_round == STEPS
        else f'diagnostic_{args.steps_per_round}_steps_per_round'
    )
    result = {
        'gpu': props.name,
        'arch': props.gcnArchName,
        'precision': 'bf16',
        'protocol': protocol,
        'profile': profile_path.read_text().strip() if profile_path.exists() else None,
        'provenance': _provenance(),
        'baseline': args.baseline,
        'baseline_expected_config': list(EXPECTED_CONFIG[args.baseline]),
        'baseline_flags': list(baseline_flags),
        'variant': args.variant,
        'expected_config': list(EXPECTED_CONFIG[args.variant]),
        'flags': FLAGS,
        'candidate_flags': list(candidate_flags),
        'widths': [1024, 2048, 1024],
        'adamw': {'lr': LR, 'eps': EPS},
        'seed': SEED,
        'rounds': ROUNDS,
        'warmup': WARMUP,
        'steps_per_round': args.steps_per_round,
        'start_order': 'candidate_first' if args.reverse_start else 'control_first',
        'telemetry_enabled': not args.no_telemetry,
        'sample_interval_ms': None if args.no_telemetry else args.sample_interval_ms,
        'runs': [],
    }
    with ExitStack() as stack:
        cand_dir = stack.enter_context(tempfile.TemporaryDirectory())
        candidate, candidate_lib = build(cand_dir, candidate_flags, module_name='rdna2_candidate')
        candidate_layer = partial(candidate.BF16Linear, kernel='control')
        if args.baseline == 'control':
            baseline_layer = partial(BF16Linear, kernel='control')
            baseline_lib = ROOT / 'linear.so'
        else:
            base_dir = stack.enter_context(tempfile.TemporaryDirectory())
            baseline_mod, baseline_lib = build(base_dir, baseline_flags, module_name='rdna2_baseline')
            baseline_layer = partial(baseline_mod.BF16Linear, kernel='control')
        ctrl_isa = isa(baseline_lib, expected_config=EXPECTED_CONFIG[args.baseline])
        cand_isa = isa(candidate_lib, expected_config=EXPECTED_CONFIG[args.variant])
        validate_isa_resources(ctrl_isa, EXPECTED_CONFIG[args.baseline])
        validate_isa_resources(cand_isa, EXPECTED_CONFIG[args.variant])
        isa_info = {'control': ctrl_isa, 'candidate': cand_isa}
        if args.variant == args.baseline:
            import profile_report
            norm_cfg = profile_report._normalize_config(EXPECTED_CONFIG[args.baseline])
            train_keys = [profile_report._config_key(role, norm_cfg) for role in ('forward', 'dx', 'dw')]
            isa_info['training_disasm_identical'] = all(
                ctrl_isa['kernels'][k]['disasm_sha256'] == cand_isa['kernels'][k]['disasm_sha256']
                for k in train_keys
            )
            if not isa_info['training_disasm_identical']:
                raise RuntimeError('A/A baseline and candidate training disassembly differ (stale linear.so?)')
        result['isa'] = isa_info
        for batch in args.batch:
            result['runs'].append(compare(
                candidate_layer,
                batch,
                args.sample_interval_ms / 1000.0,
                baseline_layer=baseline_layer,
                telemetry_enabled=not args.no_telemetry,
                reverse_start=args.reverse_start,
                steps_per_round=args.steps_per_round,
            ))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
