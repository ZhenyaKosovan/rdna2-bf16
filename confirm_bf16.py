"""Three-backend 45-update BF16 confirmation: stock vs 4x4 control vs finalist.

Uses a balanced 6-permutation schedule across 8 rounds (all 6 permutations for
rounds 0..5, then the starting permutation and its reverse for rounds 6..7) so
no backend sits permanently in the middle. Verifies <=1% initial relative L2 and
<=2% final MSE against stock, plus exact parameter, gradient, and AdamW state
equality between control and candidate.
"""

import argparse
from functools import partial
import itertools
import json
from pathlib import Path
from statistics import median
import tempfile
import time

import torch

from profile_bf16 import sample_hwmon
from profile_report import isa, validate_isa_resources
from sweep_bf16 import (CANDIDATES, EXPECTED_CONFIG, FLAGS, ROOT, _distribution,
                        _provenance, build, read_ac_online, summarize_telemetry)
from train_bf16 import (BATCH, BF16Linear, EPS, LR, MAX_LOSS_GAP, ROUNDS, SEED,
                        STEPS, WARMUP, autoencoder, evaluate, forward, preflight,
                        train_step, validate_update)

PERMS = list(itertools.permutations(('stock', 'control', 'candidate')))


def build_schedule(start_perm=0, rounds=ROUNDS):
    rotated = PERMS[start_perm % len(PERMS):] + PERMS[:start_perm % len(PERMS)]
    schedule = list(rotated[:min(rounds, len(rotated))])
    if len(schedule) < rounds:
        schedule.append(rotated[0])
    if len(schedule) < rounds:
        schedule.append(tuple(reversed(rotated[0])))
    while len(schedule) < rounds:
        schedule.append(rotated[len(schedule) % len(rotated)])
    return schedule


def measure_balanced(operations, schedule, *, backward=False, recorder=None, steps=STEPS):
    samples = {key: [] for key in operations}
    peaks = {}
    for key in schedule[0]:
        op = operations[key]
        for _ in range(WARMUP):
            op()
        torch.cuda.synchronize()
        if backward:
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            op()
            torch.cuda.synchronize()
            peaks[key] = torch.cuda.max_memory_allocated() - before
    for round_idx, order in enumerate(schedule):
        for key in order:
            op = operations[key]
            start = time.perf_counter_ns()
            for _ in range(steps):
                op()
            torch.cuda.synchronize()
            end = time.perf_counter_ns()
            samples[key].append((end - start) / (steps * 1e6))
            if recorder is not None:
                recorder.append((round_idx, key, start, end))
    return samples, peaks


def validate_three_backend_recorder(round_windows, times, schedule, steps=STEPS):
    expected_len = len(schedule) * 3
    if len(round_windows) != expected_len:
        raise ValueError(f'expected {expected_len} windows, got {len(round_windows)}')
    prev_end = None
    for idx, (round_idx, backend, start, end) in enumerate(round_windows):
        exp_round = idx // 3
        exp_backend = schedule[exp_round][idx % 3]
        if round_idx != exp_round or backend != exp_backend:
            raise ValueError(f'schedule mismatch at {idx}: got {(round_idx, backend)}, expected {(exp_round, exp_backend)}')
        if end <= start or (prev_end is not None and start < prev_end):
            raise ValueError(f'invalid window timestamps at {idx}: {start}..{end}')
        prev_end = end
        rec_ms = (end - start) / (steps * 1e6)
        if abs(rec_ms - times[backend][round_idx]) > 1e-6:
            raise ValueError(f'timing mismatch at {(round_idx, backend)}')


def _bitwise_equal(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    a_c, b_c = a.detach().contiguous(), b.detach().contiguous()
    if a_c.dtype == torch.bfloat16:
        return torch.equal(a_c.view(torch.uint16), b_c.view(torch.uint16))
    if a_c.dtype == torch.float32:
        return torch.equal(a_c.view(torch.int32), b_c.view(torch.int32))
    return torch.equal(a_c, b_c)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', nargs='?', default='m128', choices=CANDIDATES)
    parser.add_argument('--baseline', default='control', choices=CANDIDATES,
                        help='baseline HIP kernel variant to compare against (default: control)')
    parser.add_argument('--start-perm', type=int, default=0, choices=range(6),
                        help='starting permutation index (0..5) for 3-backend rotation')
    parser.add_argument('--sample-interval-ms', type=float, default=5.0)
    args = parser.parse_args()
    props = torch.cuda.get_device_properties(0)
    import rdna2_build
    from contextlib import ExitStack
    if not torch.version.hip or not rdna2_build.is_rdna2_arch(props.gcnArchName):
        parser.error(f'expected an RDNA 2 ROCm GPU, got {props.name} ({props.gcnArchName})')
    profile_path = Path('/sys/firmware/acpi/platform_profile')
    ac_online_start = read_ac_online()
    schedule = build_schedule(args.start_perm, ROUNDS)
    base_flags = CANDIDATES[args.baseline]
    cand_flags = CANDIDATES[args.variant]

    with ExitStack() as stack:
        cand_dir = stack.enter_context(tempfile.TemporaryDirectory())
        cand_mod, cand_lib = build(cand_dir, cand_flags, module_name='rdna2_confirm_candidate')
        if args.baseline == 'control':
            ctrl_lib = ROOT / 'linear.so'
            ctrl_layer = partial(BF16Linear, kernel='control')
        else:
            base_dir = stack.enter_context(tempfile.TemporaryDirectory())
            base_mod, ctrl_lib = build(base_dir, base_flags, module_name='rdna2_confirm_baseline')
            ctrl_layer = partial(base_mod.BF16Linear, kernel='control')
        ctrl_isa = isa(ctrl_lib, expected_config=EXPECTED_CONFIG[args.baseline])
        cand_isa = isa(cand_lib, expected_config=EXPECTED_CONFIG[args.variant])
        validate_isa_resources(ctrl_isa, EXPECTED_CONFIG[args.baseline])
        validate_isa_resources(cand_isa, EXPECTED_CONFIG[args.variant])

        torch.manual_seed(SEED)
        batch = torch.randn(BATCH, 1024, device='cuda')
        models = {
            'stock': autoencoder(),
            'control': autoencoder(ctrl_layer),
            'candidate': autoencoder(partial(cand_mod.BF16Linear, kernel='control')),
        }
        init_state = models['stock'].state_dict()
        models['control'].load_state_dict(init_state)
        models['candidate'].load_state_dict(init_state)
        reference = autoencoder()
        initial_mse = evaluate(reference, models['stock'], batch)

        # Preflight vs stock AND exact bitwise control vs candidate initial outputs/grads
        errors = {
            'control': preflight({'stock': models['stock'], 'adapter': models['control']}, batch),
            'candidate': preflight({'stock': models['stock'], 'adapter': models['candidate']}, batch),
        }
        def initial_tensors(m):
            x = batch.detach().requires_grad_()
            y, loss = forward(m, x)
            leaves = (x, *m.parameters())
            grads = torch.autograd.grad(loss, leaves)
            return y.detach(), grads

        ctrl_y, ctrl_g = initial_tensors(models['control'])
        cand_y, cand_g = initial_tensors(models['candidate'])
        if not _bitwise_equal(ctrl_y, cand_y):
            raise RuntimeError('initial prediction mismatch between control and candidate')
        for idx, (g1, g2) in enumerate(zip(ctrl_g, cand_g, strict=True)):
            if not _bitwise_equal(g1, g2):
                raise RuntimeError(f'initial gradient[{idx}] mismatch between control and candidate')

        # Isolated backward timing and peak extra allocations
        bwd_ops = {}
        for key, model in models.items():
            _, loss = forward(model, batch)
            bwd_ops[key] = partial(torch.autograd.grad, loss, tuple(model.parameters()), retain_graph=True)
        backward_ms, backward_peaks = measure_balanced(bwd_ops, schedule, backward=True)

        # Full 45-update training with background hwmon telemetry
        opts = {key: torch.optim.AdamW(m.parameters(), lr=LR, eps=EPS) for key, m in models.items()}
        step_ops = {key: partial(train_step, m, opts[key], batch) for key, m in models.items()}
        round_windows = []
        with sample_hwmon(args.sample_interval_ms / 1000.0) as capture:
            step_ms, _ = measure_balanced(step_ops, schedule, recorder=round_windows)
        validate_three_backend_recorder(round_windows, step_ms, schedule)

        # Validate every backend against stock + exact control-vs-candidate final state
        backends_out = {}
        for key, model in models.items():
            final_mse = evaluate(reference, model, batch)
            val = validate_update(model, opts[key], initial_mse, final_mse,
                                  expected_steps=WARMUP + ROUNDS * STEPS)
            backends_out[key] = {
                **val,
                'backward_peak_extra_bytes': backward_peaks[key],
                'backward_ms': backward_ms[key],
                'backward_distribution_ms': _distribution(backward_ms[key]),
                'step_ms': step_ms[key],
                'step_distribution_ms': _distribution(step_ms[key]),
                'median_backward_ms': median(backward_ms[key]),
                'median_step_ms': median(step_ms[key]),
            }

        stock_mse = backends_out['stock']['final_mse']
        mse_gaps_vs_stock = {}
        for key in ('control', 'candidate'):
            gap = abs(backends_out[key]['final_mse'] - stock_mse) / max(stock_mse, 1e-12)
            if gap > MAX_LOSS_GAP:
                raise RuntimeError(f'{key}: final MSE gap vs stock {gap} exceeds {MAX_LOSS_GAP}')
            mse_gaps_vs_stock[key] = gap

        # Exact bitwise final parameter, gradient, and AdamW state equality (control == candidate)
        for (name, pc), (_, pk) in zip(
            models['control'].named_parameters(), models['candidate'].named_parameters(), strict=True
        ):
            if not _bitwise_equal(pc, pk):
                raise RuntimeError(f'final parameter mismatch control vs candidate: {name}')
            if not _bitwise_equal(pc.grad, pk.grad):
                raise RuntimeError(f'final gradient mismatch control vs candidate: {name}')
            sc, sk = opts['control'].state[pc], opts['candidate'].state[pk]
            for s_key in ('step', 'exp_avg', 'exp_avg_sq'):
                if not _bitwise_equal(sc[s_key], sk[s_key]):
                    raise RuntimeError(f'final AdamW state[{s_key}] mismatch control vs candidate: {name}')

        round_telemetry, _, raw_samples_out = summarize_telemetry(round_windows, capture.samples)
        result = {
            'precision': 'bf16',
            'protocol': 'three_backend_primary_45_updates',
            'gpu': props.name,
            'arch': props.gcnArchName,
            'profile': profile_path.read_text().strip() if profile_path.exists() else None,
            'ac_online_start': ac_online_start,
            'ac_online_end': read_ac_online(),
            'provenance': _provenance(),
            'baseline': args.baseline,
            'baseline_flags': list(base_flags),
            'baseline_expected_config': list(EXPECTED_CONFIG[args.baseline]),
            'variant': args.variant,
            'candidate_flags': list(cand_flags),
            'expected_config': list(EXPECTED_CONFIG[args.variant]),
            'seed': SEED,
            'batch': BATCH,
            'widths': [1024, 2048, 1024],
            'adamw': {'lr': LR, 'eps': EPS},
            'warmup': WARMUP,
            'rounds': ROUNDS,
            'steps_per_round': STEPS,
            'start_perm': args.start_perm,
            'schedule': [list(p) for p in schedule],
            'initial_mse': initial_mse,
            'preflight_rel_l2_vs_stock': errors,
            'preflight_max_rel_l2_vs_stock': {k: max(v.values()) for k, v in errors.items()},
            'control_candidate_exact_initial_match': True,
            'control_candidate_exact_final_state_match': True,
            'relative_mse_gap_vs_stock': mse_gaps_vs_stock,
            'speedup_vs_stock': {
                key: {
                    phase: backends_out['stock'][f'median_{phase}_ms'] / backends_out[key][f'median_{phase}_ms']
                    for phase in ('backward', 'step')
                }
                for key in ('control', 'candidate')
            },
            'candidate_vs_control_reduction_pct': {
                phase: 100 * (1 - backends_out['candidate'][f'median_{phase}_ms'] /
                              backends_out['control'][f'median_{phase}_ms'])
                for phase in ('backward', 'step')
            },
            'backends': backends_out,
            'hwmon_device': capture.device_info,
            'sampler_health': capture.health(),
            'round_telemetry': round_telemetry,
            'raw_samples': raw_samples_out,
            'isa': {'control': ctrl_isa, 'candidate': cand_isa},
        }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
