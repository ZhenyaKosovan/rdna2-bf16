"""Milestone 4 validation: bias-free residual SwiGLU block, changing minibatches,
second seed, held-out shape, checkpoint reload, memory breakdown, and explicit
model-level fallback policy.
"""

import argparse
from functools import partial
import json
import math
from pathlib import Path
from statistics import median
import tempfile
import time

import torch
from torch import nn
import torch.nn.functional as F

from profile_bf16 import sample_hwmon
from profile_report import isa, validate_isa_resources
from rdna2 import DispatchLinear, bf16_linear as _root_bf16_linear

control_bf16_linear = partial(_root_bf16_linear, kernel='control')
from sweep_bf16 import (CANDIDATES, EXPECTED_CONFIG, ROOT, _distribution,
                        _provenance, build, clock_matched_summary, read_ac_online,
                        summarize_order_effects, summarize_telemetry,
                        validate_recorder)
from train_bf16 import EPS, LR, MAX_LOSS_GAP, MAX_REL_L2, ROUNDS, STEPS, WARMUP

# Frozen Milestone 4 validation matrix.
CASES = {
    'primary_1769': {'batch': 1024, 'width': 1024, 'hidden': 2048, 'seed': 1769, 'supported': True},
    'primary_792': {'batch': 1024, 'width': 1024, 'hidden': 2048, 'seed': 792, 'supported': True},
    'heldout_1769': {'batch': 768, 'width': 768, 'hidden': 2304, 'seed': 1769, 'supported': True},
    'heldout_792': {'batch': 768, 'width': 768, 'hidden': 2304, 'seed': 792, 'supported': True},
    'fallback_1000': {'batch': 1000, 'width': 1024, 'hidden': 2048, 'seed': 1769, 'supported': False},
}
EVAL_UPDATES = (0, 5, 15, 25, 35, 45)
CKPT_UPDATE = 20
TOTAL_VAL_UPDATES = 45


class GatedBlock(nn.Module):
    """Bias-free residual SwiGLU block."""

    def __init__(self, width, hidden, layer_factory):
        super().__init__()
        self.gate = layer_factory(width, hidden, bias=False)
        self.up = layer_factory(width, hidden, bias=False)
        self.down = layer_factory(hidden, width, bias=False)

    def forward(self, x):
        h = F.silu(self.gate(x)) * self.up(x)
        return x + self.down(h)

    def dispatch_stats(self):
        layers = (self.gate, self.up, self.down)
        if not all(isinstance(l, DispatchLinear) for l in layers):
            return None
        fallbacks = {}
        for l in layers:
            for k, v in l.fallback_counts.items():
                fallbacks[k] = fallbacks.get(k, 0) + v
        return {
            'adapter_calls': sum(l.adapter_calls for l in layers),
            'stock_calls': sum(l.stock_calls for l in layers),
            'fallback_counts': fallbacks,
        }

    def reset_dispatch_stats(self):
        for l in (self.gate, self.up, self.down):
            if isinstance(l, DispatchLinear):
                l.reset_stats()


def _make_dataset(batch, width, hidden, seed, num_batches):
    """Generate frozen FP32 teacher targets and changing GPU minibatches + held-out eval."""
    torch.manual_seed(seed + 10000)
    teacher = GatedBlock(width, hidden, nn.Linear).cuda()
    teacher.eval()
    torch.manual_seed(seed + 20000)
    train_x = [torch.randn(batch, width, device='cuda') for _ in range(num_batches)]
    eval_x = torch.randn(batch, width, device='cuda')
    with torch.no_grad():
        train_y = [teacher(x) for x in train_x]
        eval_y = teacher(eval_x)
    return train_x, train_y, eval_x, eval_y


def _forward_loss(model, x, target):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        y = model(x)
        loss = F.mse_loss(y.float(), target)
    if loss.dtype != torch.float32:
        raise RuntimeError(f'unexpected loss dtype: {loss.dtype}')
    return y, loss


@torch.no_grad()
def _eval_common(reference, model, eval_x, eval_y):
    reference.load_state_dict(model.state_dict(), strict=True)
    return F.mse_loss(reference(eval_x), eval_y).item()


def _preflight_gated(models, x0, y0, *, expect_exact_control_cand=True):
    """Verify projection BF16 dtypes, <=1% rel L2 vs stock, and exact control==candidate."""
    def capture(model):
        proj_dtypes = {}
        hooks = []
        for name in ('gate', 'up', 'down'):
            mod = getattr(model, name)
            hooks.append(mod.register_forward_hook(
                lambda _m, _inp, out, n=name: proj_dtypes.__setitem__(n, out.dtype)
            ))
        try:
            x = x0.detach().requires_grad_()
            y, loss = _forward_loss(model, x, y0)
            inputs = {'input': x, **dict(model.named_parameters())}
            grads = torch.autograd.grad(loss, tuple(inputs.values()))
        finally:
            for h in hooks:
                h.remove()
        if any(dt != torch.bfloat16 for dt in proj_dtypes.values()):
            raise RuntimeError(f'expected BF16 projection outputs, got {proj_dtypes}')
        if any(g.dtype != torch.float32 for g in grads):
            raise RuntimeError('expected FP32 master gradients')
        out = {'prediction': y.detach(), **dict(zip(inputs, grads, strict=True))}
        if not all(torch.isfinite(t).all().item() for t in out.values()):
            raise RuntimeError('nonfinite initial prediction or gradient')
        return out

    ref = capture(models['stock'])
    errors = {}
    captured = {'stock': ref}
    for key in models:
        if key == 'stock':
            continue
        actual = capture(models[key])
        captured[key] = actual
        errs = {}
        for name, expected in ref.items():
            val = actual[name]
            if val.shape != expected.shape or val.dtype != expected.dtype:
                raise RuntimeError(f'{key}.{name}: shape/dtype mismatch')
            diff = (val.float() - expected.float()).norm()
            rel = (diff / expected.float().norm().clamp_min(1e-12)).item()
            if rel > MAX_REL_L2:
                raise RuntimeError(f'{key}.{name}: relative L2 {rel} exceeds {MAX_REL_L2}')
            errs[name] = rel
        errors[key] = errs
    exact_match = None
    if expect_exact_control_cand and 'control' in captured and 'candidate' in captured:
        for name in captured['control']:
            if not torch.equal(captured['control'][name], captured['candidate'][name]):
                raise RuntimeError(f'initial {name} mismatch between control and candidate')
        exact_match = True
    return errors, exact_match


def _grad_norms(model):
    per_param = {}
    sq_sum = 0.0
    for name, p in model.named_parameters():
        if p.grad is None:
            raise RuntimeError(f'missing gradient for {name}')
        nrm = p.grad.float().norm().item()
        if not math.isfinite(nrm):
            raise RuntimeError(f'nonfinite grad norm for {name}')
        per_param[name] = nrm
        sq_sum += nrm * nrm
    return {'global': math.sqrt(sq_sum), 'per_param': per_param}


def _check_moments(model, opt, expected_steps):
    nonzero = {}
    for name, p in model.named_parameters():
        st = opt.state[p]
        if st['step'].item() != expected_steps:
            raise RuntimeError(f'{name}: expected {expected_steps} steps, got {st["step"].item()}')
        for t in (p, p.grad, st['exp_avg'], st['exp_avg_sq']):
            if t is None or t.dtype != torch.float32 or not torch.isfinite(t).all().item():
                raise RuntimeError(f'{name}: invalid parameter, grad, or AdamW state')
        nz = st['exp_avg_sq'].count_nonzero().item()
        if nz == 0:
            raise RuntimeError(f'{name}: zero AdamW second moments')
        nonzero[name] = nz
    return nonzero


def _step_once(model, opt, x, y):
    opt.zero_grad(set_to_none=True)
    _, loss = _forward_loss(model, x, y)
    loss.backward()
    opt.step()


def _measure_memory(model_factory, init_state, x, y):
    """Measure persistent bytes and model-attributable peak step memory cleanly."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    model = model_factory()
    model.load_state_dict(init_state, strict=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, eps=EPS)
    # Run one step in a helper so temporary predictions and loss go out of scope.
    _step_once(model, opt, x, y)
    torch.cuda.synchronize()
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    grad_bytes = sum(p.grad.numel() * p.grad.element_size() for p in model.parameters())
    opt_bytes = sum(
        t.numel() * t.element_size()
        for p in model.parameters()
        for t in (opt.state[p]['exp_avg'], opt.state[p]['exp_avg_sq'])
    )
    persistent = torch.cuda.memory_allocated() - base
    torch.cuda.reset_peak_memory_stats()
    before_step = torch.cuda.memory_allocated()
    _step_once(model, opt, x, y)
    torch.cuda.synchronize()
    peak_total = torch.cuda.max_memory_allocated()
    model_peak = peak_total - base
    incremental_peak = peak_total - before_step
    del model, opt
    torch.cuda.empty_cache()
    return {
        'param_bytes': param_bytes,
        'grad_bytes': grad_bytes,
        'optimizer_state_bytes': opt_bytes,
        'persistent_allocated_bytes': persistent,
        'model_attributable_peak_bytes': model_peak,
        'process_peak_total_bytes': peak_total,
        'step_incremental_peak_bytes': incremental_peak,
    }


def validate_case(case_name, cfg, cand_adapter):
    batch, width, hidden, seed = cfg['batch'], cfg['width'], cfg['hidden'], cfg['seed']
    supported = cfg['supported']
    train_x, train_y, eval_x, eval_y = _make_dataset(batch, width, hidden, seed, TOTAL_VAL_UPDATES)

    torch.manual_seed(seed)
    init_ref = GatedBlock(width, hidden, nn.Linear).cuda()
    init_state = {k: v.detach().clone() for k, v in init_ref.state_dict().items()}
    eval_ref = GatedBlock(width, hidden, nn.Linear).cuda()
    initial_eval_loss = _eval_common(eval_ref, init_ref, eval_x, eval_y)

    def make_factory(policy, adapter):
        return lambda: GatedBlock(
            width, hidden,
            lambda in_f, out_f, bias=False: DispatchLinear(
                in_f, out_f, bias=bias, policy=policy, adapter=adapter, device='cuda'
            ),
        )

    if supported:
        factories = {
            'stock': make_factory('stock', control_bf16_linear),
            'control': make_factory('auto', control_bf16_linear),
            'candidate': make_factory('auto', cand_adapter),
        }
    else:
        factories = {
            'stock': make_factory('stock', control_bf16_linear),
            'candidate': make_factory('auto', cand_adapter),
        }

    # Memory breakdown before training pass
    memory = {k: _measure_memory(f, init_state, train_x[0], train_y[0]) for k, f in factories.items()}

    models = {k: f() for k, f in factories.items()}
    for m in models.values():
        m.load_state_dict(init_state, strict=True)

    # Preflight on minibatch 0 (separately counted; reset dispatch stats afterward)
    preflight_errors, exact_initial_match = _preflight_gated(
        models, train_x[0], train_y[0], expect_exact_control_cand=supported
    )
    for m in models.values():
        m.reset_dispatch_stats()

    opts = {k: torch.optim.AdamW(m.parameters(), lr=LR, eps=EPS) for k, m in models.items()}
    trajectories = {k: [{'update': 0, 'eval_mse': initial_eval_loss}] for k in models}

    # Checkpoint save at update 20 for candidate (supported cases)
    ckpt_result = None
    with tempfile.TemporaryDirectory() as ckpt_dir:
        ckpt_path = Path(ckpt_dir) / 'ckpt_u20.pt'
        for step in range(1, TOTAL_VAL_UPDATES + 1):
            bx, by = train_x[step - 1], train_y[step - 1]
            for key, model in models.items():
                opt = opts[key]
                opt.zero_grad(set_to_none=True)
                _, loss = _forward_loss(model, bx, by)
                loss.backward()
                gn = _grad_norms(model) if step in EVAL_UPDATES else None
                opt.step()
                if step in EVAL_UPDATES:
                    trajectories[key].append({
                        'update': step,
                        'train_loss': loss.item(),
                        'eval_mse': _eval_common(eval_ref, model, eval_x, eval_y),
                        'grad_norm_global': gn['global'],
                        'grad_norm_per_param': gn['per_param'],
                    })
            if supported and step == CKPT_UPDATE:
                torch.save({
                    'update': step,
                    'model': models['candidate'].state_dict(),
                    'optimizer': opts['candidate'].state_dict(),
                    'cpu_rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state(),
                }, ckpt_path)

        # Verify checkpoint reload & continuation for candidate (updates 21..45)
        if supported:
            payload = torch.load(ckpt_path, weights_only=False)
            if payload['update'] != CKPT_UPDATE:
                raise RuntimeError('checkpoint update mismatch')
            # Cross-backend strict=True reload into stock nn.Linear GatedBlock + forward eval
            stock_reload = GatedBlock(width, hidden, nn.Linear).cuda()
            stock_reload.load_state_dict(payload['model'], strict=True)
            with torch.no_grad():
                stock_loaded_u20_eval = F.mse_loss(stock_reload(eval_x), eval_y).item()
            if not math.isfinite(stock_loaded_u20_eval):
                raise RuntimeError('nonfinite stock evaluation after strict state_dict load')
            # Same-backend deterministic continuation
            reloaded = factories['candidate']()
            reloaded.load_state_dict(payload['model'], strict=True)
            reloaded_opt = torch.optim.AdamW(reloaded.parameters(), lr=LR, eps=EPS)
            reloaded_opt.load_state_dict(payload['optimizer'])
            torch.set_rng_state(payload['cpu_rng'])
            torch.cuda.set_rng_state(payload['cuda_rng'])
            for step in range(CKPT_UPDATE + 1, TOTAL_VAL_UPDATES + 1):
                reloaded_opt.zero_grad(set_to_none=True)
                _, loss = _forward_loss(reloaded, train_x[step - 1], train_y[step - 1])
                loss.backward()
                reloaded_opt.step()
            reloaded_eval = _eval_common(eval_ref, reloaded, eval_x, eval_y)
            uninterrupted_eval = trajectories['candidate'][-1]['eval_mse']
            eval_abs_diff = abs(uninterrupted_eval - reloaded_eval)
            if eval_abs_diff != 0.0:
                raise RuntimeError(f'checkpoint reload eval MSE diff {eval_abs_diff} != 0')
            for (name, p_un), (_, p_re) in zip(
                models['candidate'].named_parameters(), reloaded.named_parameters(), strict=True
            ):
                if not torch.equal(p_un.detach(), p_re.detach()):
                    raise RuntimeError(f'checkpoint reload param mismatch: {name}')
                if not torch.equal(p_un.grad, p_re.grad):
                    raise RuntimeError(f'checkpoint reload grad mismatch: {name}')
                su, sr = opts['candidate'].state[p_un], reloaded_opt.state[p_re]
                for sk in ('step', 'exp_avg', 'exp_avg_sq'):
                    if not torch.equal(su[sk], sr[sk]):
                        raise RuntimeError(f'checkpoint reload optimizer[{sk}] mismatch: {name}')
            ckpt_result = {
                'checkpoint_update': CKPT_UPDATE,
                'final_update': TOTAL_VAL_UPDATES,
                'stock_strict_state_dict_load': True,
                'stock_loaded_u20_eval_mse': stock_loaded_u20_eval,
                'same_backend_exact_param_match': True,
                'same_backend_exact_grad_match': True,
                'same_backend_exact_optimizer_match': True,
                'uninterrupted_eval_mse': uninterrupted_eval,
                'reloaded_eval_mse': reloaded_eval,
                'eval_mse_abs_diff': eval_abs_diff,
            }

    # Verify dispatch counts, moments, decreasing held-out MSE, stock MSE gap, exact control==candidate
    dispatch_stats = {k: m.dispatch_stats() for k, m in models.items()}
    moments = {k: _check_moments(m, opts[k], TOTAL_VAL_UPDATES) for k, m in models.items()}
    final_eval = {k: trajectories[k][-1]['eval_mse'] for k in models}
    for k, ev in final_eval.items():
        if not (0 <= ev < initial_eval_loss):
            raise RuntimeError(f'{case_name}.{k}: held-out eval MSE did not improve ({initial_eval_loss} -> {ev})')
    stock_final = final_eval['stock']
    mse_gaps_vs_stock = {}
    for k in models:
        if k == 'stock':
            continue
        gap = abs(final_eval[k] - stock_final) / max(stock_final, 1e-12)
        if gap > MAX_LOSS_GAP:
            raise RuntimeError(f'{case_name}.{k}: final eval MSE gap vs stock {gap} > {MAX_LOSS_GAP}')
        mse_gaps_vs_stock[k] = gap

    expected_projs = 3 * TOTAL_VAL_UPDATES  # 135
    if supported:
        for k in ('control', 'candidate'):
            st = dispatch_stats[k]
            if st['adapter_calls'] != expected_projs or st['stock_calls'] != 0 or st['fallback_counts']:
                raise RuntimeError(f'{case_name}.{k}: unexpected dispatch stats {st}')
        for (name, pc), (_, pk) in zip(
            models['control'].named_parameters(), models['candidate'].named_parameters(), strict=True
        ):
            if not torch.equal(pc.detach(), pk.detach()):
                raise RuntimeError(f'{case_name}: control vs candidate param mismatch: {name}')
            if not torch.equal(pc.grad, pk.grad):
                raise RuntimeError(f'{case_name}: control vs candidate grad mismatch: {name}')
            sc, sk = opts['control'].state[pc], opts['candidate'].state[pk]
            for s_key in ('step', 'exp_avg', 'exp_avg_sq'):
                if not torch.equal(sc[s_key], sk[s_key]):
                    raise RuntimeError(f'{case_name}: control vs candidate AdamW[{s_key}] mismatch: {name}')
    else:
        st = dispatch_stats['candidate']
        if (st['adapter_calls'] != 0 or st['stock_calls'] != expected_projs or
                st['fallback_counts'] != {'unaligned_tile_dim': expected_projs}):
            raise RuntimeError(f'{case_name}: expected exact {expected_projs} fallback calls, got {st}')

    return {
        'case': case_name,
        **cfg,
        'updates': TOTAL_VAL_UPDATES,
        'initial_eval_mse': initial_eval_loss,
        'final_eval_mse': final_eval,
        'relative_eval_mse_gap_vs_stock': mse_gaps_vs_stock,
        'preflight_rel_l2_vs_stock': preflight_errors,
        'preflight_max_rel_l2_vs_stock': {k: max(v.values()) for k, v in preflight_errors.items()},
        'control_candidate_exact_initial_match': exact_initial_match,
        'control_candidate_exact_final_state_match': True if supported else None,
        'dispatch_stats': dispatch_stats,
        'nonzero_second_moments': moments,
        'trajectories': trajectories,
        'checkpoint': ckpt_result,
        'memory': memory,
    }


def benchmark_pair(case_name, cfg, base_factory, cand_factory, steps_per_round,
                   sample_interval_s, reverse_start, *, baseline_is_stock=False):
    """Clean timed paired comparison on changing GPU-resident minibatches (no hooks/eval/ckpt).

    Verifies cursors, optimizer updates, moments, dispatch counts, and common-evaluator
    MSE strictly AFTER timing and telemetry finish.
    """
    batch, width, hidden, seed = cfg['batch'], cfg['width'], cfg['hidden'], cfg['seed']
    total_steps = WARMUP + ROUNDS * steps_per_round
    train_x, train_y, eval_x, eval_y = _make_dataset(batch, width, hidden, seed, total_steps)

    torch.manual_seed(seed)
    init_ref = GatedBlock(width, hidden, nn.Linear).cuda()
    init_state = {k: v.detach().clone() for k, v in init_ref.state_dict().items()}
    eval_ref = GatedBlock(width, hidden, nn.Linear).cuda()
    initial_eval = _eval_common(eval_ref, init_ref, eval_x, eval_y)

    models = {'control': base_factory(), 'candidate': cand_factory()}
    for m in models.values():
        m.load_state_dict(init_state, strict=True)
    opts = {k: torch.optim.AdamW(m.parameters(), lr=LR, eps=EPS) for k, m in models.items()}
    cursors = {'control': 0, 'candidate': 0}

    def make_op(key):
        model, opt = models[key], opts[key]
        def step():
            idx = cursors[key]
            cursors[key] = idx + 1
            opt.zero_grad(set_to_none=True)
            _, loss = _forward_loss(model, train_x[idx], train_y[idx])
            loss.backward()
            opt.step()
        return step

    ops = {k: make_op(k) for k in ('control', 'candidate')}
    round_windows = []
    times = {'control': [], 'candidate': []}
    warmup_order = ['candidate', 'control'] if reverse_start else ['control', 'candidate']
    with sample_hwmon(sample_interval_s) as capture:
        for key in warmup_order:
            op = ops[key]
            for _ in range(WARMUP):
                op()
            torch.cuda.synchronize()
        for r in range(ROUNDS):
            order = ['control', 'candidate']
            if (r % 2 == 1) != bool(reverse_start):
                order.reverse()
            for key in order:
                op = ops[key]
                start = time.perf_counter_ns()
                for _ in range(steps_per_round):
                    op()
                torch.cuda.synchronize()
                end = time.perf_counter_ns()
                times[key].append((end - start) / (steps_per_round * 1e6))
                round_windows.append((r, key, start, end))

    # Post-timing verification (completely outside timed and telemetry regions)
    validate_recorder(round_windows, times, steps=steps_per_round, reverse_start=reverse_start)
    expected_projs = 3 * total_steps
    final_eval = {}
    moments = {}
    dispatch_stats = {}
    for key, model in models.items():
        if cursors[key] != total_steps:
            raise RuntimeError(f'{case_name}.{key}: cursor {cursors[key]} != {total_steps}')
        moments[key] = _check_moments(model, opts[key], total_steps)
        final_eval[key] = _eval_common(eval_ref, model, eval_x, eval_y)
        if not (0 <= final_eval[key] < initial_eval):
            raise RuntimeError(f'{case_name}.{key}: eval MSE did not improve ({initial_eval} -> {final_eval[key]})')
        st = model.dispatch_stats()
        dispatch_stats[key] = st
        if key == 'control' and baseline_is_stock:
            if st['stock_calls'] != expected_projs or st['adapter_calls'] != 0:
                raise RuntimeError(f'{case_name}.stock: unexpected dispatch stats {st}')
        else:
            if st['adapter_calls'] != expected_projs or st['stock_calls'] != 0 or st['fallback_counts']:
                raise RuntimeError(f'{case_name}.{key}: unexpected dispatch stats {st}')

    rel_eval_gap = abs(final_eval['candidate'] - final_eval['control']) / max(final_eval['control'], 1e-12)
    if rel_eval_gap > MAX_LOSS_GAP:
        raise RuntimeError(f'{case_name}: post-timing eval MSE gap {rel_eval_gap} > {MAX_LOSS_GAP}')

    exact_final_match = None
    if not baseline_is_stock:
        for (name, pc), (_, pk) in zip(
            models['control'].named_parameters(), models['candidate'].named_parameters(), strict=True
        ):
            if not torch.equal(pc.detach(), pk.detach()) or not torch.equal(pc.grad, pk.grad):
                raise RuntimeError(f'{case_name}: timed control vs candidate param/grad mismatch: {name}')
            sc, sk = opts['control'].state[pc], opts['candidate'].state[pk]
            for s_key in ('step', 'exp_avg', 'exp_avg_sq'):
                if not torch.equal(sc[s_key], sk[s_key]):
                    raise RuntimeError(f'{case_name}: timed control vs candidate AdamW[{s_key}] mismatch: {name}')
        exact_final_match = True

    round_tel, by_round, raw_out = summarize_telemetry(round_windows, capture.samples, steps=steps_per_round)
    cm = clock_matched_summary(times, by_round)
    os_ = summarize_order_effects(times, by_round=by_round)
    medians = {k: median(times[k]) for k in ('control', 'candidate')}
    paired = [100 * (1 - c / b) for b, c in zip(times['control'], times['candidate'], strict=True)]
    return {
        'case': case_name,
        'steps_per_round': steps_per_round,
        'total_updates': total_steps,
        'start_order': 'candidate_first' if reverse_start else 'control_first',
        'initial_eval_mse': initial_eval,
        'final_eval_mse': final_eval,
        'relative_eval_mse_gap': rel_eval_gap,
        'control_candidate_exact_final_state_match': exact_final_match,
        'dispatch_stats': dispatch_stats,
        'nonzero_second_moments': moments,
        'round_ms': times,
        'median_ms': medians,
        'distribution_ms': {k: _distribution(times[k]) for k in ('control', 'candidate')},
        'step_reduction_pct': 100 * (1 - medians['candidate'] / medians['control']),
        'speedup': medians['control'] / medians['candidate'],
        'median_paired_reduction_pct': median(paired),
        'wins': sum(c < b for b, c in zip(times['control'], times['candidate'], strict=True)),
        'order_stratified': os_,
        'clock_matched': cm,
        'hwmon_device': capture.device_info,
        'sampler_health': capture.health(),
        'round_telemetry': round_tel,
        'raw_samples': raw_out,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', nargs='?', default='m128', choices=CANDIDATES)
    parser.add_argument('--baseline', default='control', choices=CANDIDATES,
                        help='baseline HIP kernel variant (default: control)')
    parser.add_argument('--cases', nargs='+', choices=list(CASES), default=list(CASES))
    parser.add_argument('--steps-per-round', type=int, default=STEPS,
                        help=f'updates per timed round for performance pass (default: {STEPS})')
    parser.add_argument('--sample-interval-ms', type=float, default=5.0)
    parser.add_argument('--reverse-start', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--validate-only', action='store_true',
                      help='run numerical/checkpoint/memory/fallback validation only')
    mode.add_argument('--benchmark-only', action='store_true',
                      help='run clean timed stock-vs-candidate and control-vs-candidate pairs only')
    args = parser.parse_args(argv)
    if args.steps_per_round <= 0:
        parser.error('--steps-per-round must be positive')
    if not math.isfinite(args.sample_interval_ms) or args.sample_interval_ms <= 0:
        parser.error('--sample-interval-ms must be finite and positive')
    return args


def main(argv=None):
    args = parse_args(argv)
    props = torch.cuda.get_device_properties(0)
    import rdna2_build
    if not torch.version.hip or not rdna2_build.is_rdna2_arch(props.gcnArchName):
        raise SystemExit(f'expected an RDNA 2 ROCm GPU, got {props.name} ({props.gcnArchName})')
    profile_path = Path('/sys/firmware/acpi/platform_profile')
    ac_online_start = read_ac_online()
    base_flags = CANDIDATES[args.baseline]
    cand_flags = CANDIDATES[args.variant]

    from contextlib import ExitStack
    with ExitStack() as stack:
        cand_dir = stack.enter_context(tempfile.TemporaryDirectory())
        cand_mod, cand_lib = build(cand_dir, cand_flags, module_name='rdna2_gated_candidate')
        if args.baseline == 'control':
            ctrl_lib = ROOT / 'linear.so'
            ctrl_adapter = control_bf16_linear
        else:
            base_dir = stack.enter_context(tempfile.TemporaryDirectory())
            base_mod, ctrl_lib = build(base_dir, base_flags, module_name='rdna2_gated_baseline')
            ctrl_adapter = partial(base_mod.bf16_linear, kernel='control')
        ctrl_isa = isa(ctrl_lib, expected_config=EXPECTED_CONFIG[args.baseline])
        cand_isa = isa(cand_lib, expected_config=EXPECTED_CONFIG[args.variant])
        validate_isa_resources(ctrl_isa, EXPECTED_CONFIG[args.baseline])
        validate_isa_resources(cand_isa, EXPECTED_CONFIG[args.variant])

        cand_adapter = partial(cand_mod.bf16_linear, kernel='control')
        validations = []
        benchmarks = []
        for case_name in args.cases:
            cfg = CASES[case_name]
            if not args.benchmark_only:
                validations.append(validate_case(case_name, cfg, cand_adapter))
            if not args.validate_only and cfg['supported']:
                w, h = cfg['width'], cfg['hidden']
                stock_f = lambda w=w, h=h: GatedBlock(
                    w, h, lambda i, o, bias=False: DispatchLinear(i, o, bias=bias, policy='stock', device='cuda')
                )
                ctrl_f = lambda w=w, h=h: GatedBlock(
                    w, h, lambda i, o, bias=False: DispatchLinear(
                        i, o, bias=bias, policy='auto', adapter=ctrl_adapter, device='cuda'
                    )
                )
                cand_f = lambda w=w, h=h: GatedBlock(
                    w, h, lambda i, o, bias=False: DispatchLinear(
                        i, o, bias=bias, policy='auto', adapter=cand_adapter, device='cuda'
                    )
                )
                benchmarks.append({
                    'case': case_name,
                    'stock_vs_candidate': benchmark_pair(
                        case_name, cfg, stock_f, cand_f, args.steps_per_round,
                        args.sample_interval_ms / 1000.0, args.reverse_start,
                        baseline_is_stock=True,
                    ),
                    'control_vs_candidate': benchmark_pair(
                        case_name, cfg, ctrl_f, cand_f, args.steps_per_round,
                        args.sample_interval_ms / 1000.0, args.reverse_start,
                        baseline_is_stock=False,
                    ),
                })

        result = {
            'precision': 'bf16',
            'milestone': 4,
            'gpu': props.name,
            'arch': props.gcnArchName,
            'profile': profile_path.read_text().strip() if profile_path.exists() else None,
            'ac_online_start': ac_online_start,
            'ac_online_end': read_ac_online(),
            'provenance': _provenance(),
            'baseline': args.baseline,
            'baseline_flags': list(base_flags),
            'variant': args.variant,
            'candidate_flags': list(cand_flags),
            'expected_config': list(EXPECTED_CONFIG[args.variant]),
            'adamw': {'lr': LR, 'eps': EPS},
            'validations': validations,
            'benchmarks': benchmarks,
            'isa': {'control': ctrl_isa, 'candidate': cand_isa},
        }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
