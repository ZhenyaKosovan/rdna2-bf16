"""End-to-end BF16 training benchmark on a 6-layer Llama-style Transformer LM (~23M params).

Exercises real 3D [B, T, C] activations, tied tok_emb/lm_head weights, RMSNorm,
causal multi-head SDPA attention, SwiGLU MLPs, cross-entropy loss, AdamW,
replace_linear(), dispatch_summary(), tail_mode='pad' on irregular T, and
torch.compile(backend='inductor') on the RX 6700S.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import time

import torch
from torch import nn
import torch.nn.functional as F

from confirm_bf16 import build_schedule, measure_balanced, validate_three_backend_recorder
from profile_bf16 import sample_hwmon
from rdna2 import BF16_KERNELS, dispatch_summary, replace_linear, reset_dispatch_stats
from sweep_bf16 import ROOT, _distribution, _provenance, read_ac_online, summarize_telemetry
from train_bf16 import EPS, LR, MAX_LOSS_GAP, ROUNDS, SEED, STEPS, WARMUP

VOCAB = 4096
D_MODEL = 512
N_HEADS = 8
D_FF = 1536
N_LAYERS = 6
BATCH = 8
SEQ_LEN = 128  # M_flat = B * T = 1024 tokens/step
IRREGULAR_SEQ = 125  # M_flat = B * T = 1000 tokens/step (tests tail_mode='pad')


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        b, t, c = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(b, t, c)
        x = x + self.o_proj(attn)
        h2 = self.norm2(x)
        mlp = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + mlp


class TinyLlamaLM(nn.Module):
    def __init__(self, vocab=VOCAB, d_model=D_MODEL, n_heads=N_HEADS, d_ff=D_FF,
                 n_layers=N_LAYERS, max_seq=256):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.pos_emb = nn.Embedding(max_seq, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        # Tied input/output embeddings (real LM pattern).
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx):
        b, t = idx.shape
        pos = torch.arange(t, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.norm_f(x))


def make_token_batches(batch, seq_len, num_batches, seed, vocab=VOCAB):
    """Deterministic learnable synthetic token stream (repeating motifs + Markov transitions)."""
    g = torch.Generator().manual_seed(seed + 50000)
    # Build a structured transition table so next-token CE genuinely drops during training.
    next_tok = torch.randint(0, vocab, (vocab,), generator=g)
    alt_tok = torch.randint(0, vocab, (vocab,), generator=g)
    batches_x, batches_y = [], []
    for _ in range(num_batches + 1):
        seq = torch.empty((batch, seq_len + 1), dtype=torch.long)
        seq[:, 0] = torch.randint(0, 256, (batch,), generator=g)
        for pos in range(seq_len):
            prev = seq[:, pos]
            flip = (torch.rand((batch,), generator=g) < 0.15)
            seq[:, pos + 1] = torch.where(flip, alt_tok[prev], next_tok[prev])
        batches_x.append(seq[:, :-1].cuda())
        batches_y.append(seq[:, 1:].cuda())
    return batches_x[:-1], batches_y[:-1], batches_x[-1], batches_y[-1]


def lm_loss(model, bx, by):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = model(bx)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), by.reshape(-1))
    if loss.dtype != torch.float32:
        raise RuntimeError(f'expected FP32 loss, got {loss.dtype}')
    return loss


@torch.no_grad()
def eval_lm(reference, model, eval_x, eval_y):
    reference.load_state_dict(model.state_dict(), strict=True)
    logits = reference(eval_x)
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), eval_y.reshape(-1)).item()


def _step_lm(model, opt, bx, by):
    opt.zero_grad(set_to_none=True)
    loss = lm_loss(model, bx, by)
    loss.backward()
    opt.step()


def measure_lm_memory(factory, init_state, bx, by):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    m = factory()
    m.load_state_dict(init_state, strict=True)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, eps=EPS)
    _step_lm(m, opt, bx, by)
    torch.cuda.synchronize()
    persistent = torch.cuda.memory_allocated() - base
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    _step_lm(m, opt, bx, by)
    torch.cuda.synchronize()
    peak_total = torch.cuda.max_memory_allocated()
    del m, opt
    torch.cuda.empty_cache()
    return {
        'persistent_allocated_bytes': persistent,
        'model_attributable_peak_bytes': peak_total - base,
        'step_incremental_peak_bytes': peak_total - before,
    }


def check_lm_health(model, opt, expected_steps):
    seen = set()
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        st = opt.state[p]
        if st['step'].item() != expected_steps:
            raise RuntimeError(f'{name}: step {st["step"].item()} != {expected_steps}')
        for t in (p, p.grad, st['exp_avg'], st['exp_avg_sq']):
            if t is None or t.dtype != torch.float32 or not torch.isfinite(t).all().item():
                raise RuntimeError(f'{name}: invalid param, grad, or AdamW moment')
        if st['exp_avg_sq'].count_nonzero().item() == 0:
            raise RuntimeError(f'{name}: vanished second moments')


def _bitwise_equal(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    a_c, b_c = a.detach().contiguous(), b.detach().contiguous()
    if a_c.dtype == torch.bfloat16:
        return torch.equal(a_c.view(torch.uint16), b_c.view(torch.uint16))
    if a_c.dtype == torch.float32:
        return torch.equal(a_c.view(torch.int32), b_c.view(torch.int32))
    return torch.equal(a_c, b_c)


def run_eager_three_backend(init_state, train_x, train_y, eval_x, eval_y, start_perm,
                            baseline_kernel='reg8x8', candidate_kernel='m128'):
    total_steps = WARMUP + ROUNDS * STEPS
    schedule = build_schedule(start_perm, ROUNDS)
    ref = TinyLlamaLM().cuda()
    ref.load_state_dict(init_state, strict=True)
    initial_eval = eval_lm(ref, ref, eval_x, eval_y)

    def make_model(mode):
        m = TinyLlamaLM().cuda()
        m.load_state_dict(init_state, strict=True)
        if mode != 'stock':
            replace_linear(m, kernel=mode, policy='auto', tail_mode='fallback')
            if m.lm_head.weight is not m.tok_emb.weight:
                raise RuntimeError(f'{mode}: replace_linear broke tied lm_head/tok_emb weight identity')
        return m

    memory = {
        key: measure_lm_memory(lambda m=mode: make_model(m), init_state, train_x[0], train_y[0])
        for key, mode in (('stock', 'stock'), ('control', baseline_kernel), ('candidate', candidate_kernel))
    }
    models = {
        'stock': make_model('stock'),
        'control': make_model(baseline_kernel),
        'candidate': make_model(candidate_kernel),
    }
    opts = {k: torch.optim.AdamW(m.parameters(), lr=LR, eps=EPS) for k, m in models.items()}
    cursors = {k: 0 for k in models}

    def make_op(key):
        m, o = models[key], opts[key]
        def op():
            idx = cursors[key]
            cursors[key] = idx + 1
            _step_lm(m, o, train_x[idx], train_y[idx])
        return op

    ops = {k: make_op(k) for k in models}
    round_windows = []
    with sample_hwmon(0.005) as capture:
        step_ms, _ = measure_balanced(ops, schedule, recorder=round_windows)
    validate_three_backend_recorder(round_windows, step_ms, schedule)

    expected_linear_calls = (N_LAYERS * 7 + 1) * total_steps  # 43 * 45 = 1935
    tokens_per_step = BATCH * SEQ_LEN
    backends = {}
    for key, m in models.items():
        if cursors[key] != total_steps:
            raise RuntimeError(f'{key}: cursor {cursors[key]} != {total_steps}')
        check_lm_health(m, opts[key], total_steps)
        final_eval = eval_lm(ref, m, eval_x, eval_y)
        if not (0 <= final_eval < initial_eval):
            raise RuntimeError(f'{key}: eval loss did not improve ({initial_eval} -> {final_eval})')
        summary = dispatch_summary(m) if key != 'stock' else None
        if summary is not None:
            if (summary['adapter_calls'] != expected_linear_calls or
                    summary['fallback_calls'] != 0 or summary['uncalled_modules']):
                raise RuntimeError(f'{key}: unexpected dispatch coverage {summary}')
        med_ms = median(step_ms[key])
        backends[key] = {
            'updates': total_steps,
            'final_eval_loss': final_eval,
            'step_ms': step_ms[key],
            'median_step_ms': med_ms,
            'tokens_per_sec': tokens_per_step / (med_ms / 1000.0),
            'distribution_ms': _distribution(step_ms[key]),
            'dispatch_summary': {
                k: v for k, v in summary.items() if k != 'by_module'
            } if summary is not None else None,
            'memory': memory[key],
        }

    # Check stock CE gap <= 2% AND strict bitwise baseline == candidate final params, grads & AdamW moments!
    stock_loss = backends['stock']['final_eval_loss']
    rel_gaps = {}
    for key in ('control', 'candidate'):
        gap = abs(backends[key]['final_eval_loss'] - stock_loss) / max(stock_loss, 1e-12)
        if gap > MAX_LOSS_GAP:
            raise RuntimeError(f'{key}: final eval loss gap vs stock {gap} > {MAX_LOSS_GAP}')
        rel_gaps[key] = gap

    seen_params = set()
    for (name, pc), (_, pk) in zip(
        models['control'].named_parameters(), models['candidate'].named_parameters(), strict=True
    ):
        if id(pc) in seen_params:
            continue
        seen_params.add(id(pc))
        if not _bitwise_equal(pc, pk) or not _bitwise_equal(pc.grad, pk.grad):
            raise RuntimeError(f'eager Transformer: {baseline_kernel} vs {candidate_kernel} param/grad mismatch: {name}')
        sc, sk = opts['control'].state[pc], opts['candidate'].state[pk]
        for s_key in ('step', 'exp_avg', 'exp_avg_sq'):
            if not _bitwise_equal(sc[s_key], sk[s_key]):
                raise RuntimeError(f'eager Transformer: {baseline_kernel} vs {candidate_kernel} AdamW[{s_key}] mismatch: {name}')

    round_tel, _, _ = summarize_telemetry(round_windows, capture.samples)
    cand_vs_base_pct = 100 * (
        1 - backends['candidate']['median_step_ms'] / backends['control']['median_step_ms']
    )
    return {
        'baseline_kernel': baseline_kernel,
        'candidate_kernel': candidate_kernel,
        'schedule': [list(p) for p in schedule],
        'initial_eval_loss': initial_eval,
        'tokens_per_step': tokens_per_step,
        'linear_layers_converted': N_LAYERS * 7 + 1,
        'tied_weight_preserved': True,
        'control_candidate_exact_final_state_match': True,
        'relative_eval_loss_gap_vs_stock': rel_gaps,
        'speedup_vs_stock': {
            k: backends['stock']['median_step_ms'] / backends[k]['median_step_ms']
            for k in ('control', 'candidate')
        },
        'candidate_vs_baseline_reduction_pct': cand_vs_base_pct,
        'reg8x8_vs_control_reduction_pct': cand_vs_base_pct,
        'backends': backends,
        'hwmon_device': capture.device_info,
        'sampler_health': capture.health(),
        'round_telemetry': round_tel,
    }


def run_compiled_pair(init_state, train_x, train_y, eval_x, eval_y, candidate_kernel='m128'):
    """Benchmark torch.compile(backend='inductor') stock vs candidate_kernel end-to-end."""
    torch._dynamo.reset()
    total_steps = WARMUP + ROUNDS * STEPS
    ref = TinyLlamaLM().cuda()
    ref.load_state_dict(init_state, strict=True)
    initial_eval = eval_lm(ref, ref, eval_x, eval_y)

    raw_models = {'stock': TinyLlamaLM().cuda(), candidate_kernel: TinyLlamaLM().cuda()}
    for k, m in raw_models.items():
        m.load_state_dict(init_state, strict=True)
        if k == candidate_kernel:
            replace_linear(m, kernel=candidate_kernel, policy='auto', tail_mode='fallback')

    compiled = {k: torch.compile(m, backend='inductor', fullgraph=True) for k, m in raw_models.items()}
    opts = {k: torch.optim.AdamW(m.parameters(), lr=LR, eps=EPS) for k, m in raw_models.items()}
    cursors = {k: 0 for k in raw_models}

    def step_for(key):
        idx = cursors[key]
        cursors[key] = idx + 1
        opts[key].zero_grad(set_to_none=True)
        loss = lm_loss(compiled[key], train_x[idx], train_y[idx])
        loss.backward()
        opts[key].step()

    # Warmup includes inductor compilation (excluded from timed rounds).
    for key in ('stock', candidate_kernel):
        for _ in range(WARMUP):
            step_for(key)
        torch.cuda.synchronize()

    times = {'stock': [], candidate_kernel: []}
    for r in range(ROUNDS):
        order = ['stock', candidate_kernel] if r % 2 == 0 else [candidate_kernel, 'stock']
        for key in order:
            t0 = time.perf_counter_ns()
            for _ in range(STEPS):
                step_for(key)
            torch.cuda.synchronize()
            times[key].append((time.perf_counter_ns() - t0) / (STEPS * 1e6))

    tokens_per_step = BATCH * SEQ_LEN
    out = {}
    for key, m in raw_models.items():
        check_lm_health(m, opts[key], total_steps)
        final_eval = eval_lm(ref, m, eval_x, eval_y)
        if not (0 <= final_eval < initial_eval):
            raise RuntimeError(f'compiled {key}: eval loss did not improve')
        med = median(times[key])
        out[key] = {
            'final_eval_loss': final_eval,
            'median_step_ms': med,
            'tokens_per_sec': tokens_per_step / (med / 1000.0),
            'step_ms': times[key],
        }
    gap = abs(out[candidate_kernel]['final_eval_loss'] - out['stock']['final_eval_loss']) / max(
        out['stock']['final_eval_loss'], 1e-12
    )
    if gap > MAX_LOSS_GAP:
        raise RuntimeError(f'compiled eval loss gap {gap} > {MAX_LOSS_GAP}')
    return {
        'fullgraph': True,
        'backend': 'inductor',
        'candidate_kernel': candidate_kernel,
        'initial_eval_loss': initial_eval,
        'relative_eval_loss_gap_vs_stock': gap,
        'speedup_vs_stock': out['stock']['median_step_ms'] / out[candidate_kernel]['median_step_ms'],
        'wins': sum(c < s for s, c in zip(times['stock'], times[candidate_kernel], strict=True)),
        'backends': out,
    }


def run_irregular_seq_check(init_state, candidate_kernel='m128'):
    """Verify end-to-end Transformer with irregular T=125 (M_flat=1000) under tail_mode='pad'."""
    train_x, train_y, eval_x, eval_y = make_token_batches(BATCH, IRREGULAR_SEQ, 10, SEED + 7)
    ref = TinyLlamaLM().cuda()
    ref.load_state_dict(init_state, strict=True)
    m_stock = TinyLlamaLM().cuda()
    m_pad = TinyLlamaLM().cuda()
    m_stock.load_state_dict(init_state, strict=True)
    m_pad.load_state_dict(init_state, strict=True)
    replace_linear(m_pad, kernel=candidate_kernel, policy='auto', tail_mode='pad')
    opt_s = torch.optim.AdamW(m_stock.parameters(), lr=LR, eps=EPS)
    opt_p = torch.optim.AdamW(m_pad.parameters(), lr=LR, eps=EPS)

    for i in range(2):
        _step_lm(m_stock, opt_s, train_x[i], train_y[i])
        _step_lm(m_pad, opt_p, train_x[i], train_y[i])
    torch.cuda.synchronize()
    reset_dispatch_stats(m_pad)

    t0 = time.perf_counter_ns()
    for i in range(2, 10):
        _step_lm(m_stock, opt_s, train_x[i], train_y[i])
    torch.cuda.synchronize()
    stock_ms = (time.perf_counter_ns() - t0) / (8 * 1e6)

    t0 = time.perf_counter_ns()
    for i in range(2, 10):
        _step_lm(m_pad, opt_p, train_x[i], train_y[i])
    torch.cuda.synchronize()
    pad_ms = (time.perf_counter_ns() - t0) / (8 * 1e6)

    summary = dispatch_summary(m_pad)
    expected_calls = (N_LAYERS * 7 + 1) * 8  # 43 * 8 = 344
    if summary['padded_calls'] != expected_calls or summary['fallback_calls'] != 0:
        raise RuntimeError(f'irregular T=125 unexpected dispatch stats: {summary}')
    ev_s = eval_lm(ref, m_stock, eval_x, eval_y)
    ev_p = eval_lm(ref, m_pad, eval_x, eval_y)
    gap = abs(ev_p - ev_s) / max(ev_s, 1e-12)
    if gap > MAX_LOSS_GAP:
        raise RuntimeError(f'irregular T=125 loss gap {gap} > {MAX_LOSS_GAP}')
    return {
        'batch': BATCH,
        'seq_len': IRREGULAR_SEQ,
        'm_flat': BATCH * IRREGULAR_SEQ,
        'stock_step_ms': stock_ms,
        'reg8x8_pad_step_ms': pad_ms,
        'speedup_vs_stock': stock_ms / pad_ms,
        'stock_eval_loss': ev_s,
        'reg8x8_pad_eval_loss': ev_p,
        'relative_eval_loss_gap_vs_stock': gap,
        'padded_calls': summary['padded_calls'],
        'padded_rows': summary['padded_rows'],
        'fallback_calls': summary['fallback_calls'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start-perm', type=int, default=0, choices=range(6))
    parser.add_argument('--skip-compile', action='store_true')
    parser.add_argument('--baseline-kernel', choices=sorted(BF16_KERNELS), default='reg8x8')
    parser.add_argument('--candidate-kernel', choices=sorted(BF16_KERNELS), default='m128')
    args = parser.parse_args()
    props = torch.cuda.get_device_properties(0)
    import rdna2_build
    if not torch.version.hip or not rdna2_build.is_rdna2_arch(props.gcnArchName):
        parser.error(f'expected an RDNA 2 ROCm GPU, got {props.name} ({props.gcnArchName})')
    profile_path = Path('/sys/firmware/acpi/platform_profile')
    profile_start = profile_path.read_text().strip() if profile_path.exists() else None
    ac_start = read_ac_online()

    torch.manual_seed(SEED)
    init_model = TinyLlamaLM().cuda()
    n_params = sum(p.numel() for p in set(init_model.parameters()))
    init_state = {k: v.detach().clone() for k, v in init_model.state_dict().items()}
    del init_model

    total_steps = WARMUP + ROUNDS * STEPS
    train_x, train_y, eval_x, eval_y = make_token_batches(BATCH, SEQ_LEN, total_steps, SEED)
    eager = run_eager_three_backend(
        init_state, train_x, train_y, eval_x, eval_y, args.start_perm,
        baseline_kernel=args.baseline_kernel, candidate_kernel=args.candidate_kernel,
    )
    compiled = None if args.skip_compile else run_compiled_pair(
        init_state, train_x, train_y, eval_x, eval_y, candidate_kernel=args.candidate_kernel,
    )
    irregular = run_irregular_seq_check(init_state, candidate_kernel=args.candidate_kernel)

    lib_hashes = {
        k: hashlib.sha256((ROOT / fname).read_bytes()).hexdigest()
        for k, fname in BF16_KERNELS.items()
        if (ROOT / fname).exists()
    }
    result = {
        'precision': 'bf16',
        'workload': 'tiny_llama_6L_512d_1536ff_4096v',
        'n_params': n_params,
        'seed': SEED,
        'batch': BATCH,
        'seq_len': SEQ_LEN,
        'warmup': WARMUP,
        'rounds': ROUNDS,
        'steps_per_round': STEPS,
        'adamw': {'lr': LR, 'eps': EPS},
        'gpu': props.name,
        'arch': props.gcnArchName,
        'profile': profile_start,
        'profile_start': profile_start,
        'profile_end': profile_path.read_text().strip() if profile_path.exists() else None,
        'ac_online_start': ac_start,
        'ac_online_end': read_ac_online(),
        'library_sha256': lib_hashes,
        'provenance': _provenance(),
        'start_perm': args.start_perm,
        'eager': eager,
        'compiled': compiled,
        'irregular_seq_pad': irregular,
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
