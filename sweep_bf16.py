"""One-factor BF16 training sweep. Candidate builds never overwrite linear.so."""

import argparse
import importlib.util
import json
from functools import partial
from pathlib import Path
import shutil
from statistics import median
import subprocess
import tempfile

import torch

from train_bf16 import (BF16Linear, EPS, LR, MAX_LOSS_GAP, ROUNDS, SEED, STEPS, WARMUP,
                        autoencoder, evaluate, measure, preflight, train_step, validate_update)

ROOT = Path(__file__).resolve().parent
FLAGS = ['-O3', '-Wall', '-Wextra', '-std=c++17', '-fPIC', '-shared', '--offload-arch=gfx1030']
# Each candidate differs from the 64 x 64, 4 x 4, unroll-4 control by one knob.
CANDIDATES = {'rows32': '-DBF16_ROWS=32', 'reg8': '-DBF16_REG_ROWS=8',
              'unroll8': '-DBF16_UNROLL=8'}


def build(directory, flag):
    # The binding resolves linear.so relative to __file__. Load a private copy
    # of the unmodified binding so both shared objects can run interleaved.
    source = shutil.copy(ROOT / 'rdna2.py', directory)
    subprocess.run(['hipcc', *FLAGS, flag, str(ROOT / 'linear.hip'), '-o',
                    str(Path(directory) / 'linear.so')], check=True)
    spec = importlib.util.spec_from_file_location('rdna2_candidate', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare(layer, batch):
    torch.manual_seed(SEED)
    x = torch.randn(batch, 1024, device='cuda')
    reference = autoencoder()
    with torch.no_grad():
        initial = torch.nn.functional.mse_loss(reference(x), x).item()
    models = {'control': autoencoder(BF16Linear), 'candidate': autoencoder(layer)}
    errors = {}
    for key, model in models.items():
        model.load_state_dict(reference.state_dict())
        errors[key] = preflight({'stock': reference, 'adapter': model}, x)
    opts = {key: torch.optim.AdamW(m.parameters(), lr=LR, eps=EPS) for key, m in models.items()}
    times, _ = measure({key: partial(train_step, m, opts[key], x) for key, m in models.items()})
    losses, medians = {}, {}
    for key, model in models.items():
        losses[key] = evaluate(reference, model, x)
        validate_update(model, opts[key], initial, losses[key])
        medians[key] = median(times[key])
    if abs(losses['candidate'] - losses['control']) > MAX_LOSS_GAP * losses['control']:
        raise RuntimeError(f'excess loss gap: {losses}')
    return {'batch': batch, 'preflight_max_rel_l2': {k: max(v.values()) for k, v in errors.items()},
            'initial_mse': initial, 'final_mse': losses, 'round_ms': times, 'median_ms': medians,
            'step_reduction_pct': 100 * (1 - medians['candidate'] / medians['control']),
            'wins': sum(c < b for b, c in zip(times['control'], times['candidate'], strict=True))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=CANDIDATES)
    parser.add_argument('--batch', type=int, nargs='+', choices=(128, 512, 1024),
                        default=[128, 512, 1024])
    args = parser.parse_args()
    gpu = torch.cuda.get_device_name(0)
    if not torch.version.hip or '6700S' not in gpu:
        parser.error('expected RX 6700S on ROCm')
    flag = CANDIDATES[args.variant]
    result = {'gpu': gpu, 'precision': 'bf16', 'variant': args.variant, 'flags': FLAGS,
              'candidate_flag': flag, 'seed': SEED, 'rounds': ROUNDS, 'warmup': WARMUP,
              'steps_per_round': STEPS, 'runs': []}
    with tempfile.TemporaryDirectory() as directory:
        candidate = build(directory, flag)
        for batch in args.batch:
            result['runs'].append(compare(candidate.BF16Linear, batch))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
