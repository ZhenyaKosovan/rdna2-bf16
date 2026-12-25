"""Lean small-M and irregular-M BF16 training diagnostic (forward + backward).

Uses the already-compiled linear.so (4x4 control) and linear_reg8x8.so without
rebuilding, comparing stock F.linear, control, and reg8x8 under real BF16
autocast with FP32 master parameters.
"""

import json
from pathlib import Path
from statistics import median
import time

import torch
import torch.nn.functional as F

from rdna2 import bf16_linear
from sweep_bf16 import read_ac_online

SMALL_M_SHAPES = [
    (64, 2048, 1024, True),
    (128, 2048, 1024, True),
    (256, 2048, 1024, True),
    (64, 1024, 2048, True),
    (128, 1024, 2048, True),
    (256, 1024, 2048, True),
    (128, 2048, 1024, False),  # weight-only backward (first layer)
]
TAIL_M_SHAPES = [
    (65, 2048, 1024),
    (127, 2048, 1024),
    (257, 2048, 1024),
    (1000, 2048, 1024),
    (1023, 2048, 1024),
]
WARMUP = 3
ROUNDS = 3
ITERS = 8


def _time_ops(ops):
    for fn in ops.values():
        for _ in range(WARMUP):
            fn()
    torch.cuda.synchronize()
    wall = {k: [] for k in ops}
    gpu = {k: [] for k in ops}
    keys = list(ops)
    for r in range(ROUNDS):
        order = keys[r % len(keys):] + keys[:r % len(keys)]
        for k in order:
            fn = ops[k]
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            ev0.record()
            for _ in range(ITERS):
                fn()
            ev1.record()
            torch.cuda.synchronize()
            t1 = time.perf_counter_ns()
            wall[k].append((t1 - t0) / (ITERS * 1e6))
            gpu[k].append(ev0.elapsed_time(ev1) / ITERS)
    return {
        k: {
            'median_wall_ms': median(wall[k]),
            'median_gpu_ms': median(gpu[k]),
            'wall_ms': wall[k],
            'gpu_ms': gpu[k],
        }
        for k in ops
    }


def bench_small_m(m, n, k, need_x):
    torch.manual_seed(1769)
    x = torch.randn((m, k), device='cuda', requires_grad=need_x)
    w = torch.randn((n, k), device='cuda', requires_grad=True)
    dy = torch.randn((m, n), dtype=torch.bfloat16, device='cuda')
    leaves = (x, w) if need_x else (w,)

    def make_op(mode):
        def run():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                if mode == 'stock':
                    y = F.linear(x, w)
                else:
                    y = bf16_linear(x, w, kernel=mode)
            torch.autograd.grad(y, leaves, dy)
        return run

    res = _time_ops({name: make_op(name) for name in ('stock', 'control', 'reg8x8')})
    return {
        'm': m, 'n': n, 'k': k, 'need_x': need_x,
        'timings': res,
        'reg8x8_vs_control_pct': 100 * (1 - res['reg8x8']['median_gpu_ms'] / res['control']['median_gpu_ms']),
        'reg8x8_vs_stock_x': res['stock']['median_gpu_ms'] / res['reg8x8']['median_gpu_ms'],
        'control_vs_stock_x': res['stock']['median_gpu_ms'] / res['control']['median_gpu_ms'],
    }


def bench_tail(m, n, k):
    torch.manual_seed(1769)
    x = torch.randn((m, k), device='cuda', requires_grad=True)
    w = torch.randn((n, k), device='cuda', requires_grad=True)
    dy = torch.randn((m, n), dtype=torch.bfloat16, device='cuda')
    m_pad = ((m + 63) // 64) * 64
    pad_rows = m_pad - m
    m_bulk = (m // 64) * 64

    def run_stock():
        with torch.autocast('cuda', dtype=torch.bfloat16):
            y = F.linear(x, w)
        return y, torch.autograd.grad(y, (x, w), dy)

    def run_pad():
        with torch.autocast('cuda', dtype=torch.bfloat16):
            x_pad = F.pad(x, (0, 0, 0, pad_rows))
            y = bf16_linear(x_pad, w, kernel='reg8x8')[:m]
        return y, torch.autograd.grad(y, (x, w), dy)

    def run_split():
        with torch.autocast('cuda', dtype=torch.bfloat16):
            y_b = bf16_linear(x[:m_bulk], w, kernel='reg8x8')
            y_t = F.linear(x[m_bulk:], w)
            y = torch.cat([y_b, y_t], dim=0)
        return y, torch.autograd.grad(y, (x, w), dy)

    # Check relative L2 vs stock before timing
    ref_y, (ref_gx, ref_gw) = run_stock()
    num = {}
    for name, fn in (('pad', run_pad), ('split', run_split)):
        y, (gx, gw) = fn()
        num[name] = {
            'y_rel_l2': ((y.float() - ref_y.float()).norm() / ref_y.float().norm().clamp_min(1e-12)).item(),
            'dx_rel_l2': ((gx.float() - ref_gx.float()).norm() / ref_gx.float().norm().clamp_min(1e-12)).item(),
            'dw_rel_l2': ((gw.float() - ref_gw.float()).norm() / ref_gw.float().norm().clamp_min(1e-12)).item(),
        }

    timings = _time_ops({'stock': run_stock, 'pad': run_pad, 'split': run_split})
    return {
        'm': m, 'n': n, 'k': k, 'm_pad': m_pad, 'm_bulk': m_bulk,
        'numerics_vs_stock': num,
        'timings': timings,
        'pad_vs_stock_x': timings['stock']['median_gpu_ms'] / timings['pad']['median_gpu_ms'],
        'split_vs_stock_x': timings['stock']['median_gpu_ms'] / timings['split']['median_gpu_ms'],
        'pad_vs_split_pct': 100 * (1 - timings['pad']['median_gpu_ms'] / timings['split']['median_gpu_ms']),
    }


def main():
    profile_path = Path('/sys/firmware/acpi/platform_profile')
    out = {
        'gpu': torch.cuda.get_device_name(0),
        'profile': profile_path.read_text().strip() if profile_path.exists() else None,
        'ac_online': read_ac_online(),
        'warmup': WARMUP, 'rounds': ROUNDS, 'iters': ITERS,
        'small_m': [bench_small_m(*spec) for spec in SMALL_M_SHAPES],
        'tail_m': [bench_tail(*spec) for spec in TAIL_M_SHAPES],
    }
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
