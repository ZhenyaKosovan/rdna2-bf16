"""Collect marked, synchronized phases for rocprofv3, separate from timed runs."""

import argparse
import ctypes
import json
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from threading import Event, Thread
from time import perf_counter_ns

import torch

from train_bf16 import (BATCH, EPS, LR, ROUNDS, SEED, STEPS, WARMUP, BF16Linear,
                        autoencoder, forward, time_backward, train_step)


def trace(models, x):
    roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so")
    roctx.roctxRangePushA.argtypes = [ctypes.c_char_p]
    roctx.roctxRangePop.argtypes = []

    @contextmanager
    def mark(label):
        roctx.roctxRangePushA(label.encode())
        try:
            yield
            # Boundaries deliberately serialize phases. Only kernel dispatch
            # durations inside these ranges count, not the marker wall times.
            torch.cuda.synchronize()
        finally:
            roctx.roctxRangePop()

    for i in range(5):
        for name in (list(models) if i % 2 == 0 else reversed(models)):
            model, opt = models[name]
            opt.zero_grad(set_to_none=True)
            with mark(f"bf16:{i}:{name}:forward"):
                _, loss = forward(model, x)
            with mark(f"bf16:{i}:{name}:backward"):
                loss.backward()
            with mark(f"bf16:{i}:{name}:optimizer"):
                opt.step()
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"nonfinite loss in {name}")


def count_copies(models, x):
    counts = {}
    for name, (model, opt) in models.items():
        with torch.autograd.profiler.profile(record_shapes=True) as prof:
            train_step(model, opt, x)
            torch.cuda.synchronize()
        counts[name] = {op: sum(evt.name == 'aten::' + op for evt in prof.function_events)
                        for op in ('clone', 'contiguous', 'copy_', '_to_copy')}
    print(json.dumps(counts, indent=2))


def telemetry(models, x):
    # Diagnostic only. Sample inside the round rather than querying clocks
    # after synchronization, when the GPU may already have returned to idle.
    candidates = Path('/sys/class/drm').glob('card[0-9]*/device/hwmon/hwmon*')
    hw, = [h for h in candidates if (h.parent.parent / 'device').read_text().strip() == '0x73ef']
    sensors = {'sclk_mhz': ('freq1_input', 1e6), 'mclk_mhz': ('freq2_input', 1e6),
               'junction_c': ('temp2_input', 1000), 'power_w': ('power1_average', 1e6)}
    samples, rounds = [], []
    stop = Event()

    def sample():
        while not stop.is_set():
            start = perf_counter_ns()
            try:
                values = {k: int((hw / path).read_text()) / unit for k, (path, unit) in sensors.items()}
            except OSError:
                values = {}
            if values:
                samples.append((start, perf_counter_ns(), values))
            stop.wait(0.02)

    worker = Thread(target=sample, daemon=True)
    worker.start()
    try:
        for i in range(ROUNDS):
            for name in (list(models) if i % 2 == 0 else reversed(models)):
                model, opt = models[name]
                start = perf_counter_ns()
                for _ in range(STEPS):
                    train_step(model, opt, x)
                torch.cuda.synchronize()
                rounds.append((i, name, start, perf_counter_ns()))
    finally:
        stop.set()
        worker.join()
    result = []
    for i, name, start, end in rounds:
        window = [v for a, b, v in samples if start <= a and b <= end]
        medians = {k: median(v[k] for v in window) for k in sensors} if window else {}
        result.append({'round': i, 'backend': name, 'step_ms': (end - start) / STEPS / 1e6,
                       'samples': len(window), **medians})
    if not samples:
        raise RuntimeError('No readable hwmon samples')
    print(json.dumps({'precision': 'bf16', 'profile': Path('/sys/firmware/acpi/platform_profile').read_text().strip(),
                      'round_medians': result}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--copies", action="store_true", help="CPU operator counts instead of ROCtx ranges")
    mode.add_argument("--telemetry", action="store_true", help="sample Radeon hwmon, no profiler")
    args = p.parse_args()
    if not torch.version.hip or '6700S' not in torch.cuda.get_device_name(0):
        p.error('requires RX 6700S on ROCm')
    torch.manual_seed(SEED)
    x = torch.randn(BATCH, 1024, device='cuda')
    stock, adapter = autoencoder(), autoencoder(BF16Linear)
    adapter.load_state_dict(stock.state_dict())
    models = {name: (model, torch.optim.AdamW(model.parameters(), lr=LR, eps=EPS))
              for name, model in [('stock', stock), ('adapter', adapter)]}
    if args.telemetry:
        time_backward({'stock': stock, 'adapter': adapter}, x)
    for model, opt in models.values():
        for _ in range(WARMUP):
            train_step(model, opt, x)
    torch.cuda.synchronize()
    if args.telemetry:
        telemetry(models, x)
    elif args.copies:
        count_copies(models, x)
    else:
        trace(models, x)


if __name__ == '__main__':
    main()
