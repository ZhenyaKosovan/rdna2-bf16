"""Collect marked, synchronized phases for rocprofv3, separate from timed runs."""

import argparse
import ctypes
import json
from contextlib import contextmanager
from functools import partial
import math
from pathlib import Path
from statistics import median
from threading import Event, Thread
from time import perf_counter_ns

import torch

from rdna2 import BF16_KERNELS, DEFAULT_BF16_KERNEL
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


SENSORS = {
    'sclk_mhz': ('freq1_input', 1e6),
    'mclk_mhz': ('freq2_input', 1e6),
    'junction_c': ('temp2_input', 1000),
    'power_w': ('power1_average', 1e6),
}


def find_hwmon():
    candidates = Path('/sys/class/drm').glob('card[0-9]*/device/hwmon/hwmon*')
    hw, = [h for h in candidates if (h.parent.parent / 'device').read_text().strip() == '0x73ef']
    return hw


def describe_hwmon(hw):
    device_dir = hw.parent.parent
    pci_path = device_dir.resolve().name
    power_cap_w = None
    cap_file = hw / 'power1_cap'
    if cap_file.exists():
        try:
            power_cap_w = int(cap_file.read_text()) / 1e6
        except (OSError, ValueError):
            power_cap_w = None
    return {
        'hwmon_path': str(hw),
        'pci_address': pci_path,
        'device_id': (device_dir / 'device').read_text().strip(),
        'power_cap_w': power_cap_w,
        'sensors': {k: {'file': path, 'divisor': unit} for k, (path, unit) in SENSORS.items()},
    }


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


class HwmonCapture:
    def __init__(self, device_info, interval_s):
        self.device_info = device_info
        self.interval_s = interval_s
        self.samples = []
        self.attempted_samples = 0
        self.read_errors = 0
        self.worker_error = None

    def health(self):
        starts = [a for a, _, _ in self.samples]
        durations_ms = [(b - a) / 1e6 for a, b, _ in self.samples]
        intervals_ms = sorted((starts[i + 1] - starts[i]) / 1e6 for i in range(len(starts) - 1))
        return {
            'requested_interval_ms': self.interval_s * 1000.0,
            'attempted_samples': self.attempted_samples,
            'successful_samples': len(self.samples),
            'read_errors': self.read_errors,
            'worker_error': repr(self.worker_error) if self.worker_error else None,
            'interval_median_ms': median(intervals_ms) if intervals_ms else None,
            'interval_p95_ms': _percentile(intervals_ms, 0.95) if intervals_ms else None,
            'read_duration_median_ms': median(durations_ms) if durations_ms else None,
            'max_gap_ms': max(intervals_ms) if intervals_ms else None,
        }


@contextmanager
def sample_hwmon(interval_s=0.02, *, hwmon_path=None, reader=None):
    """Background hwmon sampler with monotonic deadline scheduling.

    Samples away from the timed thread while the GPU is active. Recoverable
    OSError reads are counted in capture.read_errors; unexpected worker errors
    propagate to the main thread on exit.
    """
    if not math.isfinite(interval_s) or interval_s <= 0:
        raise ValueError('interval_s must be finite and positive')
    hw = Path(hwmon_path) if hwmon_path is not None else find_hwmon()
    device_info = describe_hwmon(hw) if reader is None else {'hwmon_path': str(hw), 'custom_reader': True}
    capture = HwmonCapture(device_info, interval_s)
    stop = Event()
    period_ns = max(1, round(interval_s * 1e9))

    def default_reader():
        return {k: int((hw / path).read_text()) / unit for k, (path, unit) in SENSORS.items()}

    read_fn = reader or default_reader

    def sample():
        deadline = perf_counter_ns()
        while not stop.is_set():
            capture.attempted_samples += 1
            start = perf_counter_ns()
            try:
                values = read_fn()
            except OSError:
                capture.read_errors += 1
            except Exception as exc:
                capture.worker_error = exc
                return
            else:
                end = perf_counter_ns()
                if values:
                    capture.samples.append((start, end, values))
            deadline += period_ns
            now = perf_counter_ns()
            if deadline <= now:
                deadline = now + period_ns
            stop.wait((deadline - now) / 1e9)

    worker = Thread(target=sample, daemon=True)
    worker.start()
    body_failed = False
    try:
        yield capture
    except BaseException:
        body_failed = True
        raise
    finally:
        stop.set()
        worker.join()
        if capture.worker_error is not None and not body_failed:
            raise RuntimeError(f'hwmon sampler worker failed: {capture.worker_error}') from capture.worker_error


def telemetry(models, x):
    rounds = []
    with sample_hwmon(0.02) as capture:
        for i in range(ROUNDS):
            for name in (list(models) if i % 2 == 0 else reversed(models)):
                model, opt = models[name]
                start = perf_counter_ns()
                for _ in range(STEPS):
                    train_step(model, opt, x)
                torch.cuda.synchronize()
                rounds.append((i, name, start, perf_counter_ns()))
    samples = capture.samples
    result = []
    for i, name, start, end in rounds:
        window = [v for a, b, v in samples if start <= a and b <= end]
        medians = {k: median(v[k] for v in window) for k in SENSORS} if window else {}
        result.append({'round': i, 'backend': name, 'step_ms': (end - start) / STEPS / 1e6,
                       'samples': len(window), **medians})
    if not samples:
        raise RuntimeError('No readable hwmon samples')
    print(json.dumps({'precision': 'bf16', 'profile': Path('/sys/firmware/acpi/platform_profile').read_text().strip(),
                      'device': capture.device_info, 'sampler_health': capture.health(),
                      'round_medians': result}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--copies", action="store_true", help="CPU operator counts instead of ROCtx ranges")
    mode.add_argument("--telemetry", action="store_true", help="sample Radeon hwmon, no profiler")
    p.add_argument("--kernel", choices=sorted(BF16_KERNELS), default=DEFAULT_BF16_KERNEL,
                   help=f"BF16 HIP kernel to profile (default: {DEFAULT_BF16_KERNEL})")
    args = p.parse_args()
    import rdna2_build
    if not torch.version.hip or not rdna2_build.is_rdna2_arch(torch.cuda.get_device_properties(0).gcnArchName):
        p.error('requires an RDNA 2 GPU on ROCm')
    torch.manual_seed(SEED)
    x = torch.randn(BATCH, 1024, device='cuda')
    stock, adapter = autoencoder(), autoencoder(partial(BF16Linear, kernel=args.kernel))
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
