"""RX 6700S linear-layer benchmark. All inputs, weights and outputs stay on device."""

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

from rdna2 import VARIANTS, linear, select_kernel

SEED = 1769
BANKS = 3
# (tokens, output features, input features); weights are contiguous [N,K].
SHAPES = [
    (1, 4096, 4096),
    (8, 4096, 4096),
    (32, 4096, 4096),
    (128, 4096, 4096),
    (512, 4096, 4096),
    (1, 11008, 4096),
    (8, 11008, 4096),
    (2048, 2048, 2048),
]
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def stock(x, weights, out):
    wt = [w.T for w in weights]

    def run(i):
        torch.mm(x, wt[i], out=out)

    return run


def elapsed(run, loops):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    before = time.perf_counter_ns()
    start.record()
    for i in range(loops):
        run(i % BANKS)
    end.record()
    end.synchronize()
    wall_us = (time.perf_counter_ns() - before) / 1000 / loops
    return start.elapsed_time(end) * 1000 / loops, wall_us


def check(run, out, ref):
    out.fill_(float("nan"))
    run(0)
    error = (out.float() - ref).norm().item() / ref.norm().item()
    # Compare against FP32 using exactly the same BF16-representable operands.
    tolerance = {torch.bfloat16: 0.003, torch.float16: 0.001, torch.float32: 1e-5}
    if not error <= tolerance[out.dtype]:
        raise ValueError(f"relative L2 error {error:.6g} for {out.dtype}")
    return error


def benchmark(shape, args):
    m, n, k = shape
    torch.manual_seed(SEED)
    x = torch.randn(m, k, device="cuda").bfloat16()
    weights = [torch.randn(n, k, device="cuda").bfloat16() for _ in range(BANKS)]
    ref = x.float() @ weights[0].float().T
    runs = {}
    for name in args.dtypes:
        dtype = DTYPES[name]
        out = torch.empty((m, n), dtype=dtype, device=x.device)
        runs[name] = (stock(x.to(dtype), [w.to(dtype) for w in weights], out), out)

    for variant in args.kernels:
        if variant.startswith("tile") and m % VARIANTS[variant]:
            continue
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)

        def run_custom(i, variant=variant, out=out):
            linear(x, weights[i], out=out, variant=variant)

        runs[variant] = (run_custom, out)

    errors, loops = {}, {}
    samples = {name: [] for name in runs}
    wall = {name: [] for name in runs}
    for name, (run, out) in runs.items():
        errors[name] = check(run, out, ref)
        elapsed(run, BANKS)
        us, _ = elapsed(run, BANKS)
        # Whole passes over the weight banks, targeting about 6 ms per sample.
        loops[name] = BANKS * max(1, min(80, round(6000 / (us * BANKS))))

    rng = random.Random(SEED)
    for _ in range(args.trials):
        order = list(runs)
        rng.shuffle(order)
        for name in order:
            us, wall_us = elapsed(runs[name][0], loops[name])
            samples[name].append(us)
            wall[name].append(wall_us)

    for name, timings in samples.items():
        med = statistics.median(timings)
        q1, _, q3 = statistics.quantiles(timings, n=4, method="inclusive")
        item_size = runs[name][1].element_size()
        print(json.dumps({
            "mnk": shape, "op": name, "us": round(med, 3),
            "selected": select_kernel(m, n, k) if name == "auto" else name,
            "iqr_us": [round(q1, 3), round(q3, 3)],
            "wall_us": round(statistics.median(wall[name]), 3),
            "tflops": round(2 * m * n * k / med / 1e6, 3),
            "weight_GBs": round(n * k * item_size / med / 1000, 2),
            "rel_l2": round(errors[name], 8), "loops": loops[name],
            "trials_us": [round(t, 3) for t in timings],
        }), flush=True)
        print(f"{m:4} x {n:5} x {k:4}  {name:12} {med:9.1f} us  "
              f"{2 * m * n * k / med / 1e6:6.3f} TF/s  "
              f"{n * k * item_size / med / 1000:6.1f} GB/s  "
              f"IQR {100 * (q3 - q1) / med:4.1f}%", file=sys.stderr, flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=int, default=9)
    p.add_argument("--dtypes", nargs="+", choices=DTYPES, default=list(DTYPES))
    p.add_argument("--cases", nargs="+", type=int, choices=range(len(SHAPES)))
    p.add_argument("--kernels", nargs="*", choices=["auto", *VARIANTS], default=["auto"],
                   help="default: auto. Use --kernels alone for just stock PyTorch.")
    args = p.parse_args()
    if args.trials < 3:
        p.error("need at least three trials")
    gpu = torch.cuda.get_device_properties(0)
    if "6700S" not in gpu.name or not torch.version.hip:
        p.error(f"expected ROCm RX 6700S at index 0, got {gpu.name}")
    profile = Path("/sys/firmware/acpi/platform_profile")
    print(json.dumps({
        "gpu": gpu.name, "arch": gpu.gcnArchName, "torch": torch.__version__,
        "profile": profile.read_text().strip() if profile.exists() else None,
        "hip": torch.version.hip, "args": vars(args), "banks": BANKS, "seed": SEED,
    }), flush=True)
    # Initialize the libraries and wake up the laptop dGPU before sampling.
    a = torch.randn((2048, 2048), device="cuda")
    start = time.monotonic()
    while True:
        _ = a @ a
        torch.cuda.synchronize()
        if time.monotonic() - start > 0.3:
            break
    for i in args.cases or range(len(SHAPES)):
        benchmark(SHAPES[i], args)


if __name__ == "__main__":
    main()
