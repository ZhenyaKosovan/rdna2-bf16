"""One synthetic SwiGLU block. Same BF16 weights for PyTorch and custom HIP."""

import json
import random
import statistics
import sys

import torch
import torch.nn.functional as F

from benchmark import SEED, elapsed
from rdna2 import linear

HIDDEN, INTERMEDIATE = 4096, 11008
TRIALS = 15


def swiglu(x, weights, project):
    gate, up, down = weights
    hidden = F.silu(project(x, gate)) * project(x, up)
    return project(hidden, down)


@torch.inference_mode()
def main():
    gpu = torch.cuda.get_device_properties(0)
    if "6700S" not in gpu.name or not torch.version.hip:
        raise RuntimeError(f"expected ROCm RX 6700S, got {gpu.name}")
    print(json.dumps({"gpu": gpu.name, "torch": torch.__version__, "hip": torch.version.hip,
                      "hidden": HIDDEN, "intermediate": INTERMEDIATE,
                      "trials": TRIALS, "seed": SEED}), flush=True)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    weights = [(torch.randn(n, k, device="cuda") * (k**-0.5)).bfloat16()
               for n, k in [(INTERMEDIATE, HIDDEN), (INTERMEDIATE, HIDDEN), (HIDDEN, INTERMEDIATE)]]
    half_weights = [w.half() for w in weights]
    for tokens in (1, 8, 128):
        x = torch.randn(tokens, HIDDEN, device="cuda").bfloat16()
        x_half = x.half()
        ref = swiglu(x.float(), [w.float() for w in weights], F.linear)
        runs = {
            "bf16": lambda _: swiglu(x, weights, F.linear),
            "fp16": lambda _: swiglu(x_half, half_weights, F.linear),
            "auto": lambda _: swiglu(x, weights, linear),
        }
        errors = {}
        for name, run in runs.items():
            y = run(0)
            error = (y.float() - ref).norm().item() / ref.norm().item()
            if not error <= 0.008:
                raise ValueError(f"{tokens} tokens: {name} relative L2 error {error}")
            errors[name] = error
            elapsed(run, 4)

        # Synchronize every call: report single-request wall latency, including
        # Python dispatch and temporary allocations, not amortized throughput.
        timings = {name: [] for name in runs}
        for _ in range(TRIALS):
            order = list(runs)
            rng.shuffle(order)
            for name in order:
                _, wall = elapsed(runs[name], 1)
                timings[name].append(wall)
        for name, samples in timings.items():
            q1, med, q3 = statistics.quantiles(samples, n=4, method="inclusive")
            print(json.dumps({"tokens": tokens, "op": name, "wall_us": round(med, 3),
                              "iqr_us": [round(q1, 3), round(q3, 3)],
                              "rel_l2": round(errors[name], 8),
                              "trials_us": [round(t, 3) for t in samples]}), flush=True)
            print(f"M={tokens:3} {name:5} {med / 1000:7.3f} ms  "
                  f"IQR [{q1/1000:.3f}, {q3/1000:.3f}] ms  error {errors[name]:.3%}",
                  file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
