"""Train the same synthetic BF16 autoencoder with stock PyTorch and tiled HIP."""

import argparse
import json
import math
import statistics
import time
from functools import partial
from pathlib import Path

import torch
from torch import nn

from rdna2 import BF16_KERNELS, DEFAULT_BF16_KERNEL, BF16Linear

SEED, BATCH = 1769, 1024
WARMUP, ROUNDS, STEPS = 5, 8, 5
LR, EPS = 1e-3, 1e-8
MAX_REL_L2, MAX_LOSS_GAP = 0.01, 0.02


def autoencoder(layer=nn.Linear):
    return nn.Sequential(layer(1024, 2048), nn.SiLU(), layer(2048, 1024)).cuda()


def forward(model, x):
    # ROCm uses PyTorch's cuda device API. Keep master parameters and loss
    # in full precision. Only the linear operator changes between backends.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = model(x)
        loss = nn.functional.mse_loss(y.float(), x.detach())
    if y.dtype != torch.bfloat16 or loss.dtype != torch.float32:
        raise RuntimeError("unexpected autocast prediction or loss dtype")
    return y, loss


def train_step(model, optimizer, x):
    optimizer.zero_grad(set_to_none=True)
    _, loss = forward(model, x)
    loss.backward()
    optimizer.step()


@torch.no_grad()
def evaluate(reference, model, batch):
    # Independent evaluator: both sets of master parameters use the same math.
    reference.load_state_dict(model.state_dict())
    return nn.functional.mse_loss(reference(batch), batch).item()


def preflight(models, batch):
    def outputs(model):
        x = batch.detach().requires_grad_()
        y, loss = forward(model, x)
        inputs = {"input": x, **dict(model.named_parameters())}
        grads = torch.autograd.grad(loss, tuple(inputs.values()))
        if any(g.dtype != torch.float32 for g in grads):
            raise RuntimeError("incorrect master gradient dtype")
        return {"prediction": y.detach(), **dict(zip(inputs, grads, strict=True))}

    expected = outputs(models["stock"])
    if not all(torch.isfinite(t).all().item() for t in expected.values()):
        raise RuntimeError("nonfinite stock prediction or gradient")
    errors = {}
    if "adapter" in models:
        actual = outputs(models["adapter"])
        for name, ref in expected.items():
            value = actual[name]
            if value.shape != ref.shape or value.dtype != ref.dtype:
                raise RuntimeError(f"{name}: prediction or gradient metadata mismatch")
            diff = (value.float() - ref.float()).norm()
            rel = (diff / ref.float().norm().clamp_min(1e-12)).item()
            if not rel <= MAX_REL_L2:
                raise RuntimeError(f"{name}: relative L2 error {rel} exceeds {MAX_REL_L2}")
            errors[name] = rel
    return errors


def measure(operations, *, backward=False, recorder=None, reverse_start=False, steps=STEPS):
    """Time interleaved rounds of steps updates per operation.

    If recorder is provided, appends (round_idx, key, start_ns, end_ns) after
    synchronization, where [start_ns, end_ns] covers all `steps` updates in that
    round. If reverse_start is True, warmup and round alternation start with
    the reversed key order so starting-order bias can be balanced across runs.
    """
    samples = {key: [] for key in operations}
    peaks = {}
    warmup_order = list(reversed(operations)) if reverse_start else list(operations)
    for key in warmup_order:
        op = operations[key]
        for _ in range(WARMUP):
            op()
        torch.cuda.synchronize()
        if backward:
            # This extra replay never applies an optimizer update.
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            op()
            torch.cuda.synchronize()
            peaks[key] = torch.cuda.max_memory_allocated() - before
    for i in range(ROUNDS):
        order = list(operations)
        if (i % 2 == 1) != bool(reverse_start):
            order.reverse()
        for key in order:
            op = operations[key]
            start = time.perf_counter_ns()
            for _ in range(steps):
                op()
            torch.cuda.synchronize()
            end = time.perf_counter_ns()
            samples[key].append((end - start) / (steps * 1e6))
            if recorder is not None:
                recorder.append((i, key, start, end))
    return samples, peaks


def time_backward(models, batch):
    # Reuse a graph at the initial weights. Request exactly the gradients
    # needed during training, without populating .grad or advancing AdamW.
    ops = {}
    for key, model in models.items():
        _, loss = forward(model, batch)
        ops[key] = partial(torch.autograd.grad, loss, tuple(model.parameters()), retain_graph=True)
    return measure(ops, backward=True)


def validate_update(model, optimizer, initial, final, *, expected_steps=None):
    if not 0 <= final < initial or not math.isfinite(initial):
        raise RuntimeError(f"MSE did not improve: {initial} to {final}")
    steps = WARMUP + ROUNDS * STEPS if expected_steps is None else expected_steps
    nonzero = {}
    for name, p in model.named_parameters():
        state = optimizer.state[p]
        if state["step"].item() != steps:
            raise RuntimeError(f"{name}: missing AdamW updates")
        for t in (p, p.grad, state["exp_avg"], state["exp_avg_sq"]):
            if t is None or t.dtype != torch.float32 or not torch.isfinite(t).all().item():
                raise RuntimeError(f"{name}: invalid parameters, gradients or AdamW state")
        nonzero[name] = state["exp_avg_sq"].count_nonzero().item()
        if not nonzero[name]:
            raise RuntimeError(f"{name}: all AdamW second moments vanished")
    return {"updates": steps, "final_mse": final, "nonzero_second_moments": nonzero}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-only", action="store_true", help="run the BF16 control alone")
    parser.add_argument("--kernel", choices=sorted(BF16_KERNELS), default=DEFAULT_BF16_KERNEL,
                        help=f"BF16 HIP training kernel (default: {DEFAULT_BF16_KERNEL})")
    args = parser.parse_args()
    if not torch.version.hip or not torch.cuda.is_available():
        parser.error("requires ROCm PyTorch and a visible GPU")
    gpu = torch.cuda.get_device_properties(0)
    import rdna2_build
    if not rdna2_build.is_rdna2_arch(gpu.gcnArchName):
        parser.error(f"expected an RDNA 2 ROCm GPU at index 0, got {gpu.name} ({gpu.gcnArchName})")
    profile = Path("/sys/firmware/acpi/platform_profile")
    torch.manual_seed(SEED)
    batch = torch.randn(BATCH, 1024, device="cuda")
    models = {"stock": autoencoder()}
    if not args.stock_only:
        models["adapter"] = autoencoder(partial(BF16Linear, kernel=args.kernel))
        models["adapter"].load_state_dict(models["stock"].state_dict())
    reference = autoencoder()
    initial = evaluate(reference, models["stock"], batch)
    errors = preflight(models, batch)
    optimizers = {key: torch.optim.AdamW(m.parameters(), lr=LR, eps=EPS) for key, m in models.items()}
    result = {
        "precision": "bf16", "kernel": None if args.stock_only else args.kernel,
        "gpu": gpu.name, "arch": gpu.gcnArchName,
        "torch": torch.__version__, "hip": torch.version.hip,
        "profile": profile.read_text().strip() if profile.exists() else None,
        "seed": SEED, "batch": BATCH, "widths": [1024, 2048, 1024],
        "adamw": {"lr": LR, "eps": EPS}, "warmup": WARMUP, "rounds": ROUNDS,
        "steps_per_round": STEPS, "initial_mse": initial, "adapter_relative_l2": errors,
    }
    backward, peaks = time_backward(models, batch)
    steps, _ = measure({key: partial(train_step, m, optimizers[key], batch) for key, m in models.items()})
    for key, model in models.items():
        final = evaluate(reference, model, batch)
        result[key] = {
            **validate_update(model, optimizers[key], initial, final),
            "backward_peak_extra_bytes": peaks[key],
            "backward_ms": backward[key], "step_ms": steps[key],
            "median_backward_ms": statistics.median(backward[key]),
            "median_step_ms": statistics.median(steps[key]),
        }
    if "adapter" in models:
        stock, adapter = result["stock"], result["adapter"]
        gap = abs(stock["final_mse"] - adapter["final_mse"]) / max(stock["final_mse"], 1e-12)
        if not gap <= MAX_LOSS_GAP:
            raise RuntimeError(f"relative final MSE gap {gap} exceeds {MAX_LOSS_GAP}")
        result["relative_mse_gap"] = gap
        result["speedup_vs_stock"] = {
            phase: stock[f"median_{phase}_ms"] / adapter[f"median_{phase}_ms"]
            for phase in ("backward", "step")
        }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
