"""Compare stock and HIP-adapted FP16 training. Run ./autoresearch.sh train."""

import argparse
import json
import statistics
import time
import warnings
from functools import partial

import torch
from torch import nn

from rdna2 import FP16Linear

SEED = 1769
BATCH = 1024
WARMUP = 5
ROUNDS = 8
STEPS = 5


def autoencoder(layer=nn.Linear):
    return nn.Sequential(layer(1024, 2048), nn.SiLU(), layer(2048, 1024)).cuda()


def make_run(base, x, mode, impl=None):
    layer = nn.Linear if impl is None else partial(FP16Linear, backward_impl=impl)
    model = autoencoder(layer)
    model.load_state_dict(base.state_dict())
    if mode == "fp16":
        model.half()
        x = x.half()
    # AdamW's default 1e-8 epsilon rounds to zero in FP16 optimizer state.
    eps = 1e-4 if mode == "fp16" else 1e-8
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, eps=eps)
    scaler = torch.amp.GradScaler("cuda", enabled=mode == "fp16_amp")
    return model, optimizer, scaler, x


def forward(model, x, target, amp):
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        prediction = model(x)
        # Same full precision loss and target, including FP16 parameter runs.
        loss = nn.functional.mse_loss(prediction.float(), target)
    return prediction, loss


def train_step(model, optimizer, scaler, x, target):
    optimizer.zero_grad(set_to_none=True)
    prediction, loss = forward(model, x, target, scaler.is_enabled())
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return prediction.dtype, loss.dtype


def check_pair(stock, adapter, target):
    """Compare predictions and first-order derivatives on the actual benchmark batch."""
    def outputs(run):
        model, _, scaler, data = run
        x = data.detach().requires_grad_()
        y, loss = forward(model, x, target, scaler.is_enabled())
        inputs = {"input": x, **dict(model.named_parameters())}
        grads = torch.autograd.grad(scaler.scale(loss), tuple(inputs.values()))
        return {"prediction": y.detach(), **dict(zip(inputs, grads, strict=True))}

    expected, actual = outputs(stock), outputs(adapter)
    errors = {}
    for key, ref in expected.items():
        value = actual[key]
        if ref.dtype != value.dtype or ref.shape != value.shape:
            raise AssertionError(f"{key}: mismatched dtype or shape")
        err = ((value.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)).item()
        if not err <= 0.01:
            raise AssertionError(f"{key}: adapter relative L2 error {err:.6g}")
        errors[key] = err
    return errors


@torch.no_grad()
def eval_loss(reference, model, x):
    # Copy into stock FP32 layers so all runs are evaluated identically.
    reference.load_state_dict(model.state_dict())
    return nn.functional.mse_loss(reference(x), x).item()


def time_rounds(operations):
    """Interleave all implementations with a synchronized wall timer."""
    times = {name: [] for name in operations}
    names = list(operations)
    torch.cuda.synchronize()
    for i in range(ROUNDS):
        offset = (i // 2) % len(names)
        order = names[offset:] + names[:offset]
        if i % 2:
            order.reverse()
        for name in order:
            run = operations[name]
            start = time.perf_counter()
            for _ in range(STEPS):
                run()
            torch.cuda.synchronize()
            times[name].append((time.perf_counter() - start) * 1000 / STEPS)
    return times


def measure_backward(runs, target):
    # Reuse a single forward graph per model. As in training, the original
    # batch needs no input gradient. autograd.grad does not accumulate .grad.
    operations, peak = {}, {}
    for name, (model, _, scaler, x) in runs.items():
        _, loss = forward(model, x, target, scaler.is_enabled())
        run = partial(torch.autograd.grad, scaler.scale(loss), tuple(model.parameters()),
                      retain_graph=True)
        operations[name] = run
        for _ in range(WARMUP):
            run()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        run()
        torch.cuda.synchronize()
        peak[name] = torch.cuda.max_memory_allocated() - before
    return time_rounds(operations), peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-only", action="store_true", help="skip the HIP adapter")
    args = parser.parse_args()
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("Run with a ROCm PyTorch build and a visible GPU")
    torch.manual_seed(SEED)
    x = torch.randn(BATCH, 1024, device="cuda")
    base = autoencoder()
    reference = autoencoder()
    result = {
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "hip": torch.version.hip,
        "seed": SEED, "batch": BATCH, "initial_mse": eval_loss(reference, base, x),
        "warmup": WARMUP, "steps_per_round": STEPS, "total_steps": WARMUP + ROUNDS * STEPS,
        "adapter_relative_l2": {},
    }
    runs = {"fp32": make_run(base, x, "fp32")}
    for mode in ("fp16_amp", "fp16"):
        runs[mode] = make_run(base, x, mode)
        if not args.stock_only:
            for impl, suffix in (("copy", "_copy"), ("direct", "_adapter")):
                adapted = make_run(base, x, mode, impl)
                key = mode if impl == "direct" else mode + suffix
                result["adapter_relative_l2"][key] = check_pair(runs[mode], adapted, x)
                runs[mode + suffix] = adapted

    backward_times, backward_peak = measure_backward(runs, x)
    for name, run in runs.items():
        for _ in range(WARMUP):
            pred_type, loss_type = train_step(*run, x)
        expected = torch.float32 if name == "fp32" else torch.float16
        if pred_type != expected or loss_type != torch.float32:
            raise RuntimeError(f"{name}: prediction={pred_type}, loss={loss_type}")

    times = time_rounds({name: partial(train_step, *run, x) for name, run in runs.items()})

    for name, (model, optimizer, scaler, _) in runs.items():
        final = eval_loss(reference, model, x)
        updates = {int(optimizer.state[p]["step"].item()) for p in model.parameters()}
        if updates != {result["total_steps"]} or not 0 <= final < result["initial_mse"]:
            raise RuntimeError(f"{name}: updates={updates}, loss={final}")
        if not all(torch.isfinite(p.grad).all().item() for p in model.parameters()):
            raise RuntimeError(f"{name}: nonfinite final gradient")
        second = [optimizer.state[p]["exp_avg_sq"] for p in model.parameters()]
        nonzero = sum(t.count_nonzero().item() for t in second)
        if not nonzero:
            warnings.warn(f"{name}: all AdamW second moments are zero; possible underflow. "
                          "Do not judge training efficiency by step time alone.")
        result[name] = {
            "updates": updates.pop(), "final_mse": final, "loss_scale": scaler.get_scale(),
            "parameter_dtype": str(next(model.parameters()).dtype), "moment_dtype": str(second[0].dtype),
            "adam_eps": optimizer.defaults["eps"],
            "nonzero_second_moments": nonzero,
            "backward_impl": getattr(model[0], "backward_impl", "stock"),
            "median_backward_ms": statistics.median(backward_times[name]),
            "round_ms_per_backward": backward_times[name],
            "backward_peak_extra_bytes": backward_peak[name],
            "median_step_ms": statistics.median(times[name]), "round_ms_per_step": times[name],
        }
    result["speedup"] = result["fp32"]["median_step_ms"] / result["fp16_amp"]["median_step_ms"]
    modes = () if args.stock_only else ("fp16_amp", "fp16")
    result["adapter_speedup_vs_stock"] = {
        mode: result[mode]["median_step_ms"] / result[mode + "_adapter"]["median_step_ms"]
        for mode in modes
    }
    result["direct_speedup_vs_copy"] = {
        mode: {phase: result[mode + "_copy"][f"median_{phase}_ms"] /
                      result[mode + "_adapter"][f"median_{phase}_ms"]
               for phase in ("backward", "step")}
        for mode in modes
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
