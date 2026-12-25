# BF16 training on the Radeon RX 6700S

[Experiment plan](PLAN.md) · [Benchmark](train_bf16.py) · [Raw measurements](results/bf16/)

## Result

The HIP adapter took **22.03 ms per training step**, compared with **140.78 ms** for stock PyTorch BF16 on this synthetic workload. The ratio of pooled medians was **6.39×**. The adapter won all 24 paired rounds. This is not a prediction of training time for a language model.

| BF16 measurement | Stock PyTorch | HIP adapter | Stock / adapter |
|---|---:|---:|---:|
| Full step, median [Q1, Q3] ms | 140.78 [90.00, 142.91] | 22.03 [16.22, 23.01] | 6.39× |
| Backward alone, median [Q1, Q3] ms | 75.38 [72.99, 77.11] | 9.54 [6.94, 10.07] | 7.90× |
| Final training MSE | 0.01938676 | 0.01938694 | |
| Extra peak allocations during backward | 80.009 MiB | 80.013 MiB | |

Both started at MSE 1.03062 and completed 45 AdamW updates per run. All tested parameter, gradient and optimizer tensors were finite at the final check. All 4,197,376 second-moment elements were nonzero. The largest initial relative L2 discrepancy across predictions and individual gradients was 0.0823%. The relative final loss gap was 0.00095%.

### Interpretation

Absolute latency changed during the experiment. The full-step ratios of medians for the three separate runs were 5.46×, 6.05× and 6.29×. A pooled ratio is not the average of those three ratios. Retain the slow samples. Both paths ran on the same laptop with its existing `quiet` profile. The experiment did not isolate the cause of the timing shift or test generalization. There was no meaningful improvement in measured peak backward allocations.

## Reproduction

Run in the project directory on the RX 6700S with ROCm, `hipcc`, `uv` and system PyTorch installed. The launcher compiles `linear.so` when needed. It restricts the child process to device 0 with the local gfx1030 compatibility target. Physical hardware is gfx1032. This changes neither the graphics driver nor the system power profile.

```bash
./autoresearch.sh test
out=$(mktemp -d)
for i in 1 2 3; do ./autoresearch.sh train > "$out/train-$i.json" || break; done
uv run --offline --no-project --python /usr/bin/python python report_bf16.py "$out"/train-*.json
```

To inspect the committed runs without a GPU, run `python report_bf16.py results/bf16/train-*.json`. For the control alone, run `./autoresearch.sh train --stock-only`.

The training task is a 1024 → 2048 → 1024 autoencoder with SiLU on a fixed synthetic batch of 1024 examples, seed 1769. Each backend receives the same initial weights, loss, batch and optimizer settings. Only the linear operator changes. The stock and adapter paths use BF16 autocast with master parameters, gradients, loss and AdamW state in full precision. A common evaluator reads both sets of updated weights.

Each process times backward with a retained graph and no optimizer update, then full steps with fresh forward and backward passes and AdamW. Each phase has five warmups and eight rounds of five calls per backend. The order alternates. Measurements are wall time per call with synchronization at round boundaries. There are 24 round means per backend, not 24 independent training runs. Peak allocation is extra memory observed by PyTorch during one isolated backward call, not total VRAM use. See `results/bf16/train-{1,2,3}.json` for the raw rounds.

## Adapter contract

`rdna2.BF16Linear` has the same parameters as `torch.nn.Linear`. It is opt-in. The kernel supports first-order gradients, an optional bias and positive 2D matrix dimensions M, N and K divisible by 64. Use the same device environment as the launcher. No global operator patch is applied.

```python
import torch
from rdna2 import BF16Linear

layer = BF16Linear(1024, 2048, device="cuda")
optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-3)
x = torch.randn(1024, 1024, device="cuda")
optimizer.zero_grad(set_to_none=True)
with torch.autocast("cuda", dtype=torch.bfloat16):
    loss = layer(x).float().square().mean()
loss.backward()
optimizer.step()
```

The HIP kernel in `linear.hip` widens BF16 values in registers and accumulates in FP32. The GPU does not gain native BF16 dot-product instructions. Direct backward loads the original contiguous matrices and interleaves adjacent reduction rows on-chip. `backward_impl="copy"` is a correctness control. Arbitrary strided inputs may still require normalization. The separate `rdna2.linear` inference operator does not support training. Run `./autoresearch.sh` for BF16 projection timings or `./autoresearch.sh mlp` for the BF16 gated-block benchmark.

## Phase 3: GPU profile, clock calibration, and bounded kernel sweep

The adapter's forward and gradient projections accounted for 77.1–77.9% of summed GPU kernel dispatch time in two ROCm traces. The separate telemetry run reproduced the latency change when the GPU clock dropped. These diagnostics are not additional samples for the full-step results above.

Clock-aware paired sweeps (`sweep_bf16.py` + `clock_matched_v2`) were calibrated on AC (22/24 clock-matched pairs, −1.26% to +0.05%) and under battery diagnostic 16-step rounds (20/24 matched pairs, −1.77% to +0.36%). Five bounded kernel variants were evaluated against the 64×64, 4×4, unroll-4 control:
- `rows32`, `unroll8`, and `lds_prefetch` were rejected.
- `reg8` (8×4 register tile, 128 threads, 0 spills) achieved +6.28%/+8.81%/+6.15% all-round reductions (20/20 clock-matched wins) and is retained as runner-up.
- **`reg8x8`** (8×8 register tile, 64 threads, VGPR 138/137/134, 0 spills) achieved **+11.08%/+11.26%/+9.38%** all-round reductions (**−10.57% pooled**, 15/15 clock-matched wins, 36/36 exact bitwise checks) and is the leading experimental finalist.

The 64-row 4×4 control remains the default pending AC primary-protocol confirmation and Milestone 4 validation. See [handoff.md](handoff.md) for full details and next steps. The pre-change experiments remain available in Git at `2442160`.
