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

`rdna2.BF16Linear` has the same parameters as `torch.nn.Linear`. It is opt-in and supports `kernel="control"` (4×4 default, `linear.so`) and `kernel="reg8x8"` (8×8 validated opt-in, `linear_reg8x8.so`). `rdna2.DispatchLinear` adds explicit model-level `policy` (`"stock"`, `"strict"`, `"auto"`) with fallback reason counting for unsupported shapes, keeping standard `nn.Linear` checkpoint keys (`strict=True` compatible) and never silently catching HIP launch failures.

```python
import torch
from rdna2 import BF16Linear, DispatchLinear

# Strict opt-in layer (control 4x4 default, or kernel="reg8x8")
layer = BF16Linear(1024, 2048, device="cuda", kernel="reg8x8")

# Model-level integration with explicit stock fallback on unsupported shapes
safe_layer = DispatchLinear(1024, 2048, bias=False, policy="auto", kernel="reg8x8", device="cuda")
```

One-line rollback: switch `kernel="control"` to return to 4×4, or `policy="stock"` to run standard PyTorch BF16 with no checkpoint conversion.

The HIP kernel in `linear.hip` widens BF16 values in registers and accumulates in FP32. The GPU does not gain native BF16 dot-product instructions. Direct backward loads the original contiguous matrices and interleaves adjacent reduction rows on-chip. `backward_impl="copy"` is a correctness control. Arbitrary strided inputs may still require normalization. The separate `rdna2.linear` inference operator does not support training. Run `./autoresearch.sh` for BF16 projection timings or `./autoresearch.sh mlp` for the BF16 gated-block benchmark.

## Phase 3 & Phase 4: profiling, bounded sweep, finalist selection, and Milestone 4 validation

The adapter's forward and gradient projections accounted for 77.1–77.9% of summed GPU kernel dispatch time in two ROCm traces. Clock-aware paired sweeps (`sweep_bf16.py` + frozen `clock_matched_v2`) were calibrated on AC (22/24 clock-matched pairs, −1.26% to +0.05%) and under battery diagnostic 16-step rounds (20/24 matched pairs, −1.77% to +0.36%; battery 5-step windows were unstable due to ~60–70 ms power-throttling oscillation).

Five bounded kernel variants were screened against the 64×64, 4×4, unroll-4 control (battery diagnostic 16-step protocol, `ac_online=False`, kept separate from historical AC runs):
- `rows32`, `unroll8`, and `lds_prefetch` were rejected.
- `reg8` (8×4 register tile, 128 threads, VGPR 78/79/78, 0 spills): +6.28%, +8.81%, +6.15% (20/20 clock-matched wins; runner-up).
- **`reg8x8`** (8×8 register tile, 64 threads, VGPR 138/137/134, 0 spills): **+11.08%, +11.26%, +9.38%** (**−10.57% pooled**, 15/15 clock-matched wins; selected over `reg8` directly in 3/3 runs at +5.76%, +3.73%, +3.53%, 21/21 clock-matched wins).

Phase 4 validation (`results/bf16/phase4/`, battery regime):
- **3-backend 45-update autoencoder confirmation** (`confirm-reg8x8-1.json`): 0.0823% max initial relative L2 vs stock, 0.00095% final MSE gap vs stock, exact tensor equality between 4×4 control and `reg8x8` on initial and final parameters, gradients, and AdamW moments; **6.27×** full-step speedup vs stock (41.95 → 6.69 ms, −11.57% vs 4×4) and **10.89×** backward speedup vs stock (30.96 → 2.84 ms, −12.53% vs 4×4). Note: per-round clock differences occurred during the 45-update battery run, so AC 3-process confirmation remains the default-promotion gate.
- **5-case residual SwiGLU validation** (`gated-validate-reg8x8-v2.json`): changing minibatches with frozen FP32 teacher targets across primary (`1024×1024×2048`) and held-out (`768×768×2304`) shapes × seeds `1769` and `792`, plus unsupported `M=1000`. Max initial relative L2 0.1143%, max final held-out MSE gap vs stock 0.00034%, exact update-20 checkpoint reload (parameters, gradients, optimizer moments, and eval loss) + `strict=True` stock reload compatibility, exact 135/135 `unaligned_tile_dim` fallback on `M=1000`, and lower model-attributable step peak memory than stock (128.0 vs 146.0 MiB primary; 106.6 vs 128.3 MiB held-out; identical between `reg8x8` and 4×4 control).
- **3-process gated SwiGLU benchmarks** (`gated-bench-reg8x8-diag16-{1,2,3}.json`, 16 steps/round):
  - Primary (`1024×1024×2048`): **6.45×, 6.56×, 6.24×** vs stock; **+12.01%, +11.70%, +11.46%** vs 4×4 control (24/24 paired wins, 22/22 clock-matched wins). Note: primary stock comparisons experienced long sampler gaps (up to 174 ms) while control-vs-`reg8x8` telemetry had zero read errors and full clock-matched coverage.
  - Held-out (`768×768×2304`): **5.11×, 5.12×, 5.06×** vs stock; **+9.85%, +10.09%, +10.28%** vs 4×4 control (24/24 paired wins, 18/18 clock-matched wins). Note: held-out stock Run 1/3 had `insufficient_pairs` under `clock_matched_v2` while Run 2 qualified (4/8); all three control-vs-`reg8x8` runs qualified.

The 4×4 control remains the default pending AC 3-process confirmation. See [README.md](README.md) and [handoff.md](handoff.md) for usage, rollback, and AC promotion commands. The pre-change experiments remain available in Git at `2442160`.
