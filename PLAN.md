# BF16 training plan for the Radeon RX 6700S

**Status:** Complete (tagged `v1.0-bf16-rx6700s`). Milestones 1–4, bounded kernel sweep, 3-process AC primary confirmation, production-viability hardening (N-D activations, in-place `replace_linear`, opt-in `tail_mode="pad"`, `torch.library.custom_op` + `torch.compile(fullgraph=True)`), and 3-process 6-layer Llama Transformer LM validation are complete. **`reg8x8`** (`64×64` output tile, `8×8` register tile, 64 threads, VGPR 138/137/134, 0 spills, `linear_reg8x8.so`) is promoted to the default BF16 training kernel (`DEFAULT_BF16_KERNEL = "reg8x8"`), while `linear.so` (4×4 `control`) remains selectable via `kernel="control"` for 1-line rollback and controlled sweeps. Note: AC confirmation and Transformer runs executed on the laptop's existing `performance` profile (`80 W` cap, `ac_online=True`) rather than `quiet`; all regime tables are kept separate. [README](README.md) · [Handoff](handoff.md) · [Measurements](autoresearch.md) · [Raw evidence](results/bf16/).

## Decision and scope

Measure whether an opt-in HIP linear layer can reduce the time for a **complete BF16 training update** relative to stock PyTorch BF16 on this laptop. Faster inference or backward alone does not count as a training win. The project targets the RX 6700S (physical gfx1032, 8 GB). The launcher uses the local ROCm compatibility target gfx1030 only in the child process. Do not change the driver, firmware, desktop power profile or global PyTorch dispatch.

The local checkpoint `2442160` contains the preceding experiments. Keep that evidence separate from new measurements. Current reports compare BF16 implementations only. The GPU has no native BF16 dot-product instruction. Store operands in BF16, widen in registers and accumulate in FP32, then round the output once. Keep master parameters, parameter gradients, loss and AdamW moments in FP32. These are internal safeguards, not additional benchmark modes. Do not substitute reduced-range arithmetic or claim native BF16 hardware acceleration.

## Milestone 1: a trustworthy training path

1. Keep `rdna2.linear` as the existing inference API. Add a first-order `rdna2.BF16Linear` compatible with `nn.Linear` parameters and optional bias. Use the existing 64 × 64 output tile, 32-value reduction blocks and 4 × 4 register accumulators. Begin with positive M, N, K divisible by 64. Reject unsupported layouts or dimensions before dispatch instead of silently timing another kernel.
2. Implement `Y = X @ W.T + b`, `dX = dY @ W`, `dW = dY.T @ X`, `db = sum(dY, rows)`. Read original contiguous matrices in backward, permute packed elements on-chip and skip gradients that were not requested. Retain the materialized-transpose path for regression checks. Honor the active PyTorch stream and cast outside the autograd function so master gradients have the correct type.
3. Test nonsquare tiles, requested-gradient subsets, absent bias, strided operands, broadcast gradients, nondefault streams, range and tie-to-even rounding. Check direct vs materialized gradients exactly for identical reduction order. Compare against an independent reference with exactly representable inputs. Reject malformed, oversized and misaligned matrix buffers. Re-run existing BF16 inference tests.
4. Exercise BF16 autocast on a 1024 → 2048 → 1024 autoencoder with SiLU. Compare predictions and each input, weight and bias derivative against stock BF16 before timing. Require finite values and relative L2 error ≤ 1% for each. Check the actual prediction and optimizer dtypes. A broken or missing adapter fails the run; it must not fall back silently.

## Milestone 2: matched measurements

- Fix seed 1769, batch 1024, inputs, initial state, MSE target, AdamW learning rate 0.001 and epsilon 1e-8. Both paths use the same BF16 autocast policy without a gradient scaler. Reuse the same synthetic batch to test optimization, not generalization. Keep data resident on the GPU.
- Isolate backward on a retained graph with `autograd.grad` and no updates. Separately time a fresh forward, loss, backward and optimizer step. Use 5 warmups and 8 interleaved rounds of 5 calls per implementation in each phase. Synchronize before timing and at round boundaries. Reverse the order regularly. Exclude compilation and preflight checks.
- Require 45 actual updates per parameter, decreasing common evaluation MSE, finite final gradients and model/optimizer tensors, nonzero second moments per parameter, and final MSE within 2% of stock. Do not promote runs that fail. Record raw round times, software versions, reported GPU target, profile, seed and optimizer checks.
- Run three independent processes on AC without changing clocks. Report medians of the 24 round means, quartiles, paired wins, peak extra PyTorch allocations during backward and the ratio of stock time to adapter time. Keep all runs, including slow ones. A small or inconsistent difference is inconclusive. The primary metric is full step latency; the secondary metric is backward time.

## Milestone 3: identify and optimize the bottleneck

1. Profile a separate untimed step. Split costs among casting, forward projections, activation, gradient projections, reductions and optimizer. Count copies and examine the actual GPU instructions and register spills. Do not infer bandwidth from total step time.
2. Vary one factor at a time. First compare 32- and 64-row tiles on 128, 512 and 1024 rows. Then vary register tiles and reduction unrolling. Try double buffering only if loads or barriers dominate. Record each build, shape, correctness result, median and rejected hypothesis in `autoresearch.jsonl`. Keep a reproducible baseline.
3. Budget at most six variants in the first sweep. Stop on any GPU failure, nonfinite value, correctness regression or repeated slowdown. Promote a change only if its median full step improves by at least 5% over the previous adapter, on at least two of three fresh runs, with no numerical regression. A change that only wins a microbenchmark stays experimental.

## Milestone 4: validate beyond the synthetic batch

- Test a bias-free gated block with residuals, changing minibatches, a second seed and a held-out shape. Include optimizer and activation memory. Check loss curves, gradient norms, moment health and checkpoint reload against stock BF16.
- Validate real-model readiness: N-D activations (`X[..., K]`), in-place `replace_linear()` model conversion preserving tied weights/hooks/optimizer references, `dispatch_summary()` fallback auditing, small-`M` and irregular-`M` padding (`tail_mode="pad"`), `torch.library.custom_op` + `torch.compile(fullgraph=True)` (`aot_eager` and `inductor`), and an end-to-end 6-layer Llama-style Transformer LM (`train_transformer_bf16.py`, 22.68M params, 43 linear layers).
- Before modifying any external training project on real datasets, re-verify representative shapes and end-to-end throughput at equal optimization progress. Keep standard PyTorch (`policy="stock"`) and 4×4 (`kernel="control"`) as one-line rollbacks.

## Reproduction and records

Run `./autoresearch.sh test`, then `./autoresearch.sh train > /tmp/bf16-train.json` (uses `reg8x8` default; pass `--kernel control` for 4×4 or `--stock-only` for isolated stock diagnosis). Run `./autoresearch.sh transformer --start-perm 0` for the 6-layer Transformer LM benchmark. `autoresearch.md` records measured findings across all regimes. Raw evidence lives in `results/bf16/`. Ignore caches and compiled shared libraries.
