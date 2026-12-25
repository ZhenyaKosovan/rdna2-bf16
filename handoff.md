# BF16 training handoff: RX 6700S

**Keep the 64-row kernel.** Phase 3 isolated the main GPU costs and reproduced the latency shift. The smaller tile failed the full-step test at the target batch size. The sweep stopped under the [plan's slowdown rule](PLAN.md#milestone-3-identify-and-optimize-the-bottleneck). No new tuning configuration was promoted.

## Start here

Work in `~/dev/rdna2-bf16`. Commit `3bd0afd` is the pre-profiling BF16 training baseline. This is a local synthetic experiment, not a model throughput result. The current task is to stabilize the comparison **before** trying another kernel. Keep the existing AC and `quiet` profile. Do not change clocks, driver settings or global dispatch.

The workload is a 1024 → 2048 → 1024 SiLU autoencoder with AdamW, seed 1769. The primary metric is synchronized wall time per complete BF16 update, including optimizer work. The previous [three-process benchmark](autoresearch.md) measured 22.03 ms for the adapter and 140.78 ms for stock at batch 1024. Do not compare a new run to those numbers in isolation. Always pair it with the control in the same process.

## What the profiler found

`profile_bf16.py` marks forward, backward and optimizer with ROCtx. `profile_report.py` joins `rocprofv3` timestamps to these ranges and inspects the actual offload bundle in `linear.so`. Each trace has five warmed-up steps per backend. [Original trace summary](results/bf16/phase3/profile.json) and [control after parameterizing the kernel](results/bf16/phase3/profile-control.json) agree on the main bottleneck.

| Adapter operation | Median summed dispatch time per step, control |
|---|---:|
| Gradient projections | 5.156 ms |
| Forward projections | 3.521 ms |
| AdamW | 1.446 ms |
| Casts | 0.278 ms |
| Reductions | 0.194 ms |
| SiLU forward and backward | 0.092 ms |
| Loss and other | 0.102 ms |

- Projections account for 77.1–77.9% of summed adapter dispatch duration and about 97% for stock. Stock's two long `Cijk_Ailk_Bjlk_BBS_BH_MT64x1x64` gradient dispatches per step stand out. The adapter launches two forward, one input-gradient and two weight-gradient projections per step. The first layer does not need an input gradient.
- The profiler synchronizes at phase boundaries. Dispatch sums exclude host gaps and are **not** end-to-end timings. The table shows medians by category. Shares use totals over all five steps, not sums of medians.
- [Copy counts](results/bf16/phase3/copies.json): zero `clone` or `contiguous` calls in either measured step. The adapter recorded 13 `_to_copy` and 13 `copy_` calls. These nested counts are not 26 separate transfers. The traces show no transfer events inside the marked ranges. Dtype conversion kernels still run.
- The control image uses 47/49/50 vector registers for forward/dX/dW, 8,704 bytes of shared memory per block and zero reported register spills or private scratch. The code contains FP32 fused multiply-adds, on-chip permutations in backward and two static barrier sites per tile kernel. Static instruction counts do not measure stall time. There is no evidence yet for prioritizing double buffering.

## Tile decision

[Full round data](results/bf16/phase3/rows32.json). `sweep_bf16.py` compiles the candidate in a temporary directory, with `-DBF16_ROWS=32` as the only build change. Both adapters see the same inputs and initial weights. Each does 5 warmup updates and 8 interleaved rounds of 5 updates. The control is 64 × 64 with a 4 × 4 register tile and reduction unroll 4.

| Batch | Control ms | Candidate ms | Candidate time change | Candidate wins |
|---:|---:|---:|---:|---:|
| 128 | 4.327 | 4.068 | −6.0% | 4/8 |
| 512 | 9.414 | 9.735 | +3.4% | 3/8 |
| 1024 | 16.703 | 17.692 | +5.9% | 0/8 |

The two builds produced identical final MSE at each size. The largest initial relative L2 discrepancy vs stock was 0.0834%. The apparent gain at 128 is one process with evenly split paired wins, not evidence for a new dispatch rule. The 512 and 1024 regressions triggered the stop. `reg8` and `unroll8` are experimental build switches, **not tested results**.

## Why clocks matter

A [separate unprofiled telemetry run](results/bf16/phase3/telemetry.json) sampled Radeon hwmon about every 20 ms while training. Adapter medians for rounds 0–4 vs 5–7 were 15.81 → 22.06 ms, GPU clock 750 → 497 MHz, power 27.5 → 22 W and junction temperature 56 → 55 °C. Memory clock stayed at 875 MHz. The stock path slowed too. The clock drop coincided with the slowdown, but the cause is unknown. This does not establish thermal throttling or explain the tile result. The tile sweep itself did not log clocks.

## Next steps, in order

1. **Measure clock variation in the paired sweep — DONE.** `sweep_bf16.py` now uses monotonic-deadline `sample_hwmon()` (5 ms default) around `train_bf16.measure()`, records raw samples, sampler health, order-stratified summaries, provenance, template-aware `profile_report.isa()` with disassembly hashes, and frozen `clock_matched_v2` (time-weighted mean SCLK, span/gap/invalid-clock checks, ≥4 matched pairs across both execution orders). Three standalone batch-1024 A/A runs (`results/bf16/phase3/control-aa-1024-{1,2,3}.json`, plus `--no-telemetry` and 10 ms perturbation checks) established an A/A noise band of −0.99% to −0.06% all-round (22/24 clock-matched pairs, −1.26% to +0.05%) and verified that two rejected clock-mismatched A/A rounds produced spurious +5.19% and +6.29% gains. Batch 128 showed 70% round spread under ~80 ms quasi-periodic SCLK oscillation and is deferred.
2. **Check batch 128 only if it matters — DEFERRED.** Deferred unless small-batch training becomes an explicit target, as 20 ms windows capture ~1/4 of the SCLK oscillation cycle.
3. **Next bounded experiment (frozen rules, 6-variant budget):** start with the unchanged 64-row control at batch 1024 (5 ms sampling, alternating start order across processes).
   - Slot 1 (`rows32`): rejected (repeated slowdown at 512/1024).
   - Slot 2 (`reg8`): **leading candidate (advance to confirmation)**. Under 16-step diagnostic battery screening (`results/bf16/phase3/reg8-battery-diag16-1024-{1,2,3}.json`, after 16-step battery A/A `control-aa-battery-diag16-1024-{1,2,3}.json` calibrated to −0.55%/+0.36%/−1.77% clock-matched on 20/24 pairs), `reg8` achieved **+6.28%, +8.81%, +6.15%** all-round reductions, **+7.00%, +7.26%, +6.45%** clock-matched (`status=ok` 3/3), **20/20 clock-matched wins** across both orders (8/8 wins even when candidate SCLK was lower), `VGPR=78/79/78`, 0 spills, bitwise-identical final MSE. Keep default unchanged until remaining slots and AC confirmation complete.
   - Slot 3 (`unroll8`): **rejected_no_gain** (`results/bf16/phase3/unroll8-battery-diag16-1024-{1,2}.json`; all-round −1.48%, +1.46%; clock-matched −0.40%, −0.70%, 7/13 wins; LLVM merely doubled the serialized loop body).
   - Slot 4 (`reg8x8`): **next** — generalize `TileGeometry<Rows, RegRows, RegCols>` + `LdsPrefetch` in `linear.hip`, extend ISA parser & candidate correctness tests, inspect VGPR/spills before timing.
   - Slot 5 (`lds_prefetch`): high priority — software-pipeline `ds_read_b128` for `t+1` across `t` iterations on 4×4 control (ISA confirmed LLVM emits immediate `s_waitcnt lgkmcnt(0)` and already hoists BF16 widening across forward, `dx`, and `dw`, retiring `unpack_reuse`).
   - Slot 6 (`conditional`): reserve for `reg8 + lds_prefetch` (only if `lds_prefetch` independently wins with genuine ISA overlap) or `wave16x32` (only if Slot 4 shows LDS/wave-mapping bottleneck).
   - Keep all-round median full-step latency primary; promote only on ≥5% all-round improvement in at least 2 of 3 fresh runs corroborated by paired/clock-matched diagnostics and full stock BF16 validation. Stop immediately on GPU failure, nonfinite value or correctness regression; stop a candidate on ≥3% repeated slowdown corroborated by clock-matched results.
4. **Validate transfer to real training.** Require initial relative L2 ≤ 1% for each prediction and derivative, 45 real updates, finite gradients, nonzero optimizer second moments for each parameter and final MSE within 2% of stock. Then test a gated block, changing minibatches, a second seed and a held-out shape before recommending a model change. No external model or dataset is needed yet.

## Commands

Run from the project root. The launcher selects GPU 0 and the local ROCm compatibility target for the process only. The physical GPU is gfx1032. The profiling command needs `rocprofv3`, ROCtx and the LLVM tools in `/opt/rocm`. `telemetry` expects the laptop's specific hwmon sensors. Use a fresh directory so the recorded evidence is not overwritten.

```bash
cd ~/dev/rdna2-bf16
out=$(mktemp -d)
./autoresearch.sh test
./autoresearch.sh profile > "$out/profile.json"
./autoresearch.sh copies > "$out/copies.json"
./autoresearch.sh telemetry > "$out/telemetry.json"
./autoresearch.sh train > "$out/train.json"
# After adding clock sampling to the paired sweep, if batch 128 is relevant:
./autoresearch.sh sweep rows32 --batch 128 > "$out/rows32-128.json"
```

The stored phase 3 reports contain per-step grouped timings and static metadata, not raw profiler CSVs. The launcher removes temporary CSVs after making the report. To retain raw traces for new analysis, change the output directory and cleanup in `autoresearch.sh` before running. Record decisions and evidence paths in `autoresearch.jsonl`.
