# BF16 training on the Radeon RX 6700S

[Experiment plan](PLAN.md) · [README](README.md) · [Handoff](handoff.md) · [Benchmark](train_bf16.py) · [Raw measurements](results/bf16/)

## Headline Result

**`reg8x8`** (`64×64` output tile, `8×8` register tile, 64 threads, VGPR 138/137/134, 0 spills, `linear_reg8x8.so`) is promoted to the default BF16 training kernel (`DEFAULT_BF16_KERNEL = "reg8x8"`), while the 4×4 **`control`** kernel (`linear.so`) remains built and selectable via `kernel="control"` for one-line rollback and controlled sweeps.

- **6-layer Llama-style Transformer LM** (22.68M params, 43 linear layers, tied `tok_emb`/`lm_head`, `[8, 128, 512]`, AC `performance` profile, 80 W cap, 3 runs): **3.78×–3.82×** eager speedup vs stock PyTorch BF16 (**19,751–20,259 tok/s** vs 5,216–5,306 tok/s), **−7.48% to −8.29%** vs 4×4 control (24/24 paired wins, 0 fallbacks, exact `control`/`reg8x8` final state); **`torch.compile(backend="inductor", fullgraph=True)`** reaches **4.15×** vs compiled stock (**22,376** vs 5,387 tok/s, 8/8 wins); irregular `T=125` (`M=1000`) with `tail_mode="pad"` reaches **3.44×–3.45×** vs stock (0 fallbacks).
- **AC `quiet` 3-process autoencoder confirmation** (`confirm-reg8x8-ac-quiet-{1,2,3}.json`, perms `0`/`3`/`4`, `dirty=False`, 45 updates): **6.94×** pooled full-step speedup vs stock (137.37 → 19.80 ms) and **11.19×** backward speedup (74.82 → 6.69 ms); **−8.91%, −14.57%, −13.75%** vs 4×4 control (**3/3 ≥ 5%**, pooled **−14.40%**, 23/24 wins), exact `control`/`reg8x8` final state.
- **AC `performance` 3-process autoencoder confirmation** (`confirm-reg8x8-ac-{1,2,3}.json`, 45 updates): **5.87×** pooled full-step speedup vs stock (35.62 → 6.07 ms) and **11.90×** backward speedup (31.22 → 2.62 ms); **−7.90%, −6.43%, −3.08%** vs 4×4 control across perms 0/3/4 (**−6.61%** pooled step, 18/24 wins; **−12.51%** pooled backward, 22/24 wins), exact `control`/`reg8x8` initial and final state.

All measurement regimes (`AC quiet`, `battery quiet`, `AC performance`) are kept strictly separate below and never pooled.

---

## Milestone 2 Baseline (AC, `quiet` profile, 4×4 `control`)

In the original Milestone 2 baseline (`results/bf16/train-{1,2,3}.json`), the 4×4 HIP adapter took **22.03 ms per training step**, compared with **140.78 ms** for stock PyTorch BF16 on the synthetic autoencoder (pooled ratio **6.39×**, 24/24 paired wins).

| BF16 measurement (AC `quiet`, M2) | Stock PyTorch | 4×4 HIP adapter | Stock / adapter |
|---|---:|---:|---:|
| Full step, median [Q1, Q3] ms | 140.78 [90.00, 142.91] | 22.03 [16.22, 23.01] | 6.39× |
| Backward alone, median [Q1, Q3] ms | 75.38 [72.99, 77.11] | 9.54 [6.94, 10.07] | 7.90× |
| Final training MSE | 0.01938676 | 0.01938694 | |
| Extra peak allocations during backward | 80.009 MiB | 80.013 MiB | |

Both started at MSE 1.03062 and completed 45 AdamW updates per run. All tested parameter, gradient and optimizer tensors were finite at the final check. All 4,197,376 second-moment elements were nonzero. The largest initial relative L2 discrepancy across predictions and individual gradients was 0.0823%. The relative final loss gap was 0.00095%. Per-run full-step ratios were 5.46×, 6.05×, and 6.29×.

---

## Phase 3: Profiling, Bounded Sweep, and Finalist Selection (Battery `quiet`)

The adapter's forward and gradient projections accounted for 77.1–77.9% of summed GPU kernel dispatch time in two ROCm traces. Clock-aware paired sweeps (`sweep_bf16.py` + frozen `clock_matched_v2`) were calibrated on AC `quiet` (22/24 clock-matched pairs, −1.26% to +0.05%) and under battery `quiet` diagnostic 16-step rounds (20/24 matched pairs, −1.77% to +0.36%; battery 5-step windows were unstable due to ~60–70 ms power-throttling oscillation).

Five bounded kernel variants were screened against the 64×64, 4×4, unroll-4 control (`ac_online=False`, kept separate from AC runs):
- `rows32`, `unroll8`, and `lds_prefetch` were rejected.
- `reg8` (8×4 register tile, 128 threads, VGPR 78/79/78, 0 spills): +6.28%, +8.81%, +6.15% (20/20 clock-matched wins; runner-up).
- **`reg8x8`** (8×8 register tile, 64 threads, VGPR 138/137/134, 0 spills): **+11.08%, +11.26%, +9.38%** (**−10.57% pooled**, 15/15 clock-matched wins; selected directly over `reg8` in 3/3 runs at +5.76%, +3.73%, +3.53%, 21/21 clock-matched wins).

---

## Phase 4: Validation, AC Confirmation, Productionization, and 6-Layer Transformer

### Battery `quiet` Validation (`results/bf16/phase4/`)

- **3-backend 45-update autoencoder confirmation** (`confirm-reg8x8-1.json`): 0.0823% max initial relative L2 vs stock, 0.00095% final MSE gap vs stock, exact tensor equality between 4×4 control and `reg8x8` on initial and final parameters, gradients, and AdamW moments; **6.27×** full-step speedup vs stock (41.95 → 6.69 ms, −11.57% vs 4×4) and **10.89×** backward speedup vs stock (30.96 → 2.84 ms, −12.53% vs 4×4).
- **5-case residual SwiGLU validation** (`gated-validate-reg8x8-v2.json`): changing minibatches with frozen FP32 teacher targets across primary (`1024×1024×2048`) and held-out (`768×768×2304`) shapes × seeds `1769` and `792`, plus unsupported `M=1000`. Max initial relative L2 0.1143%, max final held-out MSE gap vs stock 0.00034%, exact update-20 checkpoint reload + `strict=True` stock reload compatibility, exact 135/135 `unaligned_tile_dim` fallback on `M=1000`, and lower model-attributable step peak memory than stock (128.0 vs 146.0 MiB primary; 106.6 vs 128.3 MiB held-out; identical between `reg8x8` and 4×4 control).
- **3-process gated SwiGLU benchmarks** (`gated-bench-reg8x8-diag16-{1,2,3}.json`, 16 steps/round):
  - Primary (`1024×1024×2048`): **6.45×, 6.56×, 6.24×** vs stock; **+12.01%, +11.70%, +11.46%** vs 4×4 control (24/24 paired wins, 22/22 clock-matched wins).
  - Held-out (`768×768×2304`): **5.11×, 5.12×, 5.06×** vs stock; **+9.85%, +10.09%, +10.28%** vs 4×4 control (24/24 paired wins, 18/18 clock-matched wins).
- **Small-`M` & irregular-`M` diagnostic** (`small-m-diagnostic.json`, `bench_small_m.py`): Small `M` (`64, 128, 192, 256`) yields **3.13×–5.18×** vs stock with no small-`M` cliff; irregular `M` (`65..1023`) with opt-in `tail_mode="pad"` beats Python bulk+tail `split` by +25.9–74.5% (**2.86×–6.60×** vs stock) with ≤0.0034% `dW` relative L2 vs stock.

### AC `quiet` & `performance` Confirmations and 6-Layer Transformer (`results/bf16/phase4/`)

1. **3-process AC `quiet` autoencoder confirmation** (`confirm-reg8x8-ac-quiet-{1,2,3}.json`, perms `0`, `3`, `4`, `ac_online=True`, `profile=quiet`, `git_dirty=False`, 45 updates):
   - Per-process full step vs 4×4 control: **−8.91%** (21.644 → 19.716 ms, 6.67× stock), **−14.57%** (23.151 → 19.778 ms, 7.00× stock), **−13.75%** (23.149 → 19.966 ms, 7.03× stock) — **3 of 3 processes ≥ 5%**.
   - Pooled across 24 rounds: full step **137.368 → 23.130 → 19.800 ms** (**6.94×** stock, **−14.40%** vs 4×4, 23/24 wins); backward **74.822 → 7.612 → 6.686 ms** (**11.19×** stock, **−12.16%** vs 4×4, 15/24 wins); exact `control`/`reg8x8` initial and final state.
2. **3-process AC `performance` autoencoder confirmation** (`confirm-reg8x8-ac-{1,2,3}.json`, perms `0`, `3`, `4`, `ac_online=True`, `profile=performance`, 80 W cap, `git_dirty=False`, 45 updates):
   - Per-process full step vs 4×4 control: **−7.90%** (6.503 → 5.989 ms, 5.90× stock), **−6.43%** (6.488 → 6.070 ms, 5.86× stock), **−3.08%** (6.498 → 6.298 ms, 5.72× stock) — **2 of 3 processes ≥ 5%**, satisfying the promotion gate.
   - Pooled across 24 rounds: full step **35.621 → 6.500 → 6.070 ms** (**5.87×** stock, **−6.61%** vs 4×4, 18/24 wins); backward **31.216 → 2.999 → 2.624 ms** (**11.90×** stock, **−12.51%** vs 4×4, 22/24 wins); exact `control`/`reg8x8` initial and final state (`max_rel_l2 = 0.0823%`, `mse_gap = 0.00095%`).
3. **AC `performance` diag16 corroboration** (`reg8x8-ac-diag16-1024-1.json`, 16 steps/round): **−9.99%** all-round (6.625 → 5.963 ms, 8/8 wins) and **−9.24%** clock-matched (`clock_matched_v2`, 7/7 wins).
4. **3-process 6-layer Llama-style Transformer LM** (`transformer-ac-{1,2,3}.json`, perms `0`, `3`, `4`, `profile=performance`, 22.68M params, 43 linear layers converted via `replace_linear()`, 3D `[8, 128, 512]` activations, tied `tok_emb`/`lm_head`):
   - **Eager (`T=128`):** **3.82×, 3.78×, 3.79×** vs stock (**20,259 / 19,807 / 19,751 tok/s** vs 5,306 / 5,242 / 5,216 tok/s), **−7.84%, −7.48%, −8.29%** vs 4×4 control (24/24 paired wins), 0 fallbacks across 1,935 calls, exact `control`/`reg8x8` final state, 0.094% eval-loss gap vs stock, **580.1 MiB** vs **588.6 MiB** stock model-attributable peak VRAM.
   - **`torch.compile(backend="inductor", fullgraph=True)`** (`transformer-ac-1.json`): **4.15×** vs compiled stock (**22,376** vs 5,387 tok/s, 8/8 wins, 0.307% eval-loss gap).
   - **Irregular sequence length (`T=125`, `M=1000`, `tail_mode="pad"`):** **3.44×, 3.44×, 3.45×** vs stock (54.6–55.4 ms vs 187.6–191.2 ms, 344 padded calls, 8,256 padded rows, 0 fallbacks, 0.095% eval-loss gap).

### Phase 5: Microarchitectural Optimization Sweep & Verified Opt-In `m128` (`results/bf16/phase5/`)

Following ISA-guided review against `--baseline reg8x8` (`64×64`, 8×8, 64 threads, VGPR 137/137/133, 8,704 B LDS), six bounded candidates were screened on AC `quiet` (16 steps/round):
- `reg8x8_epi` (vectorized 8× `global_store_dwordx4` + 1× hoisted 128-bit bias load + compile-time backward bias elimination, VGPR 137/137/133): +0.97% / +1.13% (+0.76% / +0.93% clock-matched).
- `reg8x8_m128` (`128×64`, 128 threads, 12,800 B LDS, 64×64 fallback for `<14` WGs or `m%128!=0`, VGPR 128/178/126): +3.03% / +3.28% (+3.00% / +3.15% clock-matched).
- `reg8x8_lds32` (`64×64` FP32 LDS, 17,408 B LDS, VGPR 240/241/237): −0.02% / +0.74% (rejected: register pressure cut occupancy).
- `reg8x8_m128n128_epi` (`128×128`, 256 threads, 16,896 B LDS, VGPR 133/127/125): +2.57% / +3.66% / +3.68% vs `reg8x8`, lost head-to-head to `reg8x8_m128_epi` (−0.76% / −2.36%, rejected).
- `reg8x8_n128_epi` (`64×128`, 128 threads, 12,800 B LDS, VGPR 133/127/126): +2.19% / +2.29% / +2.72% vs `reg8x8`, lost head-to-head to `m128` (−2.71% / −2.90%, rejected).
- **`m128`** (`reg8x8_m128_epi_occ`: `128×64` + vectorized epilogue + scoped `__launch_bounds__(128, 6)` dropping `dX` from 178 → 128 VGPRs with 0 spills; primary VGPR 133/128/126, unbounded `64×64` fallback VGPR 137/137/133): **+5.26%, +5.40%, +5.34%** (23/24 wins) in 16-step screening.

Clean-tree AC `quiet` confirmation (`results/bf16/phase5/`, `git_dirty=False`, strict integer-view bitwise equality vs `reg8x8` & `control`):
- **3-process 45-update confirmation** (`confirm-m128-vs-reg8x8-ac-quiet-{1,2,3}.json`, perms `0/3/4`): **+3.38%, +4.89%, +4.18%** vs `reg8x8` (pooled **+4.21%** step, **23/24 wins**, **7.03×** stock = `147.62 → 20.99 ms`; pooled backward **+4.35%**, **11.27×** stock).
- **Held-out SwiGLU `768×768×2304`** (`gated-heldout-m128-vs-reg8x8-ac-quiet.json`): **+2.70%** all-round & clock-matched (8/8 matched wins, exact final state).
- **6-layer Llama Transformer LM** (`transformer-m128-vs-reg8x8-ac-quiet-1.json`): eager **+4.34%** vs `reg8x8` (8/8 wins, **4.54×** stock = 5,859 vs 5,605 vs 1,290 tok/s); `inductor fullgraph=True` **4.69×** stock (6,269 vs 1,338 tok/s, 8/8 wins); irregular `T=125` pad **4.06×** stock (0 fallbacks).
- **Decision:** Because the 3-process 45-update confirmation landed just below our pre-committed ≥5% default-promotion threshold (`+4.89%` max), `reg8x8` remains `DEFAULT_BF16_KERNEL` and **`m128`** (`linear_m128.so`) ships as a verified, bitwise-identical opt-in kernel (`kernel="m128"`).

---

## Reproduction & Adapter Contract

Run in the project directory on the RX 6700S with ROCm, `hipcc`, `uv` and system PyTorch installed. `./autoresearch.sh` compiles both `linear.so` (4×4 `control`) and `linear_reg8x8.so` (8×8 `reg8x8`, default) and restricts the child process to device 0 with the local `gfx1030` compatibility target.

```bash
./autoresearch.sh test                                 # 41 unit, contract & torch.compile tests
./autoresearch.sh test-candidate reg8x8                # Isolated build, ISA check & exact checks
./autoresearch.sh train                                # Autoencoder benchmark (stock vs reg8x8 default)
./autoresearch.sh train --kernel control               # Autoencoder benchmark (stock vs 4x4 control)
./autoresearch.sh confirm reg8x8 --start-perm 0        # 3-backend 45-update confirmation
./autoresearch.sh transformer --start-perm 0           # 6-layer Llama Transformer LM benchmark
```

To inspect the committed Milestone 2 runs without a GPU, run `python report_bf16.py results/bf16/train-*.json`.

`rdna2.BF16Linear`, `rdna2.DispatchLinear`, `rdna2.bf16_linear`, and `rdna2.replace_linear` default to `kernel="reg8x8"` (`DEFAULT_BF16_KERNEL`), support 2D and N-D (`X[..., K]`) inputs, opt-in `tail_mode="pad"`, and `torch.compile(..., fullgraph=True)` via `rdna2_ops.py`. One-line rollback: pass `kernel="control"` to return to 4×4, or `policy="stock"` to run standard PyTorch BF16 with no checkpoint conversion. The pre-change experiments remain available in Git at `2442160`.
