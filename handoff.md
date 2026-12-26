# BF16 training handoff: RX 6700S

**Promoted default kernel: `reg8x8` (`linear_reg8x8.so`, `DEFAULT_BF16_KERNEL = "reg8x8"`).** Milestones 1–4, bounded sweep, AC 3-process primary confirmation, N-D / `replace_linear` / `tail_mode="pad"` / `torch.compile(fullgraph=True)` productionization, and 3-process 6-layer Llama Transformer LM validation are complete. The 4×4 `control` kernel (`linear.so`) remains built and selectable via `kernel="control"` for 1-line rollback and controlled experimental sweeps, and `policy="stock"` reverts completely to stock PyTorch BF16.

## Summary of validated results

All evidence lives in `results/bf16/` and `autoresearch.jsonl`. AC-quiet, battery-quiet, and AC-performance measurements are kept separate and never pooled.

| Stage | Regime | Comparison | Result |
|---|---|---|---:|
| Milestone 2 (AC) | AC, `quiet`, 45 updates | Stock vs 4×4 control (autoencoder) | 140.78 → 22.03 ms (**6.39×**, 24/24 wins) |
| AC A/A calibration | AC, `quiet`, 5-step | 4×4 vs 4×4 (batch 1024, 3 runs) | −0.58%, −0.99%, −0.06% (22/24 clock-matched) |
| Battery diag16 A/A | Battery, `quiet`, 16-step | 4×4 vs 4×4 (batch 1024, 3 runs) | −1.06%, +1.28%, −2.33% (20/24 clock-matched) |
| Sweep Slot 1 (`rows32`) | AC, `quiet`, 5-step | 4×4 vs 32-row | Rejected (slowdown at 512/1024) |
| Sweep Slot 2 (`reg8`) | Battery, `quiet`, 16-step | 4×4 vs 8×4 (3 runs) | +6.28%, +8.81%, +6.15% (20/20 matched wins; runner-up) |
| Sweep Slot 3 (`unroll8`) | Battery, `quiet`, 16-step | 4×4 vs unroll-8 (2 runs) | −1.48%, +1.46% (rejected, no gain) |
| Sweep Slot 4 (`reg8x8`) | Battery, `quiet`, 16-step | 4×4 vs 8×8 (3 runs) | **+11.08%, +11.26%, +9.38%** (15/15 matched wins; finalist) |
| Sweep Slot 5 (`lds_prefetch`) | Battery, `quiet`, 16-step | 4×4 vs LDS prefetch (2 runs) | −7.92%, −4.99% (0/14 matched wins; rejected) |
| Finalist selection | Battery, `quiet`, 16-step | `reg8` vs `reg8x8` (3 runs) | **+5.76%, +3.73%, +3.53%** (21/21 matched wins; `reg8x8` selected) |
| 3-backend confirmation (battery) | Battery, `quiet`, 45 updates | Stock vs 4×4 vs `reg8x8` | **6.27×** vs stock (41.95 → 6.69 ms), **−11.57%** vs 4×4; exact control/reg8x8 state |
| Milestone 4 validation (v2) | Battery, `quiet`, 45 changing batches | 4 supported SwiGLU cases + `M=1000` fallback | ≤0.1143% max L2, ≤0.00034% MSE gap vs stock, exact u20 checkpoint reload, 135/135 fallback |
| Milestone 4 primary SwiGLU | Battery, `quiet`, 16-step, 3 runs | 1024×1024×2048 (`stock` / `4×4` vs `reg8x8`) | **6.45×, 6.56×, 6.24×** vs stock; **+12.01%, +11.70%, +11.46%** vs 4×4 (22/22 matched wins) |
| Milestone 4 held-out SwiGLU | Battery, `quiet`, 16-step, 3 runs | 768×768×2304 (`stock` / `4×4` vs `reg8x8`) | **5.11×, 5.12×, 5.06×** vs stock; **+9.85%, +10.09%, +10.28%** vs 4×4 (18/18 matched wins) |
| Small-`M` & irregular-`M` diag | Battery, `quiet`, `bench_small_m.py` | `M ∈ [64..1023]`, `pad` vs `split` vs stock | Small-`M` 64–256: **3.13×–5.18×** vs stock; irregular 65–1023: `pad` **2.86×–6.60×** vs stock (+25.9–74.5% over `split`, ≤0.0034% `dW` L2) |
| **Phase 5 opt-in `m128` confirmation (`quiet`, 3 runs)** | **AC, `quiet`, 45 updates, `dirty=False`** | Stock vs `reg8x8` vs `m128` (perms 0, 3, 4) | **+3.38%, +4.89%, +4.18%** vs `reg8x8` (pooled **+4.21%** step 23/24 wins & **7.03×** stock; bwd **+4.35%** & **11.27×** stock); strict bitwise equal; kept opt-in (below 5% default gate) |
| **Phase 5 `m128` held-out SwiGLU** | **AC, `quiet`, 16-step, `dirty=False`** | `768×768×2304` (`reg8x8` vs `m128`) | **+2.70%** all-round & clock-matched (8/8 matched wins); exact final state |
| **Phase 5 `m128` 6-layer Transformer** | **AC, `quiet`, `dirty=False`** | Stock vs `reg8x8` vs `m128` (`[8, 128, 512]`) | Eager **+4.34%** vs `reg8x8` (8/8 wins, **4.54×** stock); `inductor` **4.69×** stock (8/8 wins); `T=125` pad **4.06×** stock; strict bitwise equal |
| **AC primary confirmation (`quiet`, 3 runs)** | **AC, `quiet`, 45 updates, `dirty=False`** | Stock vs 4×4 vs `reg8x8` (perms 0, 3, 4) | **+8.91%, +14.57%, +13.75%** vs 4×4 (**3/3 ≥ 5%** gate passed; pooled **+14.40%** step 23/24 wins & **6.94×** stock; bwd **+12.16%** & **11.19×** stock); exact final state |
| **AC primary confirmation (`perf`, 3 runs)** | **AC, `performance` (80 W), 45 updates** | Stock vs 4×4 vs `reg8x8` (perms 0, 3, 4) | **+7.90%, +6.43%, +3.08%** vs 4×4 (2/3 ≥ 5% gate passed; pooled **+6.61%** step 18/24 wins & **5.87×** stock; bwd **+12.51%** 22/24 wins & **11.90×** stock); exact final state |
| **AC diag16 corroboration** | **AC, `performance` (80 W), 16-step** | 4×4 vs `reg8x8` (batch 1024) | **+9.99%** all-round, **+9.24%** clock-matched (7/7 wins) |
| **6-layer Llama Transformer (eager)** | **AC, `performance` (80 W), 3 runs** | 22.68M params, 43 linears, `[8, 128, 512]` | **3.82×, 3.78×, 3.79×** vs stock (**19.8–20.3k tok/s**); **+7.84%, +7.48%, +8.29%** vs 4×4 (24/24 wins); 0 fallbacks; exact control/reg8x8 final state |
| **6-layer Llama Transformer (`inductor`)** | **AC, `performance` (80 W), `fullgraph=True`** | Compiled stock vs compiled `reg8x8` | **4.15×** vs compiled stock (**22,376** vs 5,387 tok/s, 8/8 wins, 0.307% loss gap) |
| **6-layer Llama Transformer (`T=125` pad)** | **AC, `performance` (80 W), 3 runs** | `M=1000`, `tail_mode="pad"` vs stock | **3.44×, 3.44×, 3.45×** vs stock (344 padded calls, 0 fallbacks, 0.095% loss gap) |

> **Profile separation note:** Both `AC quiet` (`confirm-reg8x8-ac-quiet-{1,2,3}.json`, `dirty=False`) and `AC performance` (`confirm-reg8x8-ac-{1,2,3}.json`, `dirty=False`) independently passed the promotion gate and are never pooled across regimes.

Memory (hardened v2 accounting):
- Primary SwiGLU (`1024×1024×2048`): 96.0 MiB persistent; model-attributable step peak **128.0 MiB** (`reg8x8` & 4×4) vs **146.0 MiB** stock (−18.0 MiB).
- Held-out SwiGLU (`768×768×2304`): 81.0 MiB persistent; model-attributable step peak **106.6 MiB** (`reg8x8` & 4×4) vs **128.3 MiB** stock (−21.6 MiB).
- 6-layer Llama Transformer (`22.68M` params): 349.1 MiB persistent; model-attributable step peak **580.1 MiB** (`reg8x8` & 4×4) vs **588.6 MiB** stock (−8.5 MiB).

## Architecture & key files

- [linear.hip](linear.hip): Parameterized `TileGeometry<Rows, RegRows, RegCols, Cols>` BF16 forward + direct backward (`dX`, `dW`, `db`) + materialized-copy control + vectorized 128-bit epilogue + scoped `BF16_MIN_WAVES_PER_EU` occupancy hint (`linear_tile_occ`). Built into `linear.so` (`control`), `linear_reg8x8.so` (`reg8x8`, default), and `linear_m128.so` (`m128`, verified opt-in).
- [rdna2_ops.py](rdna2_ops.py): Canonical `torch.library.custom_op` definitions (`rdna2_bf16::forward`, `rdna2_bf16::backward`), `register_fake`, `register_autograd`, authoritative runtime alignment/device validation, and isolated per-library binding registry for `torch.compile(fullgraph=True)`.
- [rdna2_build.py](rdna2_build.py) + [pyproject.toml](pyproject.toml) + [setup.py](setup.py) + [LICENSE](LICENSE): Configurable RDNA 2 arch detection (`gfx1030`–`gfx1036`), atomic on-demand `hipcc` compilation (`rdna2-build`, `RDNA2_OFFLOAD_ARCH`, `RDNA2_CACHE_DIR`), and installable Python packaging shipping `linear.hip`.
- [rdna2.py](rdna2.py): Public API (`DEFAULT_BF16_KERNEL = "reg8x8"`, `bf16_linear`, `BF16Linear`, `DispatchLinear`, `replace_linear`, `dispatch_summary`, `reset_dispatch_stats`, opt-in `tail_mode="pad"` for `M`-only and `tail_mode="pad_all"` for `M`/`N`/`K`).
- [test_bf16.py](test_bf16.py), [test_compile.py](test_compile.py), [test_measurement.py](test_measurement.py), [test_candidate.py](test_candidate.py): 43 unit/compile/contract/packaging tests + isolated candidate build/ISA/exact-equality verification.
- [train_transformer_bf16.py](train_transformer_bf16.py), [confirm_bf16.py](confirm_bf16.py), [train_gated_bf16.py](train_gated_bf16.py), [sweep_bf16.py](sweep_bf16.py), [bench_small_m.py](bench_small_m.py): End-to-end benchmarks and clock-aware telemetry harnesses.

## Future work (optional)

- Real-dataset fine-tuning / pretraining integration (e.g., applying `replace_linear(model, policy="auto", tail_mode="pad")` to a real HuggingFace / nanoGPT training loop and measuring end-to-end tokens/sec and validation perplexity at equal optimization progress).
- Optional fused `db` epilogue or native kernel-level masked tail loads if irregular `M` with very small `M < 64` becomes a priority.
