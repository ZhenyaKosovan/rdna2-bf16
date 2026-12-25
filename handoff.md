# BF16 training handoff: RX 6700S

**Validated opt-in kernel: `reg8x8` (`linear_reg8x8.so`).** Milestones 1–3 and synthetic Milestone 4 validation are complete. `reg8x8` (64×64 output tile, 8×8 register tile, 64 threads, 0 spills, VGPR 138/137/134) is exposed as an opt-in kernel via `kernel="reg8x8"` in `rdna2.bf16_linear`, `rdna2.BF16Linear`, `rdna2.DispatchLinear`, and `./autoresearch.sh train --kernel reg8x8`. The 4×4 `control` kernel (`linear.so`) remains the default until the 3-process AC primary confirmation runs.

## Summary of validated results

All evidence lives in `results/bf16/` and `autoresearch.jsonl`. AC and battery measurements are kept separate and never pooled.

| Stage | Regime | Comparison | Result |
|---|---|---|---:|
| Milestone 2 (AC) | AC, `quiet`, 45 updates | Stock vs 4×4 control (autoencoder) | 140.78 → 22.03 ms (**6.39×**, 24/24 wins) |
| AC A/A calibration | AC, `quiet`, 5-step | 4×4 vs 4×4 (batch 1024, 3 runs) | −0.58%, −0.99%, −0.06% (22/24 clock-matched) |
| Battery diag16 A/A | Battery, `quiet`, 16-step | 4×4 vs 4×4 (batch 1024, 3 runs) | −1.06%, +1.28%, −2.33% (20/24 clock-matched) |
| Sweep Slot 1 (`rows32`) | AC, 5-step | 4×4 vs 32-row | Rejected (slowdown at 512/1024) |
| Sweep Slot 2 (`reg8`) | Battery, 16-step | 4×4 vs 8×4 (3 runs) | +6.28%, +8.81%, +6.15% (20/20 matched wins; runner-up) |
| Sweep Slot 3 (`unroll8`) | Battery, 16-step | 4×4 vs unroll-8 (2 runs) | −1.48%, +1.46% (rejected, no gain) |
| Sweep Slot 4 (`reg8x8`) | Battery, 16-step | 4×4 vs 8×8 (3 runs) | **+11.08%, +11.26%, +9.38%** (15/15 matched wins; finalist) |
| Sweep Slot 5 (`lds_prefetch`) | Battery, 16-step | 4×4 vs LDS prefetch (2 runs) | −7.92%, −4.99% (0/14 matched wins; rejected) |
| Finalist selection | Battery, 16-step | `reg8` vs `reg8x8` (3 runs) | **+5.76%, +3.73%, +3.53%** (21/21 matched wins; `reg8x8` selected) |
| 3-backend confirmation | Battery, 45 updates | Stock vs 4×4 vs `reg8x8` | **6.27×** vs stock (41.95 → 6.69 ms), **−11.57%** vs 4×4; exact control/reg8x8 state |
| Milestone 4 validation (v2) | Battery, 45 changing batches | 4 supported SwiGLU cases + `M=1000` fallback | ≤0.1143% max L2, ≤0.00034% MSE gap vs stock, exact u20 checkpoint reload, 135/135 fallback |
| Milestone 4 primary SwiGLU | Battery, 16-step, 3 runs | 1024×1024×2048 (`stock` / `4×4` vs `reg8x8`) | **6.45×, 6.56×, 6.24×** vs stock; **+12.01%, +11.70%, +11.46%** vs 4×4 (22/22 matched wins) |
| Milestone 4 held-out SwiGLU | Battery, 16-step, 3 runs | 768×768×2304 (`stock` / `4×4` vs `reg8x8`) | **5.11×, 5.12×, 5.06×** vs stock; **+9.85%, +10.09%, +10.28%** vs 4×4 (18/18 matched wins) |

Memory (hardened v2 accounting, exact `param + grad + optimizer = persistent`):
- Primary SwiGLU (`1024×1024×2048`): 96.0 MiB persistent; model-attributable step peak **128.0 MiB** (`reg8x8` and 4×4 control) vs **146.0 MiB** stock (−18.0 MiB vs stock).
- Held-out SwiGLU (`768×768×2304`): 81.0 MiB persistent; model-attributable step peak **106.6 MiB** (`reg8x8` and 4×4 control) vs **128.3 MiB** stock (−21.6 MiB vs stock).

## Remaining gates (outside this battery session)

1. **AC primary-protocol promotion gate** (when plugged into AC power, `quiet` profile):
   ```bash
   cd ~/dev/rdna2-bf16
   out=$(mktemp -d)
   ./autoresearch.sh confirm reg8x8 --start-perm 0 > "$out/confirm-reg8x8-ac-1.json"
   ./autoresearch.sh confirm reg8x8 --start-perm 3 > "$out/confirm-reg8x8-ac-2.json"
   ./autoresearch.sh confirm reg8x8 --start-perm 4 > "$out/confirm-reg8x8-ac-3.json"
   ```
   Promote `reg8x8` to the default only if `ac_online_start == ac_online_end == True`, clean tree, all correctness & exact control/reg8x8 state checks pass, and ≥2 of 3 processes show ≥5% all-round full-step reduction vs 4×4 control without order reversal. Keep `kernel="control"` selectable for one-line rollback.
2. **Real-model / real-dataset throughput validation (future work):** choose a user-approved model and dataset fitting in 8 GB VRAM, wire `DispatchLinear(policy="auto", kernel="reg8x8")`, verify fallback counts, and measure end-to-end tokens/s or examples/s at equal optimization progress vs stock BF16.
