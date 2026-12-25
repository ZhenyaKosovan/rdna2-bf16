# rdna2-bf16: Opt-In BF16 Training Kernels for Radeon RX 6700S (RDNA 2)

Opt-in HIP BF16 linear kernels for PyTorch training on the AMD Radeon RX 6700S (physical `gfx1032`, 8 GB VRAM, local ROCm compatibility target `gfx1030`).

RDNA 2 has no native BF16 dot-product instruction. These kernels store operands in BF16, widen in registers, accumulate in FP32, and round outputs once, while keeping master parameters, gradients, loss, and AdamW moments in FP32. Direct backward reads contiguous forward matrices and interleaves reduction rows on-chip with no materialized transpose copies.

## Measured Performance

The promoted default BF16 training kernel is **`reg8x8`** (`64×64` output tile, `8×8` register tile, 64 threads, VGPR 138/137/134, 0 spills, `linear_reg8x8.so`), with the 4×4 **`control`** kernel (`linear.so`) preserved for 1-line rollback and controlled sweeps.

Measurements from different power/profile regimes are reported separately and never pooled:

### 6-Layer Llama-Style Transformer LM (22.68M params, 43 linear layers, AC, `performance` profile, 80 W cap)

Synthetic next-token language modeling (`B=8`, `T=128`, `d_model=512`, `d_ff=1408`, `vocab=8192`, RMSNorm + RoPE + causal SDPA + SwiGLU + tied `tok_emb`/`lm_head`, 3 independent processes, `results/bf16/phase4/transformer-ac-{1,2,3}.json`):

| Mode | Stock PyTorch BF16 | 4×4 `control` | 8×8 `reg8x8` (default) | `reg8x8` vs Stock | `reg8x8` vs 4×4 |
|---|---:|---:|---:|---:|---:|
| **Eager (`T=128`, 3 runs)** | 5,216–5,306 tok/s (193.0–196.3 ms) | 18,114–18,670 tok/s (54.8–56.5 ms) | **19,751–20,259 tok/s** (**50.5–51.8 ms**) | **3.78×–3.82×** | **−7.48% to −8.29%** (24/24 wins) |
| **`torch.compile` (`inductor`, `fullgraph=True`)** | 5,387 tok/s (190.1 ms) | — | **22,376 tok/s** (**45.8 ms**) | **4.15×** (8/8 wins) | — |
| **Irregular `T=125` (`M=1000`, `tail_mode="pad"`, 3 runs)** | 187.6–191.2 ms | — | **54.6–55.4 ms** (0 fallbacks, 344 padded calls) | **3.44×–3.45×** | — |

- Exact `control` vs `reg8x8` final parameter and AdamW state equality; 0.094% eval-loss gap vs stock (eager), 0.307% (`inductor`), 0.095% (`T=125` padded); 0 fallback calls across all 1,935 linear dispatches; lower model-attributable peak VRAM (**580.1 MiB** vs **588.6 MiB** stock).

### AC Primary Confirmation & Synthetic Benchmarks

| Regime & Profile | Workload | Stock PyTorch BF16 | 4×4 `control` | 8×8 `reg8x8` (default) | Result |
|---|---|---:|---:|---:|---|
| **AC, `performance`** (3 runs, 45 updates) | 1024→2048→1024 SiLU autoencoder | 35.62 ms step / 31.22 ms bwd | 6.50 ms step / 3.00 ms bwd | **6.07 ms step / 2.62 ms bwd** | **5.87×** step (**11.90×** bwd) vs stock; **−6.61%** pooled step (−7.90%, −6.43%, −3.08%, 18/24 wins) & **−12.51%** bwd (22/24 wins) vs 4×4 |
| **AC, `performance`** (diag16, 1 run) | 1024→2048→1024 SiLU autoencoder | — | 6.62 ms | **5.96 ms** | **−9.99%** all-round, **−9.24%** clock-matched (7/7 wins) vs 4×4 |
| **AC, `quiet`** (historical M2, 3 runs) | 1024→2048→1024 SiLU autoencoder | 140.78 ms | 22.03 ms | — | **6.39×** step (24/24 wins) vs stock |
| **Battery, `quiet`** (3 runs, diag16) | Residual SwiGLU (`1024×1024×2048` & held-out `768×768×2304`) | — | — | **6.24–6.56×** (primary) / **5.06–5.12×** (held-out) vs stock | **−11.46% to −12.01%** / **−9.85% to −10.28%** vs 4×4 (40/40 clock-matched wins); 18–21.6 MiB lower peak VRAM than stock |

> **Profile note:** The AC primary confirmation and Transformer runs were executed on the laptop's existing `performance` profile (`80 W` GPU power cap, `ac_online=True`) without altering desktop power settings; earlier Milestone 2 and battery benchmarks ran on `quiet`. Synthetic benchmarks and this 22.7M-parameter Transformer do not automatically predict throughput on unmeasured models or real datasets without workload-specific benchmarking.

## Requirements & Build

Requires ROCm (`hipcc`, `/opt/rocm`), PyTorch with HIP, and `uv`. `./autoresearch.sh` sets process-local `HIP_VISIBLE_DEVICES=0 HSA_OVERRIDE_GFX_VERSION=10.3.0` and builds both `linear.so` (4×4 `control`) and `linear_reg8x8.so` (8×8 `reg8x8`, default) automatically from `linear.hip`.

```bash
./autoresearch.sh test                   # Build both libraries and run all 41 unit & compile tests
./autoresearch.sh test-candidate reg8x8  # Isolated build, ISA resource check & exact numerical suite
```

## Python API & One-Line Rollback

No global PyTorch dispatch patches are applied. All modules keep standard `nn.Linear` `weight`/`bias` parameter names (`strict=True` checkpoint compatible with `torch.nn.Linear`). Standalone Python processes must set the same ROCm environment as `./autoresearch.sh` (`HIP_VISIBLE_DEVICES=0 HSA_OVERRIDE_GFX_VERSION=10.3.0`).

```python
import torch
from rdna2 import BF16Linear, DispatchLinear, bf16_linear, dispatch_summary, replace_linear

# Configure kernel and dispatch policy in one place:
BF16_KERNEL = "reg8x8"   # default ("reg8x8", 8x8) or "control" (4x4 rollback)
BF16_POLICY = "auto"     # "auto" (HIP + stock fallback), "strict" (raise), or "stock"

# Convert any existing PyTorch model in-place (preserves tied weights, hooks & optimizer refs):
# replace_linear(model, kernel=BF16_KERNEL, policy=BF16_POLICY, tail_mode="pad", skip_names=("lm_head",))
# print(dispatch_summary(model))

# Or construct individual layers (supports 2D [M, K] and N-D [B, T, K] inputs + torch.compile):
layer = DispatchLinear(1024, 2048, bias=False, policy=BF16_POLICY, kernel=BF16_KERNEL, device="cuda")

x = torch.randn(4, 256, 1024, device="cuda")  # 3D [B, T, K] with M_flat = 1024
with torch.autocast("cuda", dtype=torch.bfloat16):
    y = layer(x)

# Functional API (defaults to kernel="reg8x8"):
# y = bf16_linear(x, weight, bias)
```

**One-line rollback:**
- Set `BF16_KERNEL = "control"` to revert from 8×8 (`reg8x8`) to 4×4 (`control`).
- Set `BF16_POLICY = "stock"` to revert completely to stock PyTorch BF16.
Neither requires recompilation, checkpoint conversion, or optimizer changes.

## Supported Shapes, Padding & Fallback Contract

- **Supported training shapes:** Strided tensors `X[..., K]` (`ndim >= 2`) on the current RX 6700S ROCm device with positive flattened `M = prod(X.shape[:-1])`, `N`, `K` divisible by 64, 16-byte aligned buffers, BF16 inputs (or FP32 under `torch.autocast("cuda", dtype=torch.bfloat16)`), and first-order gradients (higher-order gradients are unsupported).
- **Small `M` & irregular `M` (`tail_mode="pad"`):** Small `M` (`64..256`) sustains **3.13×–5.18×** vs stock with no small-`M` cliff (`results/bf16/phase4/small-m-diagnostic.json`). Opt-in `tail_mode="pad"` zero-pads flattened `M` to the next multiple of 64 (default `tail_mode="fallback"` routes `M % 64 != 0` to stock PyTorch). Across `M = 65..1023`, `pad` beats Python bulk+tail splitting by +25.9–74.5% (**2.86×–6.60×** vs stock) with ≤0.0034% `dW` relative L2 difference vs stock BF16.
- **Fallback (`DispatchLinear`, `policy="auto"`):** pre-checks every requirement before dispatch and routes unsupported inputs (e.g., `N % 64 != 0`, 1D tensors, misaligned buffers, or FP16 autocast) to `torch.nn.functional.linear`, counting every fallback by reason in `dispatch_summary(model)`. Actual HIP runtime errors are **never** swallowed or silently retried.
- **`torch.compile`:** `bf16_linear`, `BF16Linear`, and `DispatchLinear` route through `torch.library.custom_op` definitions (`rdna2_ops.py`) and support `torch.compile(..., fullgraph=True)` on both `aot_eager` and `inductor` backends. Eager-mode counters are skipped during compilation to avoid counter-driven recompilation; run an eager pass with `dispatch_summary(model)` to verify coverage before compiling. Under `torch.compile`, misaligned contiguous BF16 or unsupported buffers are checked authoritatively inside the custom op (raising `ValueError`) rather than falling back as in eager mode.

## CLI Workflows

```bash
./autoresearch.sh test                                 # Build + run all 41 unit & torch.compile tests
./autoresearch.sh train                                # Autoencoder benchmark (stock vs reg8x8 default)
./autoresearch.sh train --kernel control               # Autoencoder benchmark (stock vs 4x4 control)
./autoresearch.sh confirm reg8x8 --start-perm 0        # 3-backend 45-update confirmation (stock/control/reg8x8)
./autoresearch.sh gated reg8x8 --validate-only         # Milestone 4 5-case SwiGLU + checkpoint + fallback check
./autoresearch.sh transformer --start-perm 0           # 6-layer Llama Transformer LM (eager + inductor + T=125 pad)
```

See [PLAN.md](PLAN.md), [autoresearch.md](autoresearch.md), and [handoff.md](handoff.md) for full experimental methodology, per-regime evidence, and provenance.
