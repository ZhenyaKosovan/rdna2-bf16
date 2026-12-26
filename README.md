# rdna2-bf16: Opt-In BF16 Training Kernels for AMD RDNA 2 GPUs

Opt-in HIP BF16 linear kernels for PyTorch training on AMD RDNA 2 GPUs (`gfx1030`–`gfx1036`), developed and benchmarked on the Radeon RX 6700S (physical `gfx1032`, 8 GB VRAM, local ROCm compatibility target `gfx1030`). MIT licensed.

RDNA 2 has no native BF16 dot-product instruction. These kernels store operands in BF16, widen in registers, accumulate in FP32, and round outputs once, while keeping master parameters, gradients, loss, and AdamW moments in FP32. Direct backward reads contiguous forward matrices and interleaves reduction rows on-chip with no materialized transpose copies.

## Measured Performance

The default BF16 training kernel is **`reg8x8`** (`64×64` output tile, `8×8` register tile, 64 threads, VGPR 137/137/133, 0 spills, `linear_reg8x8.so`). Two additional kernels are built and selectable without recompilation:
- **`m128`** (verified opt-in, `linear_m128.so`): adaptive `128×64` output tile (128 threads / 4 waves, 12,800 B LDS, vectorized 128-bit epilogue stores, hoisted bias load, `__launch_bounds__(128, 6)` → VGPR 133/128/126, 0 spills) with automatic `64×64` fallback for small or non-128-multiple grids. Bitwise identical to `reg8x8` and `control`; wins **39/40** paired rounds across autoencoder (**+4.21%** pooled, **7.03×** stock), 6-layer Transformer (**+4.34%** eager, **4.54×** stock / **4.69×** `inductor` on `AC quiet`), held-out SwiGLU `768×768×2304` (**+2.70%**, 8/8 clock-matched wins), and `M=256` (**+10.64%**), while remaining opt-in because its 3-process 45-update confirmation (+3.38%, +4.89%, +4.18%) fell slightly short of our strict ≥5% default-promotion bar.
- **`control`** (rollback reference, `linear.so`): original `64×64` / `4×4` baseline.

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
| **AC, `quiet`** (3 runs, 45 updates, `m128` vs `reg8x8`, `dirty=False`) | 1024→2048→1024 SiLU autoencoder | 147.62 ms step / 81.11 ms bwd | 21.91 ms (`reg8x8`) | **20.99 ms (`m128`)** | **7.03×** step (**11.27×** bwd) vs stock; **−4.21%** pooled step (−3.38%, −4.89%, −4.18%, 23/24 wins) & **−4.35%** bwd vs `reg8x8` (opt-in) |
| **AC, `quiet`** (6-layer Transformer LM, `m128` vs `reg8x8`, `dirty=False`) | 22.68M params, 43 linears (`[8, 128, 512]`) | 1,290 tok/s (794.0 ms) | 5,605 tok/s (`reg8x8`) | **5,859 tok/s eager / 6,269 `inductor`** (`m128`) | **4.54×** eager (**−4.34%** vs `reg8x8`, 8/8 wins), **4.69×** `inductor fullgraph=True`, **4.06×** `T=125` pad |
| **AC, `quiet`** (3 runs, 45 updates, `dirty=False`) | 1024→2048→1024 SiLU autoencoder | 137.37 ms step / 74.82 ms bwd | 23.13 ms step / 7.61 ms bwd | **19.80 ms step / 6.69 ms bwd** | **6.94×** step (**11.19×** bwd) vs stock; **−14.40%** pooled step (−8.91%, −14.57%, −13.75%, **3/3 ≥ 5%**, 23/24 wins) & **−12.16%** bwd vs 4×4 |
| **AC, `performance`** (3 runs, 45 updates) | 1024→2048→1024 SiLU autoencoder | 35.62 ms step / 31.22 ms bwd | 6.50 ms step / 3.00 ms bwd | **6.07 ms step / 2.62 ms bwd** | **5.87×** step (**11.90×** bwd) vs stock; **−6.61%** pooled step (−7.90%, −6.43%, −3.08%, 18/24 wins) & **−12.51%** bwd (22/24 wins) vs 4×4 |
| **AC, `performance`** (diag16, 1 run) | 1024→2048→1024 SiLU autoencoder | — | 6.62 ms | **5.96 ms** | **−9.99%** all-round, **−9.24%** clock-matched (7/7 wins) vs 4×4 |
| **AC, `quiet`** (historical M2, 3 runs) | 1024→2048→1024 SiLU autoencoder | 140.78 ms | 22.03 ms | — | **6.39×** step (24/24 wins) vs stock |
| **Battery, `quiet`** (3 runs, diag16) | Residual SwiGLU (`1024×1024×2048` & held-out `768×768×2304`) | — | — | **6.24–6.56×** (primary) / **5.06–5.12×** (held-out) vs stock | **−11.46% to −12.01%** / **−9.85% to −10.28%** vs 4×4 (40/40 clock-matched wins); 18–21.6 MiB lower peak VRAM than stock |

> **Profile note:** Each power/profile regime (`AC quiet`, `AC performance`, and `battery quiet`) is reported separately and never pooled. Both `AC quiet` (3/3 runs ≥ 5%) and `AC performance` (2/3 runs ≥ 5%) independently pass the promotion gate.

## Installation, Requirements & Build

Requires ROCm (`hipcc`, `/opt/rocm`), PyTorch with HIP, and Python ≥ 3.10. Supports all RDNA 2 targets (`gfx1030`, `gfx1031`, `gfx1032`, `gfx1034`, `gfx1035`, `gfx1036`):

```bash
# Install into any Python environment (ships linear.hip and auto-compiles on first use):
pip install --no-build-isolation --no-deps -e .   # or: pip install .

# Optional: pre-compile kernels explicitly for your target RDNA 2 arch
rdna2-build                     # auto-detects active ROCm GPU (or RDNA2_OFFLOAD_ARCH)
rdna2-build --arch gfx1031      # cross-build for RX 6700 XT (writes linear_*_gfx1031.so)
```

On first GPU call, `rdna2` detects the active device's `gcnArchName` and automatically compiles the matching kernel library atomically into the package directory (when writable) or `~/.cache/rdna2-bf16` (override with `RDNA2_CACHE_DIR`, `RDNA2_OFFLOAD_ARCH`, or disable with `RDNA2_AUTO_BUILD=0`).

For local RX 6700S development & benchmarks, `./autoresearch.sh` sets process-local `HIP_VISIBLE_DEVICES=0 HSA_OVERRIDE_GFX_VERSION=10.3.0` (unless `RDNA2_OFFLOAD_ARCH` is set) and builds both `linear.so` (4×4 `control`) and `linear_reg8x8.so` (8×8 `reg8x8`, default):

```bash
./autoresearch.sh test                   # Build both libraries and run all 43 unit & compile tests
./autoresearch.sh test-candidate reg8x8  # Isolated build, ISA resource check & exact numerical suite
```

## Python API & One-Line Rollback

No global PyTorch dispatch patches are applied. All modules keep standard `nn.Linear` `weight`/`bias` parameter names (`strict=True` checkpoint compatible with `torch.nn.Linear`). Standalone Python processes must set the same ROCm environment as `./autoresearch.sh` (`HIP_VISIBLE_DEVICES=0 HSA_OVERRIDE_GFX_VERSION=10.3.0`).

```python
import torch
from rdna2 import BF16Linear, DispatchLinear, bf16_linear, dispatch_summary, replace_linear

# Configure kernel and dispatch policy in one place:
BF16_KERNEL = "reg8x8"   # default ("reg8x8"), faster opt-in ("m128"), or 4x4 rollback ("control")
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

- **Supported training shapes:** Strided tensors `X[..., K]` (`ndim >= 2`) on the current RDNA 2 ROCm device (`gfx1030`–`gfx1036`) with positive flattened `M = prod(X.shape[:-1])`, `N`, `K` divisible by 64, 16-byte aligned buffers, BF16 inputs (or FP32 under `torch.autocast("cuda", dtype=torch.bfloat16)`), and first-order gradients (higher-order gradients are unsupported).
- **Tail padding modes (`tail_mode`):**
  - `"fallback"` (default): routes any unaligned dimension (`% 64 != 0`) to stock PyTorch.
  - `"pad"`: zero-pads irregular `M` only (zero weight copies). Small `M` (`64..256`) sustains **3.13×–5.18×** vs stock (`results/bf16/phase4/small-m-diagnostic.json`); irregular `M = 65..1023` yields **2.86×–6.60×** vs stock (≤0.0034% `dW` relative L2).
  - `"pad_all"`: zero-pads any unaligned `M`, `N`, and/or `K` in BF16 to multiples of 64 (autograd restores exact FP32 master gradients). Measured on RX 6700S (`AC quiet`, fwd+bwd): GPT-2 `lm_head` (`N=50257`, `K=768`, `M=1024`) **1.81×** vs stock (266.6 → 147.0 ms), BERT `lm_head` (`N=30522`) **1.56×**, Whisper `lm_head` (`N=51865`) **1.42×**, odd `1024×1000×1000` **3.92×**, all-odd `1000×1000×1000` **3.79×** (all L2 ≤ 0.009%). Tiny layers (`N=16`, `128×128×100`, `16×16×16`) are slower than stock (0.48×–0.78×) due to tile padding inflation — pass them in `skip_names` if using `pad_all` model-wide.
- **Fallback (`DispatchLinear`, `policy="auto"`):** pre-checks every requirement before dispatch and routes unsupported inputs (e.g., `N % 64 != 0`, 1D tensors, misaligned buffers, or FP16 autocast) to `torch.nn.functional.linear`, counting every fallback by reason in `dispatch_summary(model)`. Actual HIP runtime errors are **never** swallowed or silently retried.
- **`torch.compile`:** `bf16_linear`, `BF16Linear`, and `DispatchLinear` route through `torch.library.custom_op` definitions (`rdna2_ops.py`) and support `torch.compile(..., fullgraph=True)` on both `aot_eager` and `inductor` backends. Eager-mode counters are skipped during compilation to avoid counter-driven recompilation; run an eager pass with `dispatch_summary(model)` to verify coverage before compiling. Under `torch.compile`, misaligned contiguous BF16 or unsupported buffers are checked authoritatively inside the custom op (raising `ValueError`) rather than falling back as in eager mode.

## CLI Workflows

```bash
./autoresearch.sh test                                 # Build + run all 43 unit & torch.compile tests
./autoresearch.sh train                                # Autoencoder benchmark (stock vs reg8x8 default)
./autoresearch.sh train --kernel control               # Autoencoder benchmark (stock vs 4x4 control)
./autoresearch.sh confirm reg8x8 --start-perm 0        # 3-backend 45-update confirmation (stock/control/reg8x8)
./autoresearch.sh gated reg8x8 --validate-only         # Milestone 4 5-case SwiGLU + checkpoint + fallback check
./autoresearch.sh transformer --start-perm 0           # 6-layer Llama Transformer LM (eager + inductor + T=125 pad)
```

See [PLAN.md](PLAN.md), [autoresearch.md](autoresearch.md), and [handoff.md](handoff.md) for full experimental methodology, per-regime evidence, and provenance.
