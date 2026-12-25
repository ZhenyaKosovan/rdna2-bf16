# rdna2-bf16: Opt-In BF16 Training Kernels for Radeon RX 6700S (RDNA 2)

Opt-in HIP BF16 linear kernels for PyTorch training on the AMD Radeon RX 6700S (physical `gfx1032`, 8 GB VRAM, local ROCm compatibility target `gfx1030`).

RDNA 2 has no native BF16 dot-product instruction. These kernels store operands in BF16, widen in registers, accumulate in FP32, and round outputs once, while keeping master parameters, gradients, loss, and AdamW moments in FP32. Direct backward reads contiguous forward matrices and interleaves reduction rows on-chip with no materialized transpose copies.

## Measured Performance

On an RX 6700S (`gfx1030` ROCm compatibility target, `quiet` profile):
- **4×4 default (`control`, AC, 45 updates):** **6.39×** full-step speedup vs stock PyTorch BF16 on the 1024 → 2048 → 1024 SiLU autoencoder (140.78 → 22.03 ms, 24/24 paired wins).
- **8×8 opt-in (`reg8x8`, battery validation):** **6.27×** full-step speedup vs stock on the autoencoder (−11.57% vs 4×4 control), **6.24–6.56×** vs stock on the primary residual SwiGLU block (−11.46% to −12.01% vs 4×4, 22/22 clock-matched wins), and **5.06–5.12×** vs stock on the held-out 768×768×2304 SwiGLU block (−9.85% to −10.28% vs 4×4, 18/18 clock-matched wins), with exact tensor equality to the 4×4 control on all tested shapes and training states.

> AC 3-process confirmation is the remaining gate before changing the default from `"control"` to `"reg8x8"`. Do not extrapolate synthetic benchmarks directly to full language-model throughput without end-to-end model testing.

## Requirements & Build

Requires ROCm (`hipcc`, `/opt/rocm`), PyTorch with HIP, and `uv`. `./autoresearch.sh` sets process-local `HIP_VISIBLE_DEVICES=0 HSA_OVERRIDE_GFX_VERSION=10.3.0` and builds both `linear.so` (4×4 `control`) and `linear_reg8x8.so` (8×8 `reg8x8`) automatically from `linear.hip`.

```bash
./autoresearch.sh test                 # Build both libraries and run all 31 unit tests
./autoresearch.sh test-candidate reg8x8  # Isolated build, ISA resource check & 42 exact checks
```

## Python API & One-Line Rollback

No global PyTorch dispatch patches are applied. All modules keep standard `nn.Linear` `weight`/`bias` parameter names (`strict=True` checkpoint compatible with `torch.nn.Linear`). Standalone Python processes must set the same ROCm environment as `./autoresearch.sh` (`HIP_VISIBLE_DEVICES=0 HSA_OVERRIDE_GFX_VERSION=10.3.0`).

```python
import torch
from rdna2 import BF16Linear, DispatchLinear, bf16_linear, dispatch_summary, replace_linear

# Configure kernel and dispatch policy in one place:
BF16_KERNEL = "reg8x8"   # "control" (4x4 default) or "reg8x8" (validated opt-in)
BF16_POLICY = "auto"     # "auto" (HIP + stock fallback), "strict" (raise), or "stock"

# Convert any existing PyTorch model in-place (preserves tied weights, hooks & optimizer refs):
# replace_linear(model, kernel=BF16_KERNEL, policy=BF16_POLICY, tail_mode="pad", skip_names=("lm_head",))
# print(dispatch_summary(model))

# Or construct individual layers (supports 2D [M, K] and N-D [B, T, K] inputs + torch.compile):
layer = DispatchLinear(1024, 2048, bias=False, policy=BF16_POLICY, kernel=BF16_KERNEL, device="cuda")

x = torch.randn(4, 256, 1024, device="cuda")  # 3D [B, T, K] with M_flat = 1024
with torch.autocast("cuda", dtype=torch.bfloat16):
    y = layer(x)

# Functional API:
# y = bf16_linear(x, weight, bias, kernel="reg8x8")
```

**One-line rollback:**
- Set `BF16_KERNEL = "control"` to revert from 8×8 to 4×4.
- Set `BF16_POLICY = "stock"` to revert completely to stock PyTorch BF16.
Neither requires recompilation, checkpoint conversion, or optimizer changes.

## Supported Shapes, Padding & Fallback Contract

- **Supported training shapes:** Strided tensors `X[..., K]` (`ndim >= 2`) on the current RX 6700S ROCm device with positive flattened `M = prod(X.shape[:-1])`, `N`, `K` divisible by 64, 16-byte aligned buffers, BF16 inputs (or FP32 under `torch.autocast("cuda", dtype=torch.bfloat16)`), and first-order gradients (higher-order gradients are unsupported).
- **Irregular `M` (`tail_mode="pad"`):** Opt-in zero-padding along flattened `M` to the next multiple of 64 (default `tail_mode="fallback"` keeps full stock fallback for `M % 64 != 0`). Measured 2.86–6.60× faster than stock across `M = 65..1023` with ≤0.0034% `dW` relative L2 difference vs stock BF16.
- **Fallback (`DispatchLinear`, `policy="auto"`):** pre-checks every requirement before dispatch and routes unsupported inputs (e.g., `N % 64 != 0`, 1D tensors, misaligned buffers, or FP16 autocast) to `torch.nn.functional.linear`, counting every fallback by reason in `dispatch_summary(model)`. Actual HIP runtime errors are **never** swallowed or silently retried.
- **`torch.compile`:** `bf16_linear`, `BF16Linear`, and `DispatchLinear` use process-wide `torch.library.custom_op` definitions (`rdna2_ops.py`) and support `torch.compile(..., fullgraph=True)` on both `aot_eager` and `inductor` backends. Eager-mode counters are skipped during compilation to avoid counter-driven recompilation; run an eager pass with `dispatch_summary(model)` to verify coverage before compiling. Under `torch.compile`, misaligned contiguous BF16 or lazy-negative inputs are checked authoritatively inside the custom op (raising `ValueError`) rather than falling back as in eager mode.

## CLI Workflows

```bash
./autoresearch.sh test                             # Full unit & ISA test suite
./autoresearch.sh train --kernel reg8x8            # Autoencoder benchmark (stock vs reg8x8)
./autoresearch.sh confirm reg8x8 --start-perm 0    # 3-backend 45-update confirmation (stock/control/reg8x8)
./autoresearch.sh gated reg8x8 --validate-only     # Milestone 4 5-case SwiGLU + checkpoint + fallback check
./autoresearch.sh gated reg8x8 --benchmark-only --cases primary_1769 heldout_1769 --steps-per-round 16
```

### AC Promotion Gate

Once plugged into AC power (`quiet` profile), run three independent confirmation processes:

```bash
out=$(mktemp -d)
./autoresearch.sh confirm reg8x8 --start-perm 0 > "$out/confirm-reg8x8-ac-1.json"
./autoresearch.sh confirm reg8x8 --start-perm 3 > "$out/confirm-reg8x8-ac-2.json"
./autoresearch.sh confirm reg8x8 --start-perm 4 > "$out/confirm-reg8x8-ac-3.json"
```

See [PLAN.md](PLAN.md), [autoresearch.md](autoresearch.md), and [handoff.md](handoff.md) for full experimental methodology and evidence.
