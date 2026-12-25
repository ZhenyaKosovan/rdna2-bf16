# BF16 linear inference on the Radeon RX 6700S

`rdna2.linear(x, weight)` implements `x @ weight.T` with BF16 storage and FP32 accumulation. The kernel widens BF16 in registers and rounds the result to BF16. It needs no model repacking, full FP32 weight copy, kernel driver change, or FP16 approximation. It does not add native BF16 instructions.

## Run on this laptop

```bash
cd ~/dev/rdna2-bf16
./autoresearch.sh test                              # builds linear.so, tests all kernels
./autoresearch.sh --trials 15 > /tmp/linear.jsonl   # stock and automatic selection
./autoresearch.sh mlp > /tmp/mlp.jsonl             # synthetic SwiGLU forward pass
```

The script uses system PyTorch via offline `uv`, `hipcc`, GPU 0 and the laptop's `HSA_OVERRIDE_GFX_VERSION=10.3.0` compatibility target. Physical hardware is gfx1032. The RX 6700S was on AC in the `quiet` platform profile. No persistent power or ROCm settings were changed. The original `probe.hip` runs independently without the override.

From the project directory, after building, use the same ROCm environment as the script:

```python
import torch
import rdna2

with torch.inference_mode():
    x = torch.randn(1, 4096, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(11008, 4096, device="cuda", dtype=torch.bfloat16)
    y = rdna2.linear(x, w)  # optional out= for a reusable [1,11008] buffer
```

Use only for **bias-free, forward-only** linear layers. `x[M,K]` and `weight[N,K]` must be contiguous two-dimensional BF16 tensors on the current GPU with 16-byte aligned inputs. M must be 1 or a multiple of 8. K must be a multiple of 8. The wrapper rejects unsupported shapes. Use standard PyTorch for other cases, including training. Calls use the current PyTorch stream. Nothing replaces PyTorch operators globally.

## Results

`bench_mlp.py` times `down(silu(gate(x)) * up(x))` with random 4096 → 11008 → 4096 weights. Only the three projections change. The table pools 30 synchronized wall-clock measurements per entry across two runs, including Python dispatch, activation, allocations and synchronization. Weights and inputs are already on GPU. Times are medians, speedups are ratios of medians. These are **block timings**, not tokens per second or whole-model speedups.

| Tokens | PyTorch BF16 | PyTorch FP16 | Custom BF16 | vs BF16 | vs FP16 |
|---:|---:|---:|---:|---:|---:|
| 1 | 38.69 ms | 6.01 ms | 1.49 ms | 26.0x | 4.04x |
| 8 | 40.36 ms | 7.03 ms | 2.27 ms | 17.8x | 3.10x |
| 128 | 38.60 ms | 33.05 ms | 23.00 ms | 1.68x | 1.44x |

Relative L2 error against the FP32 block was at most 0.397% for custom BF16, similar to PyTorch BF16. Inputs and weights were rounded to BF16 before conversion to the other dtypes. See `results/mlp.jsonl` and `results/mlp-repeat.jsonl` for raw data. Both runs use the same seed. The 128-token results varied more than the small batches.

### Isolated linear projections

`benchmark.py` compares `torch.mm(x, weight.T, out=...)` and our Python wrapper with preallocated outputs. GPU events time batches of calls rotating through three weight matrices. The order of implementations is shuffled each trial. The table reports median microseconds per call over 15 trials in `results/validation.jsonl`, separate from the tuning sweeps. That file also records wall medians and trial timings. `weight_GBs` counts each weight once and is not a hardware counter.

| M | N | K | BF16 | FP16 | FP32 | Custom BF16 | Kernel | vs BF16 |
|---:|---:|---:|---:|---:|---:|---:|:---|---:|
| 1 | 4096 | 4096 | 5921 | 594 | 844 | 172 | wave1 | 34.5x |
| 8 | 4096 | 4096 | 5384 | 565 | 804 | 356 | wave4 | 15.1x |
| 32 | 4096 | 4096 | 6247 | 906 | 1167 | 802 | wave4 | 7.79x |
| 128 | 4096 | 4096 | 3983 | 1663 | 2617 | 2823 | tile32 | 1.41x |
| 512 | 4096 | 4096 | 17807 | 4782 | 8086 | 10636 | tile64 | 1.67x |
| 1 | 11008 | 4096 | 16864 | 1396 | 7214 | 432 | wave1 | 39.0x |
| 8 | 11008 | 4096 | 24166 | 3212 | 12486 | 963 | wave2 | 25.1x |
| 2048 | 2048 | 2048 | 26540 | 5886 | 10602 | 13381 | tile64 | 1.98x |

The unusually slow stock BF16 path drives the large ratios. These numbers compare against the installed PyTorch 2.15.0 / HIP 7.15.0 stack, not all ROCm versions or other tuned kernels. Stock BF16 varied by run. For example, the first 4096-square single-token baseline took 4.50 ms versus 5.92 ms in validation. Stock FP16 won the larger isolated projections. Prefer it there if the model tolerates its smaller exponent range.

The benchmark checks the first weight bank of each case against FP32. Custom relative L2 error stayed below 0.167%. `test_linear.py` checks exact integer products, boundary writes, non-default stream execution, range beyond FP16, tie-to-even rounding, automatic selection and invalid inputs. A different order of FP32 reductions can change the last BF16 bit on real inputs.

## FP16 training: stock PyTorch vs the HIP adapter

```bash
./autoresearch.sh test
./autoresearch.sh train > /tmp/train.json
./autoresearch.sh train --stock-only > /tmp/stock.json
```

`train_fp16.py` trains a 1024 → 2048 → 1024 autoencoder on one fixed batch of 1024 synthetic examples. Within each precision, all three implementations start with the same weights, batch, AdamW settings, loss and scaling. The script checks predictions and gradients against PyTorch, then times backward alone using `autograd.grad` on a retained graph. This does not update weights. It separately times complete steps including a fresh forward pass, backpropagation and AdamW. Each phase has 5 warmups and 8 interleaved rounds of 5 calls, synchronized after each round. Each model gets 45 updates. All final losses use the same stock FP32 evaluator.

| Phase, ms | Stock | Adapter with copies | Direct adapter | Time saved vs copies |
|---|---:|---:|---:|---:|
| AMP backward | 4.44 | 6.22 | 5.13 | 17.5% |
| AMP full step | 9.36 | 12.17 | 11.77 | 3.3% |
| FP16 state backward | 3.00 | 5.68 | 5.12 | 10.0% |
| FP16 state full step | 7.44 | 10.18 | 9.80 | 3.8% |

Times are medians of 24 round averages pooled from `results/train-direct.json`, `results/train-direct-2.json` and `results/train-direct-3.json`. The FP32 control took 13.96 ms per full step. The third run had higher full-step times across the board. The direct implementation beat the copy baseline in 21 of 24 paired full-step rounds for each precision. These percentages compare the medians, not averages of per-round ratios. Both AMP adapters and stock reached 0.01937 MSE, as did FP32. All three FP16-state runs reached 0.35066. The earlier, pre-optimization measurements remain in `results/train-fp16*.json`.

**Use stock FP16 AMP here.** AMP retains FP32 parameters and optimizer state with dynamic loss scaling. The separate FP16 parameter runs use unscaled gradients and AdamW epsilon 1e-4 rather than 1e-8, which rounds to zero in FP16. Both keep the MSE loss in FP32. Every FP16 AdamW second moment was zero at the end of training, consistent with underflow. The script warns about this. The lower FP16 step time did not translate into equivalent training progress.

`rdna2.FP16Linear` has the same parameter layout as `nn.Linear`. Use it under FP16 autocast or call `.half()` on the module and inputs. It calls `rdna2.fp16_linear`, not the inference-only BF16 operator. Only 2D matrices with positive M, N and K divisible by 64 are supported. The HIP tile uses native FP16 dot products, FP32 accumulation and optional bias. The largest initial relative L2 discrepancy against stock for any tested output or gradient was below 0.016%.

`backward_impl="direct"` is now the adapter default. The `dX = dY @ W` and `dW = dY.T @ X` kernels read the original contiguous matrices. Each lane loads adjacent columns from two rows and pairs those FP16 values in registers before staging them in shared memory. PyTorch reduces the bias gradient. `backward_impl="copy"` retains the old path for comparison. Both implementations accept strided tensors by making ordinary contiguous inputs when necessary. In the training JSON, `_copy` denotes the old path and `_adapter` the direct path.

A separate shape-recording PyTorch profiler pass on AMP backward counted five 2D `aten::clone` operations in the old path, totaling 16 MiB of FP16 data, and none in the direct path. See `results/train-direct-clones.json`. Parameter gradients matched exactly in that check. The peak extra memory measured by PyTorch during backward did not drop. The eliminated copy volume is not a reduction in peak VRAM use.

## Tuning decisions

- `wave1` assigns one wave of 32 lanes to one output column. Each lane loads eight adjacent BF16 values per step. Adding columns slowed single-token generation. `wave2` and `wave4` reuse activations when batching eight rows per wave.
- `tile32` and `tile64` share packed BF16 pairs in workgroup memory. Each lane computes a 4×4 output patch. For larger batches these reduced repeated global loads. There was no clear tile win at 32 tokens, so the selector keeps `wave4` there.
- `select_kernel()` is a BF16 inference heuristic, not exhaustive tuning. Only the FP16 path was tested with bias and gradients. No attention, quantized weights or complete language models were tested.

Reproduce the sweeps with the current CLI:

```bash
./autoresearch.sh --kernels  # stock only
./autoresearch.sh --cases 0 1 2 5 6 --dtypes bf16 fp16 --kernels wave1 wave2 wave4 --trials 7
./autoresearch.sh --cases 2 3 4 7 --dtypes bf16 fp16 --kernels wave4 tile32 tile64 --trials 7
```
