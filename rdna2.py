"""RX 6700S BF16 inference and tiled training adapters. See linear.hip."""

from collections import Counter
import ctypes as ct
from functools import cache
from pathlib import Path

import torch
import torch.nn.functional as F


BF16_KERNELS = {
    "control": "linear.so",
    "reg8x8": "linear_reg8x8.so",
}


@cache
def _load(device, symbol="bf16_linear", library_name="linear.so"):
    gpu = torch.cuda.get_device_properties(device)
    if "6700S" not in gpu.name or gpu.gcnArchName.split(":")[0] != "gfx1030":
        raise ValueError("requires RX 6700S and the gfx1030 ROCm compatibility target")
    lib_path = Path(__file__).with_name(library_name)
    if not lib_path.exists():
        raise FileNotFoundError(f"missing compiled HIP library: {lib_path}")
    lib = ct.CDLL(str(lib_path))
    fn = getattr(lib, symbol)
    pointers, dims = {
        "bf16_linear": (3, 4),
        "bf16_train_forward": (4, 3), "bf16_backward": (5, 3),
        "fp16_linear": (4, 3), "fp16_backward": (5, 3),
    }[symbol]
    fn.argtypes = [ct.c_void_p] * pointers + [ct.c_int] * dims + [ct.c_void_p]
    fn.restype = ct.c_int
    return fn


VARIANTS = {"wave1": 1, "wave2": 2, "wave4": 4, "tile32": 32, "tile64": 64}


def select_kernel(m, n, k):
    """Shape heuristic from the RX 6700S sweeps, not a universal optimum."""
    if m == 1:
        return "wave1"
    if n % 64 == 0 and k % 32 == 0 and m >= 128:
        if m >= 256 and m % 64 == 0:
            return "tile64"
        if m % 32 == 0:
            return "tile32"
    if n % 4 == 0 and not (m == 8 and n >= 8192):
        return "wave4"
    return "wave2" if n % 2 == 0 else "wave1"


def linear(x, weight, *, out=None, variant="auto"):
    """Forward-only X[M,K] @ W[N,K]. BF16 in/out, FP32 accumulation, no bias."""
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise ValueError("expected X[M,K] and W[N,K]")
    m, k = x.shape
    n = weight.shape[0]
    if not x.is_cuda or not torch.version.hip or x.device.index != torch.cuda.current_device():
        raise ValueError("X must be on the current ROCm device")
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        raise ValueError("forward only; use torch.inference_mode()")
    if min(m, n, k) <= 0 or m > 65535 * 8 or max(m * n, m * k, n * k) > 2**31 - 1:
        raise ValueError("invalid or oversized matrix")
    if variant == "auto":
        variant = select_kernel(m, n, k)
    if variant not in VARIANTS:
        raise ValueError(f"unknown kernel: {variant}")
    code = VARIANTS[variant]
    if code in (32, 64):
        if m % code or n % 64 or k % 32:
            raise ValueError(f"{variant} needs complete tiles of {code} x 64 x 32")
    elif n % code or (m != 1 and m % 8) or k % 8:
        raise ValueError(f"{variant} needs M=1 or multiple of 8, N divisible by {code}, K multiple of 8")
    for t in (x, weight) if out is None else (x, weight, out):
        if (t.dtype != torch.bfloat16 or t.device != x.device or
                not t.is_contiguous() or t.is_neg()):
            raise ValueError("expected contiguous BF16 tensors on one GPU")
    if (x.data_ptr() | weight.data_ptr()) % 16:
        raise ValueError("input addresses must be 16-byte aligned")
    if out is None:
        out = x.new_empty((m, n))
    else:
        if out.shape != (m, n) or out.requires_grad:
            raise ValueError("expected a writable inference output [M,N]")
        for t in (x, weight):
            if (out.data_ptr() < t.data_ptr() + t.nbytes and
                    t.data_ptr() < out.data_ptr() + out.nbytes):
                raise ValueError("output overlaps an input")
        torch.autograd.graph.increment_version(out)
    stream = torch.cuda.current_stream().cuda_stream
    launch = _load(x.device.index)
    status = launch(x.data_ptr(), weight.data_ptr(), out.data_ptr(), m, n, k, code, stream)
    if status:
        raise RuntimeError(f"HIP launch failed with status {status}")
    return out


_TRAIN_SYMBOLS = {
    torch.bfloat16: ("bf16_train_forward", "bf16_backward"),
    torch.float16: ("fp16_linear", "fp16_backward"),
}


def _train_mm(x, weight, bias=None, *, library_name="linear.so"):
    """Launch A @ B.T on PyTorch's current stream."""
    m, k = x.shape
    n = weight.size(0)
    x, weight = x.contiguous(), weight.contiguous()
    if (x.data_ptr() | weight.data_ptr()) % 16:
        raise ValueError("matrix addresses must be 16-byte aligned")
    out = x.new_empty((m, n))
    launch = _load(x.device.index, _TRAIN_SYMBOLS[x.dtype][0], library_name)
    status = launch(x.data_ptr(), weight.data_ptr(), None if bias is None else bias.data_ptr(),
                    out.data_ptr(), m, n, k, torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"{x.dtype} HIP launch failed with status {status}")
    return out


def _direct_grads(x, weight, dy, need_x, need_w, *, library_name="linear.so"):
    dx = torch.empty_like(x) if need_x else None
    dw = torch.empty_like(weight) if need_w else None
    launch = _load(x.device.index, _TRAIN_SYMBOLS[x.dtype][1], library_name)
    status = launch(x.data_ptr(), weight.data_ptr(), dy.data_ptr(),
                    dx.data_ptr() if need_x else None, dw.data_ptr() if need_w else None,
                    x.size(0), weight.size(0), x.size(1), torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"{x.dtype} backward HIP launch failed with status {status}")
    return dx, dw


class _TiledLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, backward_impl, library_name):
        ctx.backward_impl = backward_impl
        ctx.library_name = library_name
        ctx.save_for_backward(x, weight)
        return _train_mm(x, weight, bias, library_name=library_name)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        need_x, need_w, need_b, _, _ = ctx.needs_input_grad
        dy = dy.resolve_neg().contiguous()
        if dy.data_ptr() % 16:
            dy = dy.clone()
        if ctx.backward_impl == "direct":
            dx, dw = _direct_grads(x, weight, dy, need_x, need_w, library_name=ctx.library_name)
        else:
            # Regression control: _train_mm materializes these transpose views.
            dx = _train_mm(dy, weight.T, library_name=ctx.library_name) if need_x else None
            dw = _train_mm(dy.T, x.T, library_name=ctx.library_name) if need_w else None
        db = dy.sum(dim=0, dtype=torch.float32).to(dy.dtype) if need_b else None
        return dx, dw, db, None, None


@cache
def _device_supported(device_index):
    if not torch.version.hip or not torch.cuda.is_available():
        return False
    gpu = torch.cuda.get_device_properties(device_index)
    return "6700S" in gpu.name and gpu.gcnArchName.split(":")[0] == "gfx1030"


def _training_unsupported_reason(x, weight, bias, dtype):
    """Return a short reason string if operands violate the tiled training contract."""
    if not torch.version.hip or not x.is_cuda or x.device.index != torch.cuda.current_device():
        return "unsupported_device"
    if not _device_supported(x.device.index):
        return "unsupported_device"
    if x.ndim != 2 or weight.ndim != 2 or x.size(1) != weight.size(1):
        return "unsupported_shape"
    m, k = x.shape
    n = weight.size(0)
    if bias is not None and bias.shape != (n,):
        return "unsupported_shape"
    if min(m, n, k) <= 0 or m % 64 or n % 64 or k % 64:
        return "unaligned_tile_dim"
    if max(m, n, k) > 65535 * 64 or max(m * n, m * k, n * k) > 2**31 - 1:
        return "oversized_matrix"
    autocast_on = torch.is_autocast_enabled("cuda")
    if autocast_on and torch.get_autocast_dtype("cuda") != dtype:
        return "unsupported_autocast_dtype"
    amp = autocast_on and torch.get_autocast_dtype("cuda") == dtype
    for t in (x, weight, bias):
        if t is None:
            continue
        if t.layout != torch.strided or t.device != x.device or t.is_neg():
            return "unsupported_layout"
        if t.dtype != dtype and not (amp and t.dtype == torch.float32):
            return "unsupported_dtype"
    for t in (x, weight):
        if t.dtype == dtype and t.is_contiguous() and t.data_ptr() % 16:
            return "misaligned_buffer"
    return None


def _training_linear(x, weight, bias, backward_impl, dtype, library_name="linear.so"):
    if backward_impl not in ("copy", "direct"):
        raise ValueError("backward_impl must be 'copy' or 'direct'")
    reason = _training_unsupported_reason(x, weight, bias, dtype)
    if reason is not None:
        raise ValueError(f"unsupported {dtype} training operands: {reason}")
    # Cast outside the Function so autograd restores FP32 master gradients in AMP.
    b = None if bias is None else bias.to(dtype).contiguous()
    return _TiledLinear.apply(
        x.to(dtype).contiguous(), weight.to(dtype).contiguous(), b, backward_impl, library_name
    )


def bf16_linear(x, weight, bias=None, *, backward_impl="direct", kernel="control"):
    """BF16 linear with first-order gradients. M, N and K must be multiples of 64.

    kernel selects the compiled HIP library: 'control' (4x4 default) or 'reg8x8' (opt-in 8x8).
    """
    if kernel not in BF16_KERNELS:
        raise ValueError(f"unknown BF16 kernel: {kernel!r}; expected one of {sorted(BF16_KERNELS)}")
    return _training_linear(x, weight, bias, backward_impl, torch.bfloat16, BF16_KERNELS[kernel])


class BF16Linear(torch.nn.Linear):
    """Train under BF16 autocast with standard nn.Linear parameters."""

    def __init__(self, *args, backward_impl="direct", kernel="control", **kwargs):
        super().__init__(*args, **kwargs)
        if kernel not in BF16_KERNELS:
            raise ValueError(f"unknown BF16 kernel: {kernel!r}; expected one of {sorted(BF16_KERNELS)}")
        self.backward_impl = backward_impl
        self.kernel = kernel

    def forward(self, input):
        return bf16_linear(
            input, self.weight, self.bias, backward_impl=self.backward_impl, kernel=self.kernel
        )


class DispatchLinear(torch.nn.Linear):
    """Model-level BF16 dispatch policy with explicit fallback accounting.

    Keeps standard nn.Linear parameters (weight, bias) so checkpoints stay
    strictly compatible with torch.nn.Linear. Never catches HIP runtime errors;
    fallback applies only to pre-checked unsupported inputs in 'auto' mode.
    """

    def __init__(self, *args, policy="auto", kernel="control", adapter=None,
                 backward_impl="direct", **kwargs):
        super().__init__(*args, **kwargs)
        if policy not in ("stock", "strict", "auto"):
            raise ValueError("policy must be 'stock', 'strict', or 'auto'")
        if kernel not in BF16_KERNELS:
            raise ValueError(f"unknown BF16 kernel: {kernel!r}; expected one of {sorted(BF16_KERNELS)}")
        if backward_impl not in ("copy", "direct"):
            raise ValueError("backward_impl must be 'copy' or 'direct'")
        self.policy = policy
        self.kernel = kernel
        self.adapter = adapter
        self.backward_impl = backward_impl
        self.adapter_calls = 0
        self.stock_calls = 0
        self.fallback_counts = Counter()

    def reset_stats(self):
        self.adapter_calls = 0
        self.stock_calls = 0
        self.fallback_counts.clear()

    def unsupported_reason(self, x):
        return _training_unsupported_reason(x, self.weight, self.bias, torch.bfloat16)

    def forward(self, input):
        if self.policy == "stock":
            out = F.linear(input, self.weight, self.bias)
            self.stock_calls += 1
            return out
        reason = self.unsupported_reason(input)
        if reason is not None:
            if self.policy == "strict":
                raise ValueError(f"DispatchLinear strict rejection: {reason}")
            out = F.linear(input, self.weight, self.bias)
            self.fallback_counts[reason] += 1
            self.stock_calls += 1
            return out
        if self.adapter is not None:
            out = self.adapter(input, self.weight, self.bias, backward_impl=self.backward_impl)
        else:
            out = bf16_linear(
                input, self.weight, self.bias,
                backward_impl=self.backward_impl, kernel=self.kernel,
            )
        self.adapter_calls += 1
        return out


def fp16_linear(x, weight, bias=None, *, backward_impl="direct"):
    return _training_linear(x, weight, bias, backward_impl, torch.float16)


class FP16Linear(torch.nn.Linear):
    """nn.Linear-compatible parameters; use FP16 autocast or explicitly call .half()."""

    def __init__(self, *args, backward_impl="direct", **kwargs):
        super().__init__(*args, **kwargs)
        self.backward_impl = backward_impl

    def forward(self, input):
        return fp16_linear(input, self.weight, self.bias, backward_impl=self.backward_impl)
