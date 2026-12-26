"""AMD RDNA 2 (gfx103x) BF16 inference and tiled training adapters. See linear.hip."""

from collections import Counter
import ctypes as ct
from functools import cache
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

import rdna2_build
import rdna2_ops


BF16_KERNELS = {
    "control": "linear.so",
    "reg8x8": "linear_reg8x8.so",
    "m128": "linear_m128.so",
}
DEFAULT_BF16_KERNEL = "reg8x8"
_UNSET = object()

_MODULE_DIR = Path(__file__).resolve().parent
_BINDING_IDS: dict[str, str] = {}


def _binding_id(library_name: str) -> str:
    bid = _BINDING_IDS.get(library_name)
    if bid is None:
        # Resolve _load dynamically from module globals so unittest.mock.patch works
        # even when this module is loaded outside sys.modules (e.g. sweep_bf16.build).
        mod_globals = globals()
        bid = rdna2_ops.register_binding(
            _MODULE_DIR / library_name,
            lambda dev, sym, lib=library_name, g=mod_globals: g["_load"](dev, sym, lib),
        )
        _BINDING_IDS[library_name] = bid
    return bid


# Pre-register known kernel bindings outside any compiled forward path.
for _lib_name in BF16_KERNELS.values():
    _binding_id(_lib_name)


@cache
def _load(device, symbol="bf16_linear", library_name="linear.so"):
    gpu = torch.cuda.get_device_properties(device)
    arch = rdna2_build.normalize_arch(gpu.gcnArchName)
    if not rdna2_build.is_rdna2_arch(arch):
        raise ValueError(
            f"requires an RDNA 2 ROCm GPU ({', '.join(rdna2_build.SUPPORTED_RDNA2_ARCHES)}), "
            f"got {gpu.name} ({gpu.gcnArchName})"
        )
    lib_path = rdna2_build.resolve_library_path(
        library_name, arch=arch, module_dir=_MODULE_DIR
    )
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
    if bias is not None:
        bias = bias.contiguous()
        if bias.data_ptr() % 16:
            bias = bias.clone()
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
    return rdna2_build.is_rdna2_arch(gpu.gcnArchName)


_SUPPORTED_DEVICES = frozenset(
    i for i in range(torch.cuda.device_count()) if _device_supported(i)
) if (torch.version.hip and torch.cuda.is_available()) else frozenset()


def _training_unsupported_reason(
    x, weight, bias, dtype, *, allow_nd=False, allow_unaligned_m=False, allow_unaligned_nk=False
):
    """Return a short reason string if operands violate the tiled training contract."""
    if not torch.version.hip or not x.is_cuda:
        return "unsupported_device"
    compiling = torch.compiler.is_compiling()
    dev_idx = x.device.index
    if compiling:
        if dev_idx not in _SUPPORTED_DEVICES:
            return "unsupported_device"
    else:
        if dev_idx != torch.cuda.current_device() or not _device_supported(dev_idx):
            return "unsupported_device"
    if (x.ndim < 2 if allow_nd else x.ndim != 2) or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
        return "unsupported_shape"
    k = x.shape[-1]
    n = weight.shape[0]
    if bias is not None and bias.shape != (n,):
        return "unsupported_shape"
    if any(d <= 0 for d in x.shape) or n <= 0 or k <= 0:
        return "unsupported_shape"
    m = math.prod(x.shape[:-1])
    if (not allow_unaligned_m and m % 64) or (not allow_unaligned_nk and (n % 64 or k % 64)):
        return "unaligned_tile_dim"
    m_check = ((m + 63) // 64) * 64 if allow_unaligned_m else m
    n_check = ((n + 63) // 64) * 64 if allow_unaligned_nk else n
    k_check = ((k + 63) // 64) * 64 if allow_unaligned_nk else k
    if max(m_check, n_check, k_check) > 65535 * 64 or max(m_check * n_check, m_check * k_check, n_check * k_check) > 2**31 - 1:
        return "oversized_matrix"
    autocast_on = torch.is_autocast_enabled("cuda")
    if autocast_on and torch.get_autocast_dtype("cuda") != dtype:
        return "unsupported_autocast_dtype"
    amp = autocast_on and torch.get_autocast_dtype("cuda") == dtype
    for t in (x, weight, bias):
        if t is None:
            continue
        if t.layout != torch.strided or t.device != x.device:
            return "unsupported_layout"
        if not compiling and t.is_neg():
            return "unsupported_layout"
        if t.dtype != dtype and not (amp and t.dtype == torch.float32):
            return "unsupported_dtype"
    if not compiling:
        for t in (x, weight):
            if t.dtype == dtype and t.is_contiguous() and t.data_ptr() % 16:
                return "misaligned_buffer"
    return None


def _prepare_bf16_2d(x, weight, bias, dtype):
    """Cast outside the custom autograd boundary and flatten N-D inputs to [M, K]."""
    lead_shape = x.shape[:-1]
    m_flat = math.prod(lead_shape)
    k = x.shape[-1]
    if x.dtype != dtype:
        x_ready = x.to(dtype=dtype, memory_format=torch.contiguous_format).contiguous()
    else:
        x_ready = x.contiguous()
    x2 = x_ready if x_ready.ndim == 2 else x_ready.reshape(m_flat, k)
    w2 = weight.to(dtype=dtype, memory_format=torch.contiguous_format).contiguous() if weight.dtype != dtype else weight.contiguous()
    b2 = None if bias is None else (bias.to(dtype).contiguous() if bias.dtype != dtype else bias.contiguous())
    return x2, w2, b2, lead_shape


def _training_linear(x, weight, bias, backward_impl, dtype, library_name="linear.so", *, allow_nd=False):
    if backward_impl not in ("copy", "direct"):
        raise ValueError("backward_impl must be 'copy' or 'direct'")
    reason = _training_unsupported_reason(x, weight, bias, dtype, allow_nd=allow_nd)
    if reason is not None:
        raise ValueError(f"unsupported {dtype} training operands: {reason}")
    # Cast and flatten outside the op so autograd restores FP32 master gradients and N-D shapes.
    x2, w2, b2, lead_shape = _prepare_bf16_2d(x, weight, bias, dtype)
    if dtype == torch.bfloat16:
        y2 = rdna2_ops.bf16_forward_op(x2, w2, b2, _BINDING_IDS[library_name], backward_impl)
    else:
        y2 = _TiledLinear.apply(x2, w2, b2, backward_impl, library_name)
    return y2 if len(lead_shape) == 1 else y2.reshape(*lead_shape, weight.shape[0])


def bf16_linear(x, weight, bias=None, *, backward_impl="direct", kernel=None):
    """BF16 linear with first-order gradients.

    Accepts X[..., K] (ndim >= 2) with flattened M = prod(X.shape[:-1]), N, and K
    positive multiples of 64. Defaults to DEFAULT_BF16_KERNEL ('reg8x8'); pass
    kernel='control' for the 4x4 baseline.
    """
    if kernel is None:
        kernel = DEFAULT_BF16_KERNEL
    if kernel not in BF16_KERNELS:
        raise ValueError(f"unknown BF16 kernel: {kernel!r}; expected one of {sorted(BF16_KERNELS)}")
    return _training_linear(
        x, weight, bias, backward_impl, torch.bfloat16, BF16_KERNELS[kernel], allow_nd=True
    )


class BF16Linear(torch.nn.Linear):
    """Train under BF16 autocast with standard nn.Linear parameters."""

    def __init__(self, *args, backward_impl="direct", kernel=None, **kwargs):
        super().__init__(*args, **kwargs)
        if kernel is None:
            kernel = DEFAULT_BF16_KERNEL
        if kernel not in BF16_KERNELS:
            raise ValueError(f"unknown BF16 kernel: {kernel!r}; expected one of {sorted(BF16_KERNELS)}")
        self.backward_impl = backward_impl
        self.kernel = kernel

    def forward(self, input):
        return bf16_linear(
            input, self.weight, self.bias, backward_impl=self.backward_impl, kernel=self.kernel
        )


def _init_dispatch_attrs(module, *, policy="auto", kernel=None, adapter=None,
                         backward_impl="direct", tail_mode="fallback"):
    if kernel is None:
        kernel = DEFAULT_BF16_KERNEL
    if policy not in ("stock", "strict", "auto"):
        raise ValueError("policy must be 'stock', 'strict', or 'auto'")
    if kernel not in BF16_KERNELS:
        raise ValueError(f"unknown BF16 kernel: {kernel!r}; expected one of {sorted(BF16_KERNELS)}")
    if backward_impl not in ("copy", "direct"):
        raise ValueError("backward_impl must be 'copy' or 'direct'")
    if tail_mode not in ("fallback", "pad", "pad_all"):
        raise ValueError("tail_mode must be 'fallback', 'pad', or 'pad_all'")
    module.policy = policy
    module.kernel = kernel
    module.adapter = adapter
    module.backward_impl = backward_impl
    module.tail_mode = tail_mode
    module.adapter_calls = 0
    module.padded_calls = 0
    module.padded_rows = 0
    module.padded_cols = 0
    module.padded_k = 0
    module.stock_calls = 0
    module.intentional_stock_calls = 0
    module.fallback_counts = Counter()


class DispatchLinear(torch.nn.Linear):
    """Model-level BF16 dispatch policy with explicit fallback accounting.

    Keeps standard nn.Linear parameters (weight, bias) so checkpoints stay
    strictly compatible with torch.nn.Linear. Never catches HIP runtime errors;
    fallback applies only to pre-checked unsupported inputs in 'auto' mode.
    When tail_mode='pad', inputs whose only incompatibility is M % 64 != 0 are
    zero-padded along flattened M to the next multiple of 64 and sliced back.
    When tail_mode='pad_all', unaligned M, N, and/or K dimensions are all
    zero-padded in BF16 to multiples of 64 and outputs sliced back.
    """

    def __init__(self, *args, policy="auto", kernel=None, adapter=None,
                 backward_impl="direct", tail_mode="fallback", **kwargs):
        super().__init__(*args, **kwargs)
        _init_dispatch_attrs(
            self, policy=policy, kernel=kernel, adapter=adapter,
            backward_impl=backward_impl, tail_mode=tail_mode,
        )

    def reset_stats(self):
        self.adapter_calls = 0
        self.padded_calls = 0
        self.padded_rows = 0
        self.padded_cols = 0
        self.padded_k = 0
        self.stock_calls = 0
        self.intentional_stock_calls = 0
        self.fallback_counts.clear()

    def unsupported_reason(self, x):
        return _training_unsupported_reason(
            x, self.weight, self.bias, torch.bfloat16, allow_nd=True
        )

    def _call_adapter(self, x, weight=None, bias=_UNSET):
        w = self.weight if weight is None else weight
        b = self.bias if bias is _UNSET else bias
        if self.adapter is not None:
            return self.adapter(x, w, b, backward_impl=self.backward_impl)
        return bf16_linear(
            x, w, b,
            backward_impl=self.backward_impl, kernel=self.kernel,
        )

    def forward(self, input):
        compiling = torch.compiler.is_compiling()
        if self.policy == "stock":
            out = F.linear(input, self.weight, self.bias)
            if not compiling:
                self.stock_calls += 1
                self.intentional_stock_calls += 1
            return out
        reason = self.unsupported_reason(input)
        if reason == "unaligned_tile_dim" and self.tail_mode in ("pad", "pad_all"):
            allow_nk = self.tail_mode == "pad_all"
            pad_reason = _training_unsupported_reason(
                input, self.weight, self.bias, torch.bfloat16,
                allow_nd=True, allow_unaligned_m=True, allow_unaligned_nk=allow_nk,
            )
            if pad_reason is None:
                lead_shape = input.shape[:-1]
                m_flat = math.prod(lead_shape)
                k = input.shape[-1]
                n = self.weight.shape[0]
                m_pad = ((m_flat + 63) // 64) * 64
                n_pad = ((n + 63) // 64) * 64 if allow_nk else n
                k_pad = ((k + 63) // 64) * 64 if allow_nk else k
                pad_m = m_pad - m_flat
                pad_n = n_pad - n
                pad_k = k_pad - k
                # Cast to BF16 before padding so F.pad moves 2B/elem (autograd restores FP32 grads).
                x2 = input.reshape(m_flat, k)
                if pad_m or pad_k:
                    x_bf16 = x2.to(torch.bfloat16) if x2.dtype != torch.bfloat16 else x2
                    x_call = F.pad(x_bf16, (0, pad_k, 0, pad_m))
                else:
                    x_call = x2
                if pad_n or pad_k:
                    w_bf16 = self.weight.to(torch.bfloat16) if self.weight.dtype != torch.bfloat16 else self.weight
                    w_call = F.pad(w_bf16, (0, pad_k, 0, pad_n))
                else:
                    w_call = self.weight
                if self.bias is not None and pad_n:
                    b_bf16 = self.bias.to(torch.bfloat16) if self.bias.dtype != torch.bfloat16 else self.bias
                    b_call = F.pad(b_bf16, (0, pad_n))
                else:
                    b_call = self.bias
                y_pad = self._call_adapter(x_call, weight=w_call, bias=b_call)
                y_slice = y_pad[:m_flat, :n] if (pad_m or pad_n) else y_pad
                out = y_slice.reshape(*lead_shape, n)
                if not compiling:
                    self.adapter_calls += 1
                    self.padded_calls += 1
                    self.padded_rows += int(pad_m)
                    self.padded_cols += int(pad_n)
                    self.padded_k += int(pad_k)
                return out
            reason = pad_reason
        if reason is not None:
            if self.policy == "strict":
                raise ValueError(f"DispatchLinear strict rejection: {reason}")
            out = F.linear(input, self.weight, self.bias)
            if not compiling:
                self.fallback_counts[reason] += 1
                self.stock_calls += 1
            return out
        out = self._call_adapter(input)
        if not compiling:
            self.adapter_calls += 1
        return out


_DISPATCH_ATTRS = frozenset({
    "policy", "kernel", "adapter", "backward_impl", "tail_mode",
    "adapter_calls", "padded_calls", "padded_rows", "padded_cols", "padded_k",
    "stock_calls", "intentional_stock_calls", "fallback_counts",
})


def _collect_module_paths(root):
    """Duplicate-aware DAG traversal mapping id(mod) -> (mod, [qualified_paths]).

    Preserves legitimate shared-module aliases while guarding against cycles.
    """
    entries = {}
    active = set()

    def visit(mod, path):
        mid = id(mod)
        if mid in active:
            return
        if mid not in entries:
            entries[mid] = [mod, []]
        entries[mid][1].append(path)
        active.add(mid)
        try:
            for name, child in mod._modules.items():
                if child is None:
                    continue
                child_path = f"{path}.{name}" if path else name
                visit(child, child_path)
        finally:
            active.remove(mid)

    visit(root, "")
    return entries


def _is_plain_linear(mod):
    """True only for exact torch.nn.Linear safe to promote in-place without collisions."""
    if type(mod) is not torch.nn.Linear:
        return False
    if "forward" in mod.__dict__:
        return False
    if "weight_g" in mod._parameters or "weight_v" in mod._parameters:
        return False
    existing = (
        set(mod.__dict__.keys())
        | set(mod._parameters.keys())
        | set(mod._buffers.keys())
        | set(mod._modules.keys())
    )
    if existing & _DISPATCH_ATTRS:
        return False
    return True


def replace_linear(model, *, kernel=None, policy="auto", backward_impl="direct",
                   tail_mode="fallback", skip_names=()):
    """Promote exact torch.nn.Linear modules in-place to DispatchLinear.

    Preserves Parameter object identity (including tied weights and existing
    optimizer references), module identity, hooks, training mode, and
    state_dict keys. Skips subclasses (LoRA, quantized, LazyLinear, existing
    BF16Linear/DispatchLinear), modules with custom instance forward methods,
    weight-normed linears, modules with conflicting attribute/child names, and
    any module matching skip_names (including all aliases of a shared skipped
    instance). Idempotent; returns model.
    """
    if isinstance(skip_names, (str, bytes)):
        raise TypeError("skip_names must be an iterable of qualified names, not a bare string")
    if kernel is None:
        kernel = DEFAULT_BF16_KERNEL
    if policy not in ("stock", "strict", "auto"):
        raise ValueError("policy must be 'stock', 'strict', or 'auto'")
    if kernel not in BF16_KERNELS:
        raise ValueError(f"unknown BF16 kernel: {kernel!r}; expected one of {sorted(BF16_KERNELS)}")
    if backward_impl not in ("copy", "direct"):
        raise ValueError("backward_impl must be 'copy' or 'direct'")
    if tail_mode not in ("fallback", "pad", "pad_all"):
        raise ValueError("tail_mode must be 'fallback', 'pad', or 'pad_all'")
    skip_set = set(skip_names)
    entries = _collect_module_paths(model)
    for mod, paths in entries.values():
        if not _is_plain_linear(mod):
            continue
        if any(p in skip_set for p in paths):
            continue
        mod.__class__ = DispatchLinear
        _init_dispatch_attrs(
            mod, policy=policy, kernel=kernel, adapter=None,
            backward_impl=backward_impl, tail_mode=tail_mode,
        )
    return model


def dispatch_summary(model):
    """Aggregate JSON-serializable dispatch and fallback statistics across a model."""
    entries = _collect_module_paths(model)
    total_adapter = 0
    total_padded = 0
    total_padded_rows = 0
    total_padded_cols = 0
    total_padded_k = 0
    total_stock = 0
    total_intentional = 0
    total_fallbacks = Counter()
    by_module = {}
    uncalled = []
    for mod, paths in entries.values():
        if not isinstance(mod, DispatchLinear):
            continue
        primary_name = paths[0] or "<root>"
        fb = dict(mod.fallback_counts)
        total_adapter += mod.adapter_calls
        total_padded += mod.padded_calls
        total_padded_rows += mod.padded_rows
        total_padded_cols += mod.padded_cols
        total_padded_k += mod.padded_k
        total_stock += mod.stock_calls
        total_intentional += mod.intentional_stock_calls
        total_fallbacks.update(fb)
        if mod.adapter_calls == 0 and mod.stock_calls == 0:
            uncalled.append(primary_name)
        info = {
            "kernel": mod.kernel,
            "policy": mod.policy,
            "tail_mode": mod.tail_mode,
            "adapter_calls": mod.adapter_calls,
            "padded_calls": mod.padded_calls,
            "padded_rows": mod.padded_rows,
            "padded_cols": mod.padded_cols,
            "padded_k": mod.padded_k,
            "stock_calls": mod.stock_calls,
            "intentional_stock_calls": mod.intentional_stock_calls,
            "fallback_counts": fb,
        }
        if len(paths) > 1:
            info["aliases"] = paths
        by_module[primary_name] = info
    return {
        "adapter_calls": total_adapter,
        "padded_calls": total_padded,
        "padded_rows": total_padded_rows,
        "padded_cols": total_padded_cols,
        "padded_k": total_padded_k,
        "stock_calls": total_stock,
        "intentional_stock_calls": total_intentional,
        "fallback_calls": sum(total_fallbacks.values()),
        "fallback_counts": dict(total_fallbacks),
        "uncalled_modules": uncalled,
        "by_module": by_module,
    }


def reset_dispatch_stats(model):
    """Reset call and fallback counters on every DispatchLinear in model."""
    for mod, _ in _collect_module_paths(model).values():
        if isinstance(mod, DispatchLinear):
            mod.reset_stats()


def fp16_linear(x, weight, bias=None, *, backward_impl="direct"):
    return _training_linear(x, weight, bias, backward_impl, torch.float16)


class FP16Linear(torch.nn.Linear):
    """nn.Linear-compatible parameters; use FP16 autocast or explicitly call .half()."""

    def __init__(self, *args, backward_impl="direct", **kwargs):
        super().__init__(*args, **kwargs)
        self.backward_impl = backward_impl

    def forward(self, input):
        return fp16_linear(input, self.weight, self.bias, backward_impl=self.backward_impl)
