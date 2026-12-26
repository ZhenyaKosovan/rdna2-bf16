"""Process-wide torch.library custom ops and isolated binding registry for rdna2 BF16.

This module must remain a single canonical import across the process so that
dynamically loaded candidate bindings (sweep_bf16.py, test_candidate.py) never
overwrite custom_op registrations or collide with the control libraries.
"""

from pathlib import Path
from typing import Optional

import torch

# binding_id (resolved .so path string) -> loader(device_index, symbol)
_BINDINGS: dict[str, object] = {}


def register_binding(lib_path: Path, loader) -> str:
    """Register an immutable library binding and return its unique binding ID.

    Re-registering an existing resolved path with a different loader raises
    ValueError so candidate imports cannot silently replace an active binding.
    """
    binding_id = str(lib_path.resolve())
    existing = _BINDINGS.get(binding_id)
    if existing is not None and existing is not loader:
        raise ValueError(f"rdna2 BF16 binding already registered for {binding_id!r}")
    _BINDINGS[binding_id] = loader
    return binding_id


def unregister_binding(binding_id: str) -> None:
    """Remove a previously registered binding (for temporary candidate cleanup)."""
    _BINDINGS.pop(binding_id, None)


def _resolve(binding: str, device_index: int, symbol: str):
    if binding not in _BINDINGS:
        raise RuntimeError(f"unregistered rdna2 BF16 binding: {binding!r}")
    return _BINDINGS[binding](device_index, symbol)


def _validate_op_operands(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    dy: Optional[torch.Tensor],
    backward_impl: str,
) -> tuple[int, int, int]:
    if backward_impl not in ("direct", "copy"):
        raise ValueError(f"backward_impl must be 'copy' or 'direct', got {backward_impl!r}")
    if not torch.version.hip or not x.is_cuda:
        raise ValueError("rdna2_bf16 ops require CUDA/ROCm tensors")
    if x.device.index != torch.cuda.current_device():
        raise ValueError(
            f"tensor device cuda:{x.device.index} does not match current device cuda:{torch.cuda.current_device()}"
        )
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise ValueError(f"expected 2D X[M,K] and W[N,K], got {tuple(x.shape)} and {tuple(weight.shape)}")
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(weight.shape[0])
    if bias is not None and (bias.ndim != 1 or int(bias.shape[0]) != n):
        raise ValueError(f"expected 1D bias[{n}], got {tuple(bias.shape)}")
    if dy is not None and (dy.ndim != 2 or int(dy.shape[0]) != m or int(dy.shape[1]) != n):
        raise ValueError(f"expected 2D dY[{m},{n}], got {tuple(dy.shape)}")
    if min(m, n, k) <= 0 or m % 64 or n % 64 or k % 64:
        raise ValueError(f"M={m}, N={n}, K={k} must be positive multiples of 64")
    if max(m, n, k) > 65535 * 64 or max(m * n, m * k, n * k) > 2**31 - 1:
        raise ValueError(f"oversized matrix dimensions: {(m, n, k)}")
    for name, t in (("x", x), ("weight", weight), ("bias", bias), ("dy", dy)):
        if t is None:
            continue
        if t.dtype != torch.bfloat16:
            raise ValueError(f"{name} must be torch.bfloat16, got {t.dtype}")
        if t.device != x.device or t.layout != torch.strided:
            raise ValueError(f"{name} must be a strided tensor on {x.device}")
        if name != "dy" and t.is_neg():
            raise ValueError(f"{name}: lazy negation is not supported in BF16 HIP kernel")
    return m, n, k


def _launch_forward(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor],
                    binding: str, backward_impl: str) -> torch.Tensor:
    m, n, k = _validate_op_operands(x, weight, bias, None, backward_impl)
    x = x.contiguous()
    weight = weight.contiguous()
    if (x.data_ptr() | weight.data_ptr()) % 16:
        raise ValueError("matrix addresses must be 16-byte aligned")
    bias_ptr = None
    if bias is not None:
        bias = bias.contiguous()
        if bias.data_ptr() % 16:
            bias = bias.clone()
        bias_ptr = bias.data_ptr()
    out = x.new_empty((m, n), dtype=torch.bfloat16)
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream(x.device).cuda_stream
        launch = _resolve(binding, x.device.index, "bf16_train_forward")
        status = launch(
            x.data_ptr(), weight.data_ptr(), bias_ptr,
            out.data_ptr(), m, n, k, stream,
        )
    if status:
        raise RuntimeError(f"torch.bfloat16 HIP launch failed with status {status}")
    return out


@torch.library.custom_op("rdna2_bf16::forward", mutates_args=(), device_types="cuda")
def bf16_forward_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    binding: str,
    backward_impl: str,
) -> torch.Tensor:
    return _launch_forward(x, weight, bias, binding, backward_impl)


@bf16_forward_op.register_fake
def _bf16_forward_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    binding: str,
    backward_impl: str,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16)


@torch.library.custom_op("rdna2_bf16::backward", mutates_args=(), device_types="cuda")
def bf16_backward_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    dy: torch.Tensor,
    need_x: bool,
    need_w: bool,
    binding: str,
    backward_impl: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n, k = _validate_op_operands(x, weight, None, dy, backward_impl)
    x = x.contiguous()
    weight = weight.contiguous()
    dy = dy.resolve_neg().contiguous()
    if dy.data_ptr() % 16:
        dy = dy.clone()
    if (x.data_ptr() | weight.data_ptr() | dy.data_ptr()) % 16:
        raise ValueError("matrix addresses must be 16-byte aligned")
    if backward_impl == "direct":
        dx = torch.empty_like(x) if need_x else x.new_empty((0,))
        dw = torch.empty_like(weight) if need_w else weight.new_empty((0,))
        with torch.cuda.device(x.device):
            stream = torch.cuda.current_stream(x.device).cuda_stream
            launch = _resolve(binding, x.device.index, "bf16_backward")
            status = launch(
                x.data_ptr(), weight.data_ptr(), dy.data_ptr(),
                dx.data_ptr() if need_x else None,
                dw.data_ptr() if need_w else None,
                m, n, k, stream,
            )
        if status:
            raise RuntimeError(f"torch.bfloat16 backward HIP launch failed with status {status}")
        return dx, dw
    dx = _launch_forward(dy, weight.T, None, binding, "copy") if need_x else x.new_empty((0,))
    dw = _launch_forward(dy.T, x.T, None, binding, "copy") if need_w else weight.new_empty((0,))
    return dx, dw


@bf16_backward_op.register_fake
def _bf16_backward_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    dy: torch.Tensor,
    need_x: bool,
    need_w: bool,
    binding: str,
    backward_impl: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    dx = x.new_empty(x.shape) if need_x else x.new_empty((0,))
    dw = weight.new_empty(weight.shape) if need_w else weight.new_empty((0,))
    return dx, dw


def _bf16_setup_context(ctx, inputs, output):
    x, weight, _bias, binding, backward_impl = inputs
    ctx.save_for_backward(x, weight)
    ctx.binding = binding
    ctx.backward_impl = backward_impl


def _bf16_backward_autograd(ctx, dy):
    x, weight = ctx.saved_tensors
    need_x, need_w, need_b, _, _ = ctx.needs_input_grad
    if need_x or need_w:
        dx_t, dw_t = bf16_backward_op(x, weight, dy, need_x, need_w, ctx.binding, ctx.backward_impl)
        dx = dx_t if need_x else None
        dw = dw_t if need_w else None
    else:
        dx = None
        dw = None
    db = dy.sum(dim=0, dtype=torch.float32).to(dy.dtype) if need_b else None
    return dx, dw, db, None, None


bf16_forward_op.register_autograd(_bf16_backward_autograd, setup_context=_bf16_setup_context)
