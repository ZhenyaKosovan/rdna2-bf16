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
    """Register an immutable library binding and return its unique binding ID."""
    binding_id = str(lib_path.resolve())
    _BINDINGS[binding_id] = loader
    return binding_id


def _resolve(binding: str, device_index: int, symbol: str):
    if binding not in _BINDINGS:
        raise RuntimeError(f"unregistered rdna2 BF16 binding: {binding!r}")
    return _BINDINGS[binding](device_index, symbol)


def _launch_forward(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor],
                    binding: str) -> torch.Tensor:
    if x.is_neg() or weight.is_neg() or (bias is not None and bias.is_neg()):
        raise ValueError("lazy negation is not supported in BF16 HIP kernel")
    m, k = x.shape
    n = weight.size(0)
    x = x.contiguous()
    weight = weight.contiguous()
    if (x.data_ptr() | weight.data_ptr()) % 16:
        raise ValueError("matrix addresses must be 16-byte aligned")
    bias_ptr = None
    if bias is not None:
        bias = bias.contiguous()
        bias_ptr = bias.data_ptr()
    out = x.new_empty((m, n))
    launch = _resolve(binding, x.device.index, "bf16_train_forward")
    status = launch(
        x.data_ptr(), weight.data_ptr(), bias_ptr,
        out.data_ptr(), m, n, k, torch.cuda.current_stream().cuda_stream,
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
    return _launch_forward(x, weight, bias, binding)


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
        launch = _resolve(binding, x.device.index, "bf16_backward")
        status = launch(
            x.data_ptr(), weight.data_ptr(), dy.data_ptr(),
            dx.data_ptr() if need_x else None,
            dw.data_ptr() if need_w else None,
            x.size(0), weight.size(0), x.size(1),
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"torch.bfloat16 backward HIP launch failed with status {status}")
        return dx, dw
    if backward_impl == "copy":
        dx = _launch_forward(dy, weight.T, None, binding) if need_x else x.new_empty((0,))
        dw = _launch_forward(dy.T, x.T, None, binding) if need_w else weight.new_empty((0,))
        return dx, dw
    raise ValueError(f"backward_impl must be 'copy' or 'direct', got {backward_impl!r}")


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
