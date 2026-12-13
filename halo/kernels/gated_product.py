"""A dense SwiGLU MLP's gate product ``silu(gate) * up`` on one Triton launch per direction. Backward recomputes the
activation from ``gate``, so the graph holds the two projections and neither the activation nor a second copy of
``up``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Elements one program covers, a power of two as ``tl.arange`` takes.
_BLOCK = 2048
KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _gated_product_fwd_kernel(gate_ptr, up_ptr, out_ptr, count, BLOCK: tl.constexpr):
    """Rounds the activation to the tensors' dtype before the product, as the eager pair of ops does."""
    cells = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_cell = cells < count
    dtype = out_ptr.dtype.element_ty
    gate = tl.load(gate_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    activation = (gate * tl.sigmoid(gate)).to(dtype).to(tl.float32)
    tl.store(out_ptr + cells, (activation * up).to(dtype), mask=in_cell)


@triton.jit
def _gated_product_bwd_kernel(grad_ptr, gate_ptr, up_ptr, dgate_ptr, dup_ptr, count, BLOCK: tl.constexpr):
    """Autograd's chain for the eager pair, each link rounded where it rounds: the product's two gradients, then
    ``silu``'s through the activation's."""
    cells = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_cell = cells < count
    dtype = dgate_ptr.dtype.element_ty
    grad = tl.load(grad_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    sigmoid = tl.sigmoid(gate)
    activation = (gate * sigmoid).to(dtype).to(tl.float32)
    tl.store(dup_ptr + cells, (grad * activation).to(dtype), mask=in_cell)
    activation_grad = (grad * up).to(dtype).to(tl.float32)
    gate_grad = activation_grad * sigmoid * (1.0 + gate * (1.0 - sigmoid))
    tl.store(dgate_ptr + cells, gate_grad.to(dtype), mask=in_cell)


class _GatedProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        gate, up = gate.contiguous(), up.contiguous()
        out = torch.empty_like(gate)
        count = gate.numel()
        _gated_product_fwd_kernel[(triton.cdiv(count, _BLOCK),)](gate, up, out, count, BLOCK=_BLOCK)
        ctx.save_for_backward(gate, up)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        dgate, dup = torch.empty_like(gate), torch.empty_like(up)
        count = gate.numel()
        _gated_product_bwd_kernel[(triton.cdiv(count, _BLOCK),)](
            grad_out.contiguous(), gate, up, dgate, dup, count, BLOCK=_BLOCK
        )
        return dgate, dup


def runs_gated_product_kernel(gate: torch.Tensor, up: torch.Tensor) -> bool:
    """Whether ``gated_product`` takes the pair on the kernels: CUDA tensors of one shape and one kernel dtype, with
    an element to launch for."""
    return (
        gate.is_cuda
        and gate.dtype in KERNEL_DTYPES
        and up.dtype == gate.dtype
        and up.shape == gate.shape
        and up.device == gate.device
        and gate.numel() > 0
    )


def gated_product(gate: torch.Tensor, up: torch.Tensor, *, silu=torch.nn.functional.silu) -> torch.Tensor:
    """``silu(gate) * up``, rounded as the eager ops round it; on the kernels where ``runs_gated_product_kernel``,
    else use the caller's SiLU so its hooks still run."""
    if not runs_gated_product_kernel(gate, up):
        return silu(gate) * up
    return _GatedProduct.apply(gate, up)


def warm_gated_product(device: torch.device, dtype: torch.dtype) -> None:
    """Compile both kernels for ``dtype`` so no step compiles one. Rank-local; a no-op off CUDA."""
    if device.type != "cuda" or dtype not in KERNEL_DTYPES:
        return
    gate = torch.zeros(8, device=device, dtype=dtype, requires_grad=True)
    gated_product(gate, torch.zeros_like(gate)).sum().backward()
