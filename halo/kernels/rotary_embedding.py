"""Rotary position embedding on one Triton launch per direction: ``x * cos + rotate_half(x) * sin`` over an attention's
``[batch, heads, tokens, head_dim]`` states laid out token-major, rounded where the eager ops round."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Rotated pairs one program covers, a power of two as ``tl.arange`` takes.
_BLOCK = 1024
KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _rotary_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr, pairs, heads, half, positions, SIGN: tl.constexpr, BLOCK: tl.constexpr
):
    """Pair ``(d, d + half)`` of each head's row, each product rounded to the states' dtype before the sum as the
    eager ops round it. ``SIGN`` is 1 for the forward and -1 for its transpose, the backward."""
    pair = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_pair = pair < pairs
    row, column = pair // half, pair % half
    low = row * (2 * half) + column
    # ``cos`` and ``sin`` hold one row per position, shared by the heads and, with one batch row, by the batch.
    angle = ((row // heads) % positions) * (2 * half) + column
    dtype = out_ptr.dtype.element_ty
    # fp32 products are exact only in fp64, where no fused multiply-add can skip their rounding.
    wide = tl.float64 if dtype == tl.float32 else tl.float32
    x_low = tl.load(x_ptr + low, mask=in_pair, other=0.0).to(wide)
    x_high = tl.load(x_ptr + low + half, mask=in_pair, other=0.0).to(wide)
    cos_low = tl.load(cos_ptr + angle, mask=in_pair, other=0.0).to(wide)
    cos_high = tl.load(cos_ptr + angle + half, mask=in_pair, other=0.0).to(wide)
    sin_low = tl.load(sin_ptr + angle, mask=in_pair, other=0.0).to(wide)
    sin_high = tl.load(sin_ptr + angle + half, mask=in_pair, other=0.0).to(wide)
    straight_low = (x_low * cos_low).to(dtype).to(wide)
    straight_high = (x_high * cos_high).to(dtype).to(wide)
    # Each crossed product is negated after its rounding: the compiler folds a bare rounded product into the sum
    # unrounded, which tests/gpu/kernels/test_rotary_embedding_kernel.py would show as a bit off the eager ops.
    if SIGN > 0:
        out_low = straight_low + -((x_high * sin_low).to(dtype).to(wide))
        out_high = straight_high - -((x_low * sin_high).to(dtype).to(wide))
    else:
        out_low = straight_low - -((x_high * sin_high).to(dtype).to(wide))
        out_high = straight_high + -((x_low * sin_low).to(dtype).to(wide))
    tl.store(out_ptr + low, out_low.to(dtype), mask=in_pair)
    tl.store(out_ptr + low + half, out_high.to(dtype), mask=in_pair)


def _launch(states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, sign: int) -> torch.Tensor:
    """``states`` is ``[batch, heads, tokens, head_dim]``; the kernel reads and writes it token-major."""
    rows = states.transpose(1, 2).contiguous()
    out = torch.empty_like(rows)
    half = rows.shape[-1] // 2
    pairs = rows.numel() // 2
    _rotary_kernel[(triton.cdiv(pairs, _BLOCK),)](
        rows, cos, sin, out, pairs, rows.shape[2], half, cos.shape[0] * cos.shape[1], SIGN=sign, BLOCK=_BLOCK
    )
    return out.transpose(1, 2)


class _RotaryEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(cos, sin)
        return _launch(states, cos, sin, 1)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        cos, sin = ctx.saved_tensors
        return _launch(grad_out, cos, sin, -1), None, None


def runs_rotary_kernel(states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> bool:
    """Whether ``rotary_embedding`` takes the call: CUDA ``[batch, heads, tokens, head_dim]`` states of a kernel
    dtype and an even ``head_dim`` whose token-major transpose is contiguous, and contiguous ``[batch or 1, tokens,
    head_dim]`` tables of identical shape and that dtype and device that carry no gradient."""
    if states.dim() != 4 or not states.is_cuda or states.dtype not in KERNEL_DTYPES or states.numel() == 0:
        return False
    batch, _, tokens, head_dim = states.shape
    if head_dim % 2 or not states.transpose(1, 2).is_contiguous():
        return False
    if cos.shape != sin.shape:
        return False
    for table in (cos, sin):
        if table.dtype != states.dtype or table.device != states.device or table.requires_grad:
            return False
        if table.dim() != 3 or table.shape[0] not in (1, batch) or table.shape[1:] != (tokens, head_dim):
            return False
        if not table.is_contiguous():
            return False
    return True


def rotary_embedding(states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """``states * cos + rotate_half(states) * sin`` with the tables broadcast over the heads, for a call
    ``runs_rotary_kernel`` takes. The result keeps the token-major layout the eager ops give such states."""
    return _RotaryEmbedding.apply(states, cos, sin)


def warm_rotary_embedding(device: torch.device, dtype: torch.dtype) -> None:
    """Compile both directions for ``dtype`` so no step compiles one. Rank-local; a no-op off CUDA."""
    if device.type != "cuda" or dtype not in KERNEL_DTYPES:
        return
    states = torch.zeros(1, 2, 1, 4, device=device, dtype=dtype).transpose(1, 2).requires_grad_()
    table = torch.zeros(1, 2, 4, device=device, dtype=dtype)
    rotary_embedding(states, table, table).sum().backward()
