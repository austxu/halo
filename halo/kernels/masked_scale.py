"""A dropout mask applied to a gradient on one Triton launch: ``values * mask * scale`` in a single pass, in place,
bit for bit what the backward of ``torch.native_dropout`` writes in two passes and two new tensors."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

# Elements one program covers, a power of two as ``tl.arange`` takes.
_BLOCK = 2048
KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _masked_scale_kernel(values_ptr, mask_ptr, out_ptr, scale, count, BLOCK: tl.constexpr):
    """A dropped cell keeps its sign, as the eager product by zero does."""
    cells = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_cell = cells < count
    values = tl.load(values_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    kept = tl.load(mask_ptr + cells, mask=in_cell, other=0) != 0
    tl.store(out_ptr + cells, (values * tl.where(kept, scale, 0.0)).to(out_ptr.dtype.element_ty), mask=in_cell)


@functools.lru_cache(maxsize=64)
def _rounded_scale(scale: float, dtype: torch.dtype) -> float:
    """``scale`` as the eager ops multiply by it: rounded to the tensor's dtype first."""
    return torch.tensor(scale, dtype=dtype).item()


def runs_masked_scale_kernel(values: torch.Tensor, mask: torch.Tensor) -> bool:
    """Whether ``masked_scale`` takes the pair on the kernel: contiguous CUDA tensors of one shape and device, a
    kernel dtype under a bool mask, with an element to launch for."""
    return (
        values.is_cuda
        and values.dtype in KERNEL_DTYPES
        and mask.dtype == torch.bool
        and mask.shape == values.shape
        and mask.device == values.device
        and values.is_contiguous()
        and mask.is_contiguous()
        and values.numel() > 0
    )


def masked_scale(values: torch.Tensor, mask: torch.Tensor, scale: float, inplace: bool = False) -> torch.Tensor:
    """``values * mask * scale`` without a gradient, rounded as the eager ops round it, written into ``values`` when
    ``inplace``; on the kernel where ``runs_masked_scale_kernel``, else the eager ops themselves."""
    if not runs_masked_scale_kernel(values, mask):
        return values.mul_(mask).mul_(scale) if inplace else values.mul(mask).mul_(scale)
    out = values if inplace else torch.empty_like(values)
    count = values.numel()
    _masked_scale_kernel[(triton.cdiv(count, _BLOCK),)](
        values, mask, out, _rounded_scale(scale, values.dtype), count, BLOCK=_BLOCK
    )
    return out


def warm_masked_scale(device: torch.device, dtype: torch.dtype) -> None:
    """Compile the kernel for ``dtype`` so no step compiles it. Rank-local; a no-op off CUDA."""
    if device.type != "cuda" or dtype not in KERNEL_DTYPES:
        return
    values = torch.zeros(8, device=device, dtype=dtype)
    masked_scale(values, torch.ones_like(values, dtype=torch.bool), 1.0)
