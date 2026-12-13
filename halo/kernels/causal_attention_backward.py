"""Causal attention whose backward runs on GEMMs: SDPA's own kernel computes the forward of all but the longest rows,
and the backward rebuilds each chunk of queries' scores with one tensor-core GEMM, folds the softmax and its gradient
in one Triton pass and takes the three input gradients with three more GEMMs. The mem-efficient kernel's backward costs
several forwards on a head wider than the flash kernels take; nothing here outlives a chunk but the inputs."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import GEMM_ALIGNMENT, bmm_fp32

# One program's columns per loop turn.
_BLOCK = 1024
_KERNEL_DTYPES = (torch.bfloat16, torch.float16)
# Per score of a chunk: the fp32 scores and upstream gradient, the 16-bit weights and score gradient.
_BYTES_PER_SCORE = 12
CHUNK_BUDGET_BYTES = 3 * 2**29
# From this many positions on the forward runs on GEMMs too, at half the kernel's time; below it the output is SDPA's.
GEMM_FORWARD_MIN_SEQ = 4096


@triton.jit
def _softmax_grad_kernel(
    scores_ptr, upstream_ptr, weights_ptr, grad_ptr,
    cols, chunk, first, scale,
    BLOCK: tl.constexpr,
):  # fmt: skip
    """Per query row of ``[rows, cols]`` planes: the causal softmax of ``scale * scores`` over its first
    ``first + row % chunk + 1`` keys into ``weights``, and ``weights * (upstream - sum(weights * upstream))`` into
    ``grad``; both are zero past the row's keys."""
    row = tl.program_id(0).to(tl.int64)
    base = row * cols
    keys = first + (row % chunk) + 1

    peak = tl.sum(tl.zeros((BLOCK,), dtype=tl.float32), axis=0) - float("inf")
    for start in range(0, keys, BLOCK):
        col = start + tl.arange(0, BLOCK)
        scores = tl.load(scores_ptr + base + col, mask=col < keys, other=float("-inf")) * scale
        peak = tl.maximum(peak, tl.max(scores, axis=0))

    sum_exp = tl.sum(tl.zeros((BLOCK,), dtype=tl.float32), axis=0)
    dot = sum_exp
    for start in range(0, keys, BLOCK):
        col = start + tl.arange(0, BLOCK)
        seen = col < keys
        exps = tl.exp(tl.load(scores_ptr + base + col, mask=seen, other=float("-inf")) * scale - peak)
        sum_exp += tl.sum(exps, axis=0)
        dot += tl.sum(exps * tl.load(upstream_ptr + base + col, mask=seen, other=0.0), axis=0)
    mean = dot / sum_exp

    for start in range(0, cols, BLOCK):
        col = start + tl.arange(0, BLOCK)
        seen = col < keys
        exps = tl.exp(tl.load(scores_ptr + base + col, mask=seen, other=float("-inf")) * scale - peak)
        weights = tl.where(seen, exps / sum_exp, 0.0)
        upstream = tl.load(upstream_ptr + base + col, mask=seen, other=0.0)
        tl.store(weights_ptr + base + col, weights.to(weights_ptr.dtype.element_ty), mask=col < cols)
        tl.store(grad_ptr + base + col, (weights * (upstream - mean)).to(grad_ptr.dtype.element_ty), mask=col < cols)


@triton.jit
def _softmax_kernel(scores_ptr, weights_ptr, cols, chunk, first, scale, BLOCK: tl.constexpr):
    """:func:`_softmax_grad_kernel`'s weights alone."""
    row = tl.program_id(0).to(tl.int64)
    base = row * cols
    keys = first + (row % chunk) + 1

    peak = tl.sum(tl.zeros((BLOCK,), dtype=tl.float32), axis=0) - float("inf")
    for start in range(0, keys, BLOCK):
        col = start + tl.arange(0, BLOCK)
        scores = tl.load(scores_ptr + base + col, mask=col < keys, other=float("-inf")) * scale
        peak = tl.maximum(peak, tl.max(scores, axis=0))

    sum_exp = tl.sum(tl.zeros((BLOCK,), dtype=tl.float32), axis=0)
    for start in range(0, keys, BLOCK):
        col = start + tl.arange(0, BLOCK)
        exps = tl.exp(tl.load(scores_ptr + base + col, mask=col < keys, other=float("-inf")) * scale - peak)
        sum_exp += tl.sum(exps, axis=0)

    for start in range(0, cols, BLOCK):
        col = start + tl.arange(0, BLOCK)
        seen = col < keys
        exps = tl.exp(tl.load(scores_ptr + base + col, mask=seen, other=float("-inf")) * scale - peak)
        weights = tl.where(seen, exps / sum_exp, 0.0)
        tl.store(weights_ptr + base + col, weights.to(weights_ptr.dtype.element_ty), mask=col < cols)


def _chunk_queries(streams: int, group: int, seq: int) -> int:
    """Queries per chunk within :data:`CHUNK_BUDGET_BYTES`, a multiple of the GEMM alignment."""
    fit = CHUNK_BUDGET_BYTES // (streams * group * seq * _BYTES_PER_SCORE)
    return max(GEMM_ALIGNMENT, min(seq, fit) // GEMM_ALIGNMENT * GEMM_ALIGNMENT)


def _gemm_forward(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
    """Per chunk of queries a score GEMM, the softmax pass and a value GEMM, with fp32 scores as the kernel keeps."""
    batch, heads, seq, dim = query.shape
    kv_heads = key.shape[1]
    group, streams = heads // kv_heads, batch * kv_heads
    query = query.reshape(streams, group, seq, dim)
    key, value = key.reshape(streams, seq, dim), value.reshape(streams, seq, dim)
    out = torch.empty_like(query)
    chunk = _chunk_queries(streams, group, seq)
    with torch.autocast(query.device.type, enabled=False):
        for first in range(0, seq, chunk):
            stop = min(first + chunk, seq)
            rows = group * (stop - first)
            scores = bmm_fp32(query[:, :, first:stop].reshape(streams, rows, dim), key[:, :stop].transpose(1, 2))
            weights = torch.empty(streams, rows, stop, device=query.device, dtype=query.dtype)
            _softmax_kernel[(streams * rows,)](scores, weights, stop, stop - first, first, scale, BLOCK=_BLOCK)
            del scores
            out[:, :, first:stop] = torch.bmm(weights, value[:, :stop]).view(streams, group, stop - first, dim)
            del weights
    return out.view(batch, heads, seq, dim)


class _CausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, scale: float):
        group = query.shape[1] // key.shape[1]
        ctx.save_for_backward(query, key, value)
        ctx.scale = scale
        if query.shape[-2] >= GEMM_FORWARD_MIN_SEQ:
            return _gemm_forward(query, key, value, scale)
        if group > 1:
            key, value = key.repeat_interleave(group, dim=1), value.repeat_interleave(group, dim=1)
        return torch.nn.functional.scaled_dot_product_attention(query, key, value, is_causal=True, scale=scale)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        query, key, value = ctx.saved_tensors
        needs_query, needs_key, needs_value, _ = ctx.needs_input_grad
        batch, heads, seq, dim = query.shape
        kv_heads = key.shape[1]
        group, streams = heads // kv_heads, batch * kv_heads
        dtype = query.dtype
        # A KV group's query heads stack on the sequence axis, so no KV copy is made.
        query = query.reshape(streams, group, seq, dim)
        grad_out = grad_out.to(dtype).reshape(streams, group, seq, dim)
        key, value = key.reshape(streams, seq, dim), value.reshape(streams, seq, dim)
        grad_query = torch.empty_like(query) if needs_query else None
        grad_key = torch.zeros(streams, seq, dim, device=query.device, dtype=torch.float32) if needs_key else None
        grad_value = torch.zeros(value.shape, device=value.device, dtype=torch.float32) if needs_value else None
        chunk = _chunk_queries(streams, group, seq)
        with torch.autocast(query.device.type, enabled=False):
            for first in range(0, seq, chunk):
                stop = min(first + chunk, seq)
                rows = group * (stop - first)
                queries = query[:, :, first:stop].reshape(streams, rows, dim)
                upstream_out = grad_out[:, :, first:stop].reshape(streams, rows, dim)
                keys, values = key[:, :stop], value[:, :stop]
                scores = bmm_fp32(queries, keys.transpose(1, 2))
                upstream = bmm_fp32(upstream_out, values.transpose(1, 2))
                weights = torch.empty(streams, rows, stop, device=query.device, dtype=dtype)
                grad_scores = torch.empty_like(weights)
                _softmax_grad_kernel[(streams * rows,)](
                    scores, upstream, weights, grad_scores, stop, stop - first, first, ctx.scale, BLOCK=_BLOCK
                )
                del scores, upstream
                if needs_value:
                    grad_value[:, :stop] += bmm_fp32(weights.transpose(1, 2), upstream_out)
                del weights
                if needs_query:
                    grad_query[:, :, first:stop] = torch.bmm(grad_scores, keys).view(streams, group, stop - first, dim)
                if needs_key:
                    grad_key[:, :stop] += bmm_fp32(grad_scores.transpose(1, 2), queries)
                del grad_scores
        shape = (batch, kv_heads, seq, dim)
        if ctx.scale != 1.0:
            grad_query = None if grad_query is None else grad_query.float().mul_(ctx.scale).to(dtype)
            grad_key = None if grad_key is None else grad_key.mul_(ctx.scale)
        return (
            None if grad_query is None else grad_query.view(batch, heads, seq, dim),
            None if grad_key is None else grad_key.to(dtype).view(shape),
            None if grad_value is None else grad_value.to(dtype).view(shape),
            None,
        )


def runs_gemm_backward(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    """16-bit CUDA heads of one length and width, whose GEMMs accumulate in fp32 on the tensor cores."""
    return (
        query.is_cuda
        and query.dtype in _KERNEL_DTYPES
        and query.dtype == key.dtype == value.dtype
        and query.device == key.device == value.device
        and query.ndim == key.ndim == value.ndim == 4
        and query.numel() > 0
        and key.shape == value.shape
        and query.shape[0] == key.shape[0]
        and query.shape[2:] == key.shape[2:]
        and key.shape[1] > 0
        and query.shape[1] % key.shape[1] == 0
    )


def warm_causal_attention(query: torch.Tensor, kv: torch.Tensor, scale: float) -> None:
    """Warm both forwards and the shared backward on a short row without allocating a long attention matrix."""
    causal_attention(query, kv, kv, scale).sum().backward()
    # Short rows dispatch to SDPA, so explicitly launch the long-row softmax on the same small inputs.
    with torch.no_grad():
        _gemm_forward(query, kv, kv, scale)


def causal_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
    """``[B, H, S, D]`` causal attention of ``query`` over ``[B, H_kv, S, D]`` keys and values, the output of
    ``scaled_dot_product_attention(..., is_causal=True)`` on the KV heads repeated per query group (that call itself
    below :data:`GEMM_FORWARD_MIN_SEQ` positions). Callers check
    :func:`runs_gemm_backward` and a positive scale first."""
    return _CausalAttention.apply(query, key, value, scale)
