"""Next-token cross-entropy of hidden-state rows through a frozen output embedding, with the hidden states' gradient
taken in the forward's own sweep: per row chunk one head GEMM, one Triton pass that folds the head transform, the
loss, the accuracy and the entropy and overwrites the logits with their gradient, and one GEMM back. No ``[rows, V]``
plane outlives a chunk and backward recomputes nothing."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, logit_chunk_rows

# One program's columns per loop turn, a power of two as ``tl.arange`` takes.
_BLOCK = 1024
_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _transformed(logits_ptr, cells, in_col, logit_scale, softcap, HAS_SOFTCAP: tl.constexpr):
    """``(logits, tanh)`` of a block of raw logits: the eager head rounds the scaled logits, the cap's argument, its
    ``tanh`` and the capped logits to the logits' dtype, so the loss here is the loss of those rounded logits."""
    dtype = logits_ptr.dtype.element_ty
    raw = tl.load(logits_ptr + cells, mask=in_col, other=0.0).to(tl.float32)
    scaled = (raw * logit_scale).to(dtype).to(tl.float32)
    if HAS_SOFTCAP:
        capped = tanh((scaled / softcap).to(dtype).to(tl.float32)).to(dtype).to(tl.float32)
        return (capped * softcap).to(dtype).to(tl.float32), capped
    return scaled, scaled


@triton.jit
def _head_cross_entropy_kernel(
    logits_ptr, targets_ptr, loss_ptr, entropy_ptr, correct_ptr,
    vocab, logit_scale, softcap,
    HAS_SOFTCAP: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    base = row * vocab
    target = tl.load(targets_ptr + row)
    scored = target >= 0

    # Scalars a loop carries keep one type from their first value on.
    sum_exp = tl.sum(tl.zeros((BLOCK,), dtype=tl.float32), axis=0)
    # Both relative to the running peak, so a peaked row's entropy and loss lose nothing to the peak's magnitude.
    sum_exp_excess = sum_exp
    target_excess = sum_exp
    peak = sum_exp - float("inf")
    peak_col = target * 0
    for start in range(0, vocab, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < vocab
        logits, _ = _transformed(logits_ptr, base + cols, in_col, logit_scale, softcap, HAS_SOFTCAP)
        logits = tl.where(in_col, logits, float("-inf"))
        block_peak = tl.max(logits, axis=0)
        # Strictly greater, and the leftmost of a block's ties: the first column holding the row's maximum.
        block_col = (start + tl.argmax(logits, axis=0)).to(tl.int64)
        peak_col = tl.where(block_peak > peak, block_col, peak_col)
        new_peak = tl.maximum(peak, block_peak)
        drop = tl.where(sum_exp > 0.0, peak - new_peak, 0.0)
        rescale = tl.exp(drop)
        excess = logits - new_peak
        exps = tl.exp(excess)
        sum_exp_excess = (sum_exp_excess + drop * sum_exp) * rescale + tl.sum(
            tl.where(in_col, exps * excess, 0.0), axis=0
        )
        sum_exp = sum_exp * rescale + tl.sum(exps, axis=0)
        target_excess = tl.where(target < start, target_excess + drop, 0.0) + tl.sum(
            tl.where(cols == target, excess, 0.0), axis=0
        )
        peak = new_peak

    log_sum = tl.log(sum_exp)
    log_z = peak + log_sum
    tl.store(loss_ptr + row, tl.where(scored, log_sum - target_excess, 0.0))
    tl.store(entropy_ptr + row, tl.where(scored, log_sum - sum_exp_excess / sum_exp, 0.0))
    tl.store(correct_ptr + row, tl.where(scored & (peak_col == target), 1.0, 0.0))

    for start in range(0, vocab, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < vocab
        logits, capped = _transformed(logits_ptr, base + cols, in_col, logit_scale, softcap, HAS_SOFTCAP)
        grad = tl.exp(logits - log_z) - tl.where(cols == target, 1.0, 0.0)
        if HAS_SOFTCAP:
            grad = grad * (1.0 - capped * capped)
        grad = tl.where(scored, grad * logit_scale, 0.0)
        tl.store(logits_ptr + base + cols, grad.to(logits_ptr.dtype.element_ty), mask=in_col)


def _rounded(value: float | None, dtype: torch.dtype) -> float:
    """A python scalar as the eager head's tensor arithmetic reads it: rounded to the logits' dtype; ``None`` is 1."""
    return 1.0 if value is None else torch.tensor(value, dtype=dtype).item()


def fold_head_logits_eager(
    logits: torch.Tensor, targets: torch.Tensor, logit_scale: float | None, softcap: float | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The kernel's contract in torch ops, for a device or dtype it does not run on and as its reference:
    ``(loss, entropy, correct)`` per row of raw ``[rows, V]`` head logits, which are overwritten with the gradient of
    the rows' loss sum. A target below 0 scores nothing and leaves a zero gradient row."""
    dtype = logits.dtype
    scaled = logits if logit_scale is None else logits * logit_scale
    capped = None if softcap is None else torch.tanh(scaled / softcap)
    transformed = (scaled if capped is None else capped * softcap).float()
    scored = targets >= 0
    column = targets.clamp(min=0).unsqueeze(-1)
    log_z = torch.logsumexp(transformed, dim=-1)
    logps = transformed - log_z.unsqueeze(-1)
    probs = logps.exp()
    grad = probs.clone().scatter_add_(1, column, probs.new_full(column.shape, -1.0))
    if capped is not None:
        grad = grad * (1.0 - capped.float().square())
    grad = grad * _rounded(logit_scale, dtype) * scored.unsqueeze(-1)
    logits.copy_(grad)
    loss = -logps.gather(1, column).squeeze(-1) * scored
    entropy = -(probs * logps).sum(dim=-1) * scored
    correct = (transformed.argmax(dim=-1) == targets).float()
    return loss, entropy, correct


def _runs_kernel(logits: torch.Tensor) -> bool:
    return logits.is_cuda and logits.dtype in _KERNEL_DTYPES


def _fold_head_logits(
    logits: torch.Tensor, targets: torch.Tensor, stats: torch.Tensor, logit_scale: float | None, softcap: float | None
) -> None:
    """Fill ``stats`` (``[3, rows]`` fp32: loss, entropy, correct) and overwrite ``logits`` with their gradient."""
    if not _runs_kernel(logits):
        stats.copy_(torch.stack(fold_head_logits_eager(logits, targets, logit_scale, softcap)))
        return
    _head_cross_entropy_kernel[(logits.shape[0],)](
        logits, targets, stats[0], stats[1], stats[2],
        logits.shape[1], _rounded(logit_scale, logits.dtype), _rounded(softcap, logits.dtype),
        HAS_SOFTCAP=softcap is not None, BLOCK=_BLOCK,
    )  # fmt: skip


class _HeadCrossEntropy(torch.autograd.Function):
    """The loss sum is linear in its own upstream gradient, so the forward's sweep already holds the hidden states'
    gradient up to that factor and backward only scales it."""

    @staticmethod
    def forward(ctx, hidden, weight, targets, logit_scale, softcap):
        rows, vocab = hidden.shape[0], weight.shape[0]
        chunk_rows = min(max(rows, 1), logit_chunk_rows(vocab))
        stats = torch.empty(3, rows, device=hidden.device, dtype=torch.float32)
        logits = torch.empty(chunk_rows, vocab, device=hidden.device, dtype=hidden.dtype)
        grad_hidden = torch.empty_like(hidden) if ctx.needs_input_grad[0] else None
        weight_t = weight.t()
        with torch.autocast(hidden.device.type, enabled=False):
            for start in range(0, rows, chunk_rows):
                stop = min(start + chunk_rows, rows)
                tile = logits[: stop - start]
                torch.mm(hidden[start:stop], weight_t, out=tile)
                _fold_head_logits(tile, targets[start:stop], stats[:, start:stop], logit_scale, softcap)
                if grad_hidden is not None:
                    torch.mm(tile, weight, out=grad_hidden[start:stop])
        ctx.save_for_backward(grad_hidden)
        loss, entropy, correct = stats.sum(dim=1).unbind(0)
        ctx.mark_non_differentiable(entropy, correct)
        return loss, entropy, correct

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss, _grad_entropy, _grad_correct):
        (grad_hidden,) = ctx.saved_tensors
        return (grad_hidden.float() * grad_loss).to(grad_hidden.dtype), None, None, None, None


def head_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    logit_scale: float | None = None,
    softcap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(loss sum, entropy sum, correct count)`` over the rows of ``hidden`` ``(..., H)`` whose ``targets`` ``(...)``
    are not the ignore index, under ``softcap(logit_scale · hidden @ weight.T)`` with ``weight`` ``(V, H)``. Each
    intermediate rounds to ``hidden``'s dtype where the eager head's does and the softmax runs in fp32. Only the loss
    sum carries a gradient, and only to ``hidden``. Raises ``ValueError`` on a ``weight`` that trains or differs from
    ``hidden`` in dtype, which this sweep has no gradient or GEMM for."""
    if weight.requires_grad:
        raise ValueError(
            "head_cross_entropy returns no gradient for its output embedding, and this one trains. Use the model's "
            "own forward, or chunked_head_logprobs, for a trained head."
        )
    if weight.dtype != hidden.dtype or weight.shape[1] != hidden.shape[-1]:
        raise ValueError(
            f"head_cross_entropy multiplies hidden states by the output embedding as they are: got {hidden.dtype} "
            f"hidden states of width {hidden.shape[-1]} against a {weight.dtype} weight {tuple(weight.shape)}."
        )
    flat_targets = targets.reshape(-1)
    flat_targets = flat_targets.masked_fill(flat_targets == LABEL_IGNORE_INDEX, -1)
    return _HeadCrossEntropy.apply(hidden.reshape(-1, hidden.shape[-1]), weight, flat_targets, logit_scale, softcap)


def warm_head_cross_entropy(device: torch.device, dtype: torch.dtype, softcap: float | None) -> None:
    """Compile the kernel variant a head of ``dtype`` with or without a softcap runs, so no step compiles it.
    Rank-local; a no-op off CUDA."""
    if device.type != "cuda" or dtype not in _KERNEL_DTYPES:
        return
    hidden = torch.zeros(1, 8, device=device, dtype=dtype)
    targets = torch.zeros(1, device=device, dtype=torch.long)
    head_cross_entropy(hidden, torch.zeros(8, 8, device=device, dtype=dtype), targets, softcap=softcap)
