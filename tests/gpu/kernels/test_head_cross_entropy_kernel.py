#!/usr/bin/env python
"""The fused head cross-entropy kernel on CUDA: its per-row loss, entropy, accuracy and gradient plane against the
torch fold it mirrors, and ``head_cross_entropy``'s loss and hidden-state gradient against an fp64 copy of the eager
head no worse than the eager head's own autograd at the same dtype, with a wrong softcap as the control."""

import torch
import torch.nn.functional as F

import halo.kernels.head_cross_entropy as head_cross_entropy_module
from halo.kernels.head_cross_entropy import fold_head_logits_eager, head_cross_entropy
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

# The reference row's head, cut in width: a vocabulary off a multiple of the kernel's column block.
ROWS, HIDDEN, VOCAB = 37, 832, 5003
CHUNK_ROWS = 16
HEADS = ((None, None), (0.5, None), (0.5, 4.0))
DTYPES = (torch.bfloat16, torch.float32)
# The kernel against the torch fold of the same rounded logits: fp32 arithmetic in another order.
FOLD_TOL = 2e-5
# One dtype unit in last place of a gradient cell, relative to the plane.
FOLD_GRAD_TOL = {torch.bfloat16: 8e-3, torch.float32: 2e-5}
FLOORS = {torch.bfloat16: 2e-3, torch.float32: 5e-6}
STOCK_ERROR_RATIO = 1.5
CONTROL_MARGIN = 10.0


def _inputs(dtype: torch.dtype):
    generator = torch.Generator(device="cuda").manual_seed(0)
    hidden = torch.randn(ROWS, HIDDEN, generator=generator, device="cuda").to(dtype)
    weight = (torch.randn(VOCAB, HIDDEN, generator=generator, device="cuda") * 0.2).to(dtype)
    targets = torch.randint(0, VOCAB, (ROWS,), generator=generator, device="cuda")
    targets[3] = targets[-1] = LABEL_IGNORE_INDEX
    return hidden, weight, targets


def _eager_loss(hidden, weight, targets, logit_scale, softcap):
    """The eager head and loss: the head in its own dtype, the cross-entropy in at least fp32."""
    logits = hidden @ weight.t()
    if logit_scale is not None:
        logits = logits * logit_scale
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    wide = logits.to(torch.promote_types(logits.dtype, torch.float32))
    return F.cross_entropy(wide, targets, reduction="sum")


def _loss_and_grad(loss_fn, hidden, *args):
    hidden = hidden.detach().clone().requires_grad_()
    loss = loss_fn(hidden, *args)
    return loss.detach(), torch.autograd.grad(loss, hidden)[0]


def _fused(hidden, weight, targets, logit_scale, softcap):
    return head_cross_entropy(hidden, weight, targets, logit_scale=logit_scale, softcap=softcap)[0]


def test_kernel_matches_the_torch_fold(dtype):
    hidden, weight, targets = _inputs(dtype)
    kernel_targets = targets.masked_fill(targets == LABEL_IGNORE_INDEX, -1)
    for logit_scale, softcap in HEADS:
        logits = hidden @ weight.t()
        reference_plane = logits.clone()
        reference = torch.stack(fold_head_logits_eager(reference_plane, kernel_targets, logit_scale, softcap))
        stats = torch.empty(3, ROWS, device="cuda")
        head_cross_entropy_module._fold_head_logits(logits, kernel_targets, stats, logit_scale, softcap)
        label = f"{dtype} scale {logit_scale} softcap {softcap}"
        assert fro_rel_err(stats[0], reference[0]) < FOLD_TOL, f"{label}: loss"
        assert fro_rel_err(stats[1], reference[1]) < FOLD_TOL, f"{label}: entropy"
        assert torch.equal(stats[2], reference[2]), f"{label}: accuracy"
        assert fro_rel_err(logits, reference_plane) < FOLD_GRAD_TOL[dtype], f"{label}: gradient plane"
        assert torch.count_nonzero(logits[kernel_targets < 0]) == 0, f"{label}: ignored rows"


def _errors(dtype, loss_fn):
    worst, worst_stock = 0.0, 0.0
    for logit_scale, softcap in HEADS:
        hidden, weight, targets = _inputs(dtype)
        reference = _loss_and_grad(_eager_loss, hidden.double(), weight.double(), targets, logit_scale, softcap)
        stock = _loss_and_grad(_eager_loss, hidden, weight, targets, logit_scale, softcap)
        fused = _loss_and_grad(loss_fn, hidden, weight, targets, logit_scale, softcap)
        worst = max(worst, *(fro_rel_err(a, r) for a, r in zip(fused, reference, strict=True)))
        worst_stock = max(worst_stock, *(fro_rel_err(a, r) for a, r in zip(stock, reference, strict=True)))
    return worst, worst_stock


def test_loss_and_gradient_match_fp64_no_worse_than_the_eager_head(dtype):
    error, stock_error = _errors(dtype, _fused)
    assert error <= max(FLOORS[dtype], STOCK_ERROR_RATIO * stock_error), f"{dtype}: {error:.2e} vs {stock_error:.2e}"


def test_a_wrong_softcap_fails_the_comparison():
    dtype = torch.bfloat16

    def wrong(hidden, weight, targets, logit_scale, softcap):
        return _fused(hidden, weight, targets, logit_scale, None if softcap is None else 2.0 * softcap)

    error, stock_error = _errors(dtype, wrong)
    assert error > CONTROL_MARGIN * max(FLOORS[dtype], STOCK_ERROR_RATIO * stock_error), f"{error:.2e}"


def test_chunks_cover_every_row_once():
    """In fp32: cuBLAS picks a bf16 GEMM by its row count, and with it the logits' last bit."""
    hidden, weight, targets = _inputs(torch.float32)
    whole = _loss_and_grad(_fused, hidden, weight, targets, 0.5, 4.0)
    chunk_rows = head_cross_entropy_module.logit_chunk_rows
    head_cross_entropy_module.logit_chunk_rows = lambda vocab: CHUNK_ROWS
    try:
        chunked = _loss_and_grad(_fused, hidden, weight, targets, 0.5, 4.0)
    finally:
        head_cross_entropy_module.logit_chunk_rows = chunk_rows
    assert fro_rel_err(chunked[0], whole[0]) < FOLD_TOL
    assert fro_rel_err(chunked[1], whole[1]) < FOLD_TOL


@gpu_test_main(exact_world_size=1, prefix="head_cross_entropy_kernel", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype in DTYPES:
        record_check(checks, f"kernel_vs_fold[{dtype}]", lambda: test_kernel_matches_the_torch_fold(dtype))
        record_check(
            checks,
            f"matches_fp64[{dtype}]",
            lambda: test_loss_and_gradient_match_fp64_no_worse_than_the_eager_head(dtype),
        )
    record_check(checks, "wrong_softcap", test_a_wrong_softcap_fails_the_comparison)
    record_check(checks, "chunks", test_chunks_cover_every_row_once)
    return {"checks": checks}


if __name__ == "__main__":
    run()
