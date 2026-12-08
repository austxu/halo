#!/usr/bin/env python
"""``head_cross_entropy`` off CUDA: its loss, entropy, accuracy and hidden-state gradient against autograd through the
eager head across row chunks, the head transform and ignored targets, what backward keeps and runs, and the heads it
refuses."""

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

import halo.kernels.head_cross_entropy as head_cross_entropy_module
from halo.kernels.head_cross_entropy import head_cross_entropy
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from tests.common.numerics import fro_rel_err

BATCH, SEQ, HIDDEN, VOCAB = 2, 7, 12, 29
CHUNK_ROWS = 4
# The fold's softmax and its per-row sums are fp32 whatever the hidden states' dtype.
TOL = 2e-6


class _Ops(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.names: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(func.__name__)
        return func(*args, **(kwargs or {}))


def _inputs():
    torch.manual_seed(0)
    hidden = torch.randn(BATCH, SEQ, HIDDEN, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(VOCAB, HIDDEN, dtype=torch.float64)
    targets = torch.randint(0, VOCAB, (BATCH, SEQ))
    targets[0, 2] = targets[1, -1] = LABEL_IGNORE_INDEX
    return hidden, weight, targets


def _eager(hidden, weight, targets, logit_scale, softcap):
    logits = hidden @ weight.t()
    if logit_scale is not None:
        logits = logits * logit_scale
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    scored = targets != LABEL_IGNORE_INDEX
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum")
    logps = logits.log_softmax(dim=-1)
    entropy = -(logps.exp() * logps).sum(dim=-1)[scored].sum()
    correct = (logits.argmax(dim=-1) == targets)[scored].sum()
    return loss, entropy, correct


@pytest.fixture
def chunked(monkeypatch):
    monkeypatch.setattr(head_cross_entropy_module, "logit_chunk_rows", lambda vocab: CHUNK_ROWS)


@pytest.mark.parametrize(("logit_scale", "softcap"), [(None, None), (0.37, None), (None, 3.0), (0.37, 3.0)])
def test_matches_autograd_through_the_eager_head(chunked, logit_scale, softcap):
    hidden, weight, targets = _inputs()
    loss, entropy, correct = head_cross_entropy(hidden, weight, targets, logit_scale=logit_scale, softcap=softcap)
    ref_loss, ref_entropy, ref_correct = _eager(hidden, weight, targets, logit_scale, softcap)
    upstream = 0.25
    (grad,) = torch.autograd.grad(loss * upstream, hidden)
    (ref_grad,) = torch.autograd.grad(ref_loss * upstream, hidden)

    assert fro_rel_err(loss.detach(), ref_loss.detach()) < TOL
    assert fro_rel_err(entropy, ref_entropy.detach()) < TOL
    assert correct.item() == ref_correct.item()
    assert fro_rel_err(grad, ref_grad) < TOL
    assert not entropy.requires_grad and not correct.requires_grad


def test_an_ignored_target_scores_nothing_and_carries_no_gradient(chunked):
    hidden, weight, targets = _inputs()
    loss, _, _ = head_cross_entropy(hidden, weight, targets)
    (grad,) = torch.autograd.grad(loss, hidden)
    ignored = targets == LABEL_IGNORE_INDEX

    assert ignored.any() and torch.count_nonzero(grad[ignored]) == 0
    assert torch.count_nonzero(grad[~ignored].abs().sum(dim=-1)) == (~ignored).sum()


def test_no_plane_of_logits_outlives_a_chunk_and_backward_multiplies_nothing(chunked):
    hidden, weight, targets = _inputs()
    loss, _, _ = head_cross_entropy(hidden, weight, targets)
    saved = [t for t in loss.grad_fn.saved_tensors if isinstance(t, torch.Tensor)]
    assert [tuple(t.shape) for t in saved] == [(BATCH * SEQ, HIDDEN)]
    with _Ops() as ops:
        loss.backward()
    assert not {"mm", "addmm", "matmul", "linear"} & {name.split(".")[0] for name in ops.names}, ops.names


def test_a_trained_or_mismatched_output_embedding_is_refused():
    hidden, weight, targets = _inputs()
    with pytest.raises(ValueError, match="this one trains"):
        head_cross_entropy(hidden, weight.clone().requires_grad_(), targets)
    with pytest.raises(ValueError, match="as they are"):
        head_cross_entropy(hidden, weight.float(), targets)
    with pytest.raises(ValueError, match="as they are"):
        head_cross_entropy(hidden, weight[:, :-1], targets)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
