#!/usr/bin/env python
"""When Muse Glimmer's rotary embedding runs on the kernel, with the kernel replaced by a stand-in: off CUDA upstream's
function bit for bit, on a call the kernel takes both states through it, and upstream's again with the knob off, on
another ``unsqueeze_dim`` and where either states' layout is not the kernel's. The kernel itself runs in
``tests/gpu/kernels/test_rotary_embedding_kernel.py``."""

import pytest
import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.rotary_embedding import runs_rotary_kernel
from halo.models.families import muse_glimmer
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches, warm_rotary_kernels
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

KNOB = "HALO_MUSE_GLIMMER_ROTARY_KERNEL"
BATCH, HEADS, TOKENS, HEAD_DIM = 2, 3, 5, 6


class _CudaTensor(torch.Tensor):
    """A CPU tensor that reports CUDA, for the predicate."""

    @property
    def is_cuda(self) -> bool:
        return True


@pytest.fixture(autouse=True)
def _installed():
    apply_muse_glimmer_patches()


def _states(heads: int = HEADS, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(BATCH, TOKENS, heads, HEAD_DIM, generator=generator).transpose(1, 2)


def _tables() -> tuple[torch.Tensor, torch.Tensor]:
    angles = torch.randn(BATCH, TOKENS, HEAD_DIM, generator=torch.Generator().manual_seed(9))
    return angles.cos(), angles.sin()


def _upstream(states, cos, sin):
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return (states * cos) + (modeling_muse_glimmer.rotate_half(states) * sin)


@pytest.fixture
def stand_in(monkeypatch):
    """The kernel's calls, each answered with a marked copy of upstream's result."""
    calls = []

    def kernel(states, cos, sin):
        calls.append(tuple(states.shape))
        return _upstream(states, cos, sin) + 1.0

    monkeypatch.setattr(muse_glimmer, "rotary_embedding", kernel)
    return calls


def test_off_cuda_it_is_upstreams_function(stand_in):
    q, k, (cos, sin) = _states(), _states(1, seed=1), _tables()
    assert not runs_rotary_kernel(q, cos, sin)
    q_out, k_out = modeling_muse_glimmer.apply_rotary_pos_emb(q, k, cos, sin)
    assert stand_in == []
    assert torch.equal(q_out, _upstream(q, cos, sin)) and torch.equal(k_out, _upstream(k, cos, sin))


def test_a_call_the_kernel_takes_runs_both_states_on_it(stand_in):
    q, k = _states().as_subclass(_CudaTensor), _states(1, seed=1).as_subclass(_CudaTensor)
    cos, sin = _tables()
    assert runs_rotary_kernel(q, cos, sin) and runs_rotary_kernel(k, cos[:1], sin[:1])
    q_out, k_out = modeling_muse_glimmer.apply_rotary_pos_emb(q, k, cos, sin)
    assert stand_in == [(BATCH, HEADS, TOKENS, HEAD_DIM), (BATCH, 1, TOKENS, HEAD_DIM)]
    assert torch.equal(q_out, _upstream(q, cos, sin) + 1.0) and torch.equal(k_out, _upstream(k, cos, sin) + 1.0)


def test_the_knob_off_runs_upstreams(stand_in, monkeypatch):
    monkeypatch.setenv(KNOB, "0")
    q, k = _states().as_subclass(_CudaTensor), _states(1, seed=1).as_subclass(_CudaTensor)
    q_out, _ = modeling_muse_glimmer.apply_rotary_pos_emb(q, k, *_tables())
    assert stand_in == [] and torch.equal(q_out, _upstream(q, *_tables()))


def test_calls_the_kernel_cannot_read_run_upstreams(stand_in):
    cos, sin = _tables()
    q, k = _states().as_subclass(_CudaTensor), _states(1, seed=1).as_subclass(_CudaTensor)
    head_major = _states().contiguous().as_subclass(_CudaTensor)
    assert not runs_rotary_kernel(head_major, cos, sin), "a head-major layout is not the kernel's rows"
    assert not runs_rotary_kernel(q, cos.double(), sin.double())
    assert not runs_rotary_kernel(q, cos[:, :-1], sin[:, :-1])
    assert not runs_rotary_kernel(q[..., :-1], cos[..., :-1], sin[..., :-1]), "an odd head_dim has no pairs"
    assert not runs_rotary_kernel(q, cos.clone().requires_grad_(), sin)
    for c, s in ((cos[:1], sin), (cos, sin[:1])):
        q_out, k_out = modeling_muse_glimmer.apply_rotary_pos_emb(q, k, c, s)
        assert stand_in == [] and torch.equal(q_out, _upstream(q, c, s)) and torch.equal(k_out, _upstream(k, c, s))
    q_out, _ = modeling_muse_glimmer.apply_rotary_pos_emb(head_major, k, cos, sin)
    assert stand_in == [] and torch.equal(q_out, _upstream(head_major, cos, sin))
    # The other unsqueeze_dim reads token-major states, which upstream's broadcast handles.
    rows = q.transpose(1, 2)
    q_out, _ = modeling_muse_glimmer.apply_rotary_pos_emb(rows, rows, cos, sin, unsqueeze_dim=2)
    assert stand_in == [] and torch.equal(q_out.transpose(1, 2), _upstream(q, cos, sin))


def test_the_warm_up_compiles_nothing_off_cuda(monkeypatch):
    monkeypatch.setattr(muse_glimmer, "warm_rotary_embedding", lambda *_: pytest.fail("warmed a kernel on CPU"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    warm_rotary_kernels(tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
