#!/usr/bin/env python
"""``gated_product`` off CUDA is the eager ``silu(gate) * up`` bit for bit, values and gradients, and Muse Glimmer's
MLP runs upstream's forward there whatever the knob says."""

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.gated_product import gated_product, runs_gated_product_kernel
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

KNOB = "HALO_MUSE_GLIMMER_GATE_KERNEL"


def _pair():
    generator = torch.Generator().manual_seed(0)
    gate = torch.randn(3, 5, 7, generator=generator, requires_grad=True)
    return gate, torch.randn(3, 5, 7, generator=generator, requires_grad=True)


def test_off_cuda_the_product_is_the_eager_ops():
    gate, up = _pair()
    assert not runs_gated_product_kernel(gate, up)
    out, reference = gated_product(gate, up), F.silu(gate) * up
    assert torch.equal(out, reference)
    grads = torch.autograd.grad(out.pow(2).sum(), (gate, up))
    reference_grads = torch.autograd.grad(reference.pow(2).sum(), (gate, up))
    assert all(torch.equal(a, b) for a, b in zip(grads, reference_grads, strict=True))


def test_eager_fallback_preserves_the_activation_hook():
    gate, up = _pair()
    silu = torch.nn.SiLU()
    silu.register_forward_hook(lambda module, args, out: out + 1)
    assert torch.equal(gated_product(gate, up, silu=silu), (F.silu(gate) + 1) * up)


@pytest.mark.parametrize(
    ("gate", "up"),
    [
        (torch.zeros(2, 3), torch.zeros(3, 2)),
        (torch.zeros(2, 3), torch.zeros(2, 3, dtype=torch.float64)),
        (torch.zeros(2, 3, dtype=torch.int64), torch.zeros(2, 3, dtype=torch.int64)),
    ],
)
def test_a_pair_the_kernels_cannot_read_is_never_theirs(gate, up):
    assert not runs_gated_product_kernel(gate, up)


@pytest.mark.parametrize("mode", ["0", "1"])
def test_the_mlp_runs_upstreams_forward_off_cuda(monkeypatch, mode):
    apply_muse_glimmer_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"])
    mlp = next(module for module in model.modules() if type(module).__name__ == "MuseGlimmerTextMLP")
    x = torch.randn(2, 5, mlp.gate_proj.in_features, generator=torch.Generator().manual_seed(1))
    monkeypatch.setenv(KNOB, mode)
    assert torch.equal(mlp(x), mlp.down_proj(mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x)))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
