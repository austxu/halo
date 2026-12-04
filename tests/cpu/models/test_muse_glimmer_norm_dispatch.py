#!/usr/bin/env python
"""When Muse Glimmer's norms run on the grouped RMS-norm kernels and what the kernel path computes, with the kernel
replaced by its eager form: the knob, the calls that fall back to upstream's forward, the wiring of the sandwich norm
and of the query and key norm against upstream's arithmetic, the variants the warm-up compiles, and the install. The
kernels themselves run in ``tests/gpu/kernels/test_muse_glimmer_norm_kernels.py``."""

import pytest
import torch
from transformers import MuseGlimmerConfig, Qwen3Config
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.model_loading import model_preparation
from halo.models import kernel_warmups
from halo.models.families import muse_glimmer
from halo.models.families.muse_glimmer import (
    apply_muse_glimmer_patches,
    is_qk_norm_fusable,
    is_sandwich_norm_fusable,
    norm_kernel_layouts,
    uses_norm_kernels,
    warm_gate_kernels,
    warm_norm_kernels,
    warm_rotary_kernels,
)
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

KNOB = "HALO_MUSE_GLIMMER_NORM_KERNELS"
HIDDEN, HEADS, HEAD_DIM, TOKENS = 24, 4, 6, 5


class _CudaTensor(torch.Tensor):
    """A CPU tensor that reports CUDA, for the predicates."""

    @property
    def is_cuda(self) -> bool:
        return True


@pytest.fixture(autouse=True)
def _installed(monkeypatch):
    apply_muse_glimmer_patches()
    monkeypatch.delenv(KNOB, raising=False)
    monkeypatch.setattr(muse_glimmer, "_warned_fallbacks", set())


@pytest.fixture
def sandwich():
    torch.manual_seed(0)
    norm = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(HIDDEN, eps=1e-5)
    with torch.no_grad():
        norm.weight.normal_(std=0.3)
    return norm


@pytest.fixture
def qk():
    return modeling_muse_glimmer.MuseGlimmerRMSNorm(eps=1e-5, with_scale=False)


def _stream(dtype=torch.float32, width: int = HIDDEN) -> torch.Tensor:
    return torch.randn(2, TOKENS, width, generator=torch.Generator().manual_seed(1)).to(dtype)


def _heads(projection: torch.Tensor) -> torch.Tensor:
    """The attention's view of a ``[batch, tokens, heads * head_dim]`` projection."""
    return projection.view(*projection.shape[:2], HEADS, HEAD_DIM).transpose(1, 2)


def _on_cuda(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.as_subclass(_CudaTensor)


def test_the_knob_is_on_by_default_and_read_per_call(monkeypatch):
    assert uses_norm_kernels()
    for value, expected in (("1", True), ("0", False), ("true", True), ("off", False)):
        monkeypatch.setenv(KNOB, value)
        assert uses_norm_kernels() is expected


def _fp64_weight(norm):
    norm.double()


class _ShardedParameter(torch.nn.Parameter):
    """Stands in for a DTensor parameter: a parameter that is not a plain one."""


def _wrapped_weight(norm):
    norm.weight = _ShardedParameter(norm.weight.detach())


@pytest.mark.parametrize(
    ("mutate", "x", "reason"),
    [
        (lambda norm: None, _stream(), "off CUDA"),
        (lambda norm: None, _on_cuda(_stream()[:0]), "empty input"),
        (_wrapped_weight, _on_cuda(_stream()), "not a plain tensor"),
        (_fp64_weight, _on_cuda(_stream(torch.float64)), "torch.float64 weight"),
        (lambda norm: None, _on_cuda(_stream(torch.bfloat16)), "torch.bfloat16 activations on a torch.float32 weight"),
        (lambda norm: None, _on_cuda(_stream(width=HIDDEN + 8)), f"width {HIDDEN + 8}"),
    ],
    ids=["cpu-input", "empty-input", "wrapped-weight", "fp64", "dtype-mismatch", "width"],
)
def test_every_sandwich_call_the_kernels_cannot_run_names_its_reason(sandwich, mutate, x, reason):
    mutate(sandwich)
    assert reason in muse_glimmer._unfusable_reason(sandwich, x)
    assert not is_sandwich_norm_fusable(sandwich, x)


def test_a_sandwich_call_the_kernels_run_follows_the_knob(sandwich, monkeypatch):
    x = _on_cuda(_stream())
    assert muse_glimmer._unfusable_reason(sandwich, x) is None
    assert is_sandwich_norm_fusable(sandwich, x)
    sandwich.weight.requires_grad_(False)
    assert is_sandwich_norm_fusable(sandwich, x), "a frozen weight runs on the kernels too"
    monkeypatch.setenv(KNOB, "0")
    assert not is_sandwich_norm_fusable(sandwich, x)


def test_only_an_unexpected_fallback_is_logged_and_once(sandwich, caplog):
    with caplog.at_level("WARNING", logger=muse_glimmer.logger.name):
        is_sandwich_norm_fusable(sandwich, _stream())
        assert not caplog.records, "a CPU call is an expected fallback"
        for _ in range(2):
            is_sandwich_norm_fusable(sandwich, _on_cuda(_stream(torch.bfloat16)))
    assert len(caplog.records) == 1 and "upstream's forward" in caplog.records[0].getMessage()


def test_the_query_and_key_norm_runs_only_on_the_attentions_view(qk, monkeypatch):
    projection = _on_cuda(_stream())
    assert is_qk_norm_fusable(qk, _heads(projection))
    assert not is_qk_norm_fusable(qk, _heads(_stream())), "off CUDA"
    assert not is_qk_norm_fusable(qk, projection), "three dimensions: the embedding norms"
    assert not is_qk_norm_fusable(qk, _heads(projection).contiguous()), "a token's heads are no contiguous row"
    assert not is_qk_norm_fusable(qk, _heads(_on_cuda(_stream(torch.float64)))), (
        "a dtype the warm-up compiles nothing for"
    )
    assert not is_qk_norm_fusable(qk, _heads(projection)[:, :, :0]), "empty input"
    scaled = modeling_muse_glimmer.MuseGlimmerRMSNorm(HEAD_DIM, eps=1e-5)
    assert not is_qk_norm_fusable(scaled, _heads(projection)), "a norm with a weight"
    monkeypatch.setenv(KNOB, "0")
    assert not is_qk_norm_fusable(qk, _heads(projection))


def _reference_norm(x, weight, eps, groups):
    grouped = x.float().view(x.shape[0], groups, -1)
    normed = grouped * torch.rsqrt(grouped.pow(2).mean(-1, keepdim=True) + eps) * (1 + weight.float().view(groups, -1))
    return normed.reshape_as(x).to(x.dtype)


@pytest.fixture
def eager_kernel(monkeypatch):
    """The kernel entry point as its eager form, recorded, with every call deemed one the kernels run."""
    calls = []

    def run(x, weight, eps, groups):
        calls.append((tuple(x.shape), groups))
        return _reference_norm(x, weight, eps, groups)

    monkeypatch.setattr(muse_glimmer, "_unfusable_reason", lambda *_: None)
    monkeypatch.setattr(muse_glimmer, "is_qk_norm_fusable", lambda *_: True)
    monkeypatch.setattr(muse_glimmer, "grouped_rms_norm", run)
    return calls


def _value_and_grad(forward, module, leaf, view=lambda t: t):
    leaf = leaf.detach().clone().requires_grad_()
    out = forward(module, view(leaf))
    out.pow(3).sum().backward()
    return out.detach(), leaf.grad


def test_the_sandwich_kernel_path_computes_upstreams_arithmetic(sandwich, eager_kernel):
    upstream = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward.__wrapped__
    x = _stream()
    stock = _value_and_grad(upstream, sandwich, x)
    assert not eager_kernel
    fused = _value_and_grad(lambda module, t: module(t), sandwich, x)
    assert eager_kernel == [((2 * TOKENS, HIDDEN), 1)]
    for fused_value, stock_value in zip(fused, stock, strict=True):
        torch.testing.assert_close(fused_value, stock_value, rtol=1e-5, atol=1e-6)


def test_the_query_and_key_kernel_path_computes_upstreams_arithmetic(qk, eager_kernel):
    upstream = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward.__wrapped__
    projection = _stream()
    stock = _value_and_grad(upstream, qk, projection, _heads)
    fused = _value_and_grad(lambda module, t: module(t), qk, projection, _heads)
    assert eager_kernel == [((2 * TOKENS * HEADS, HEAD_DIM), 1)], "one row a head of a token"
    assert fused[0].shape == (2, HEADS, TOKENS, HEAD_DIM)
    for fused_value, stock_value in zip(fused, stock, strict=True):
        torch.testing.assert_close(fused_value, stock_value, rtol=1e-5, atol=1e-6)


def test_a_norm_over_a_tokens_whole_row_fails_the_comparison(qk, eager_kernel, monkeypatch):
    def over_all_heads(x, weight, eps, groups):
        return _reference_norm(x.view(-1, HEADS * HEAD_DIM), weight.repeat(HEADS), eps, 1).view_as(x)

    monkeypatch.setattr(muse_glimmer, "grouped_rms_norm", over_all_heads)
    upstream = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward.__wrapped__
    states = _heads(_stream())
    with pytest.raises(AssertionError):
        torch.testing.assert_close(qk(states), upstream(qk, states), rtol=1e-5, atol=1e-6)


def test_off_the_kernels_each_norm_returns_upstreams_bits(sandwich, qk, monkeypatch):
    monkeypatch.setattr(muse_glimmer, "grouped_rms_norm", lambda *_: pytest.fail("the kernel ran a CPU call"))
    x, states = _stream(), _heads(_stream())
    assert torch.equal(
        sandwich(x), modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward.__wrapped__(sandwich, x)
    )
    assert torch.equal(qk(states), modeling_muse_glimmer.MuseGlimmerRMSNorm.forward.__wrapped__(qk, states))


def test_the_warm_up_covers_each_variant_the_models_norms_run():
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"])
    text = model.config.text_config
    device, fp32, bf16 = torch.device("cpu"), torch.float32, torch.bfloat16
    attention = next(m for m in model.modules() if isinstance(m, modeling_muse_glimmer.MuseGlimmerTextAttention))
    eps, head_dim = text.rms_norm_eps, attention.head_dim
    assert text.post_norm_eps != eps, "the tiny model would cover one sandwich norm epsilon"
    sandwich_eps = (eps, text.post_norm_eps)
    # An fp32 projection hands its norm fp32, or bf16 under autocast; a bf16 one hands bf16 alone.
    expected = {(device, fp32, text.hidden_size, norm_eps) for norm_eps in sandwich_eps}
    assert norm_kernel_layouts(model) == expected | {(device, fp32, head_dim, eps), (device, bf16, head_dim, eps)}
    expected = {(device, bf16, text.hidden_size, norm_eps) for norm_eps in sandwich_eps}
    assert norm_kernel_layouts(model.to(bf16)) == expected | {(device, bf16, head_dim, eps)}


def test_the_warm_up_compiles_nothing_off_cuda(monkeypatch):
    monkeypatch.setattr(muse_glimmer, "grouped_rms_norm", lambda *_: pytest.fail("the warm-up ran a kernel on CPU"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    warm_norm_kernels(tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]))


def test_loading_the_family_and_no_other_applies_the_patches(monkeypatch):
    applied = []
    monkeypatch.setattr(model_preparation, "apply_muse_glimmer_patches", lambda: applied.append("muse_glimmer"))
    model_preparation.apply_family_patches(Qwen3Config(), None)
    assert applied == []
    model_preparation.apply_family_patches(MuseGlimmerConfig(), None)
    assert applied == ["muse_glimmer"]


def test_the_patches_register_each_warm_up_once_even_when_already_installed(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    apply_muse_glimmer_patches()
    apply_muse_glimmer_patches()
    assert kernel_warmups._warmups == [warm_norm_kernels, warm_gate_kernels, warm_rotary_kernels]


def test_install_is_idempotent_and_leaves_one_wrapper():
    for cls in (
        modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm,
        modeling_muse_glimmer.MuseGlimmerRMSNorm,
        modeling_muse_glimmer.MuseGlimmerTextMLP,
    ):
        forward = cls.forward
        apply_muse_glimmer_patches()
        assert cls.forward is forward
        assert not hasattr(forward.__wrapped__, "__wrapped__")


class _MovedForward(modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm):
    def forward(self, x, mask):
        """The norm of a release that takes another input."""


def test_a_moved_upstream_signature_fails_install(monkeypatch):
    monkeypatch.setattr(modeling_muse_glimmer, "MuseGlimmerTextCenteredRMSNorm", _MovedForward)
    with pytest.raises(RuntimeError, match="_MovedForward.forward takes"):
        apply_muse_glimmer_patches()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
