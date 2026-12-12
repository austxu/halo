#!/usr/bin/env python
"""PEFT's LoRA ``Linear`` forward with the update accumulated by the ``lora_B`` GEMM: the knob, the outputs and
gradients against PEFT's own forward across input shapes, bias, dropout, scalings and two adapters, every call that
falls back to PEFT's forward, the one-node form whose backward accumulates into the input gradient, and the install."""

import pytest
import torch
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from transformers import Qwen3Config
from transformers.pytorch_utils import Conv1D

from halo.model_loading import model_preparation
from halo.models.lora_update import fusable_adapters, patch_lora_linear_forward, uses_fused_lora_update
from tests.common.numerics import fro_rel_err

KNOB = "HALO_LORA_FUSED_UPDATE"
INPUT_GRADIENT_KNOB = "HALO_LORA_FUSED_INPUT_GRADIENT"
IN, OUT, RANK = 12, 10, 4


@pytest.fixture(autouse=True)
def _installed(monkeypatch):
    patch_lora_linear_forward()
    monkeypatch.delenv(KNOB, raising=False)
    monkeypatch.delenv(INPUT_GRADIENT_KNOB, raising=False)


def _layer(base: nn.Module | None = None, *, alpha: float = 8, dtype=torch.float64, **config) -> LoraLinear:
    torch.manual_seed(0)
    base = nn.Linear(IN, OUT) if base is None else base
    lora_config = LoraConfig(r=RANK, lora_alpha=alpha, **config)
    layer = LoraLinear(base, "default", config=lora_config, r=RANK, lora_alpha=alpha)
    with torch.no_grad():
        layer.lora_B["default"].weight.normal_()
    return layer.to(dtype)


def _input(*lead: int, dtype=torch.float64) -> torch.Tensor:
    return torch.randn(*lead, IN, generator=torch.Generator().manual_seed(1)).to(dtype)


def _pefts(layer: LoraLinear, x: torch.Tensor, **kwargs) -> torch.Tensor:
    return LoraLinear.forward.__wrapped__(layer, x, **kwargs)


def _value_and_grads(forward, layer: LoraLinear, x: torch.Tensor):
    """Seeded alike, so a dropout draws one mask on both paths."""
    torch.manual_seed(2)
    x = x.detach().clone().requires_grad_()
    out = forward(layer, x)
    grads = torch.autograd.grad(out.pow(3).sum(), (x, *layer.parameters()))
    return out, grads


def _accumulates_in_the_gemm(out: torch.Tensor) -> bool:
    """The fused forward returns a view of the rows its in-place GEMM wrote; PEFT's returns a sum."""
    names = [type(node).__name__ for node in (out.grad_fn, out.grad_fn.next_functions[0][0])]
    return names in (["ViewBackward0", "AddmmBackward0"], ["ViewBackward0", "_AdaptedProductBackward"])


def _input_gradient_adds(out: torch.Tensor, x: torch.Tensor) -> int:
    """How many gradients autograd sums for the rows of ``x`` under ``out``: the edges into the node that reshaped
    ``x``, less one."""
    seen, stack, edges = set(), [out.grad_fn], []
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        edges.extend(parent for parent, _ in node.next_functions)
        stack.extend(parent for parent, _ in node.next_functions)
    (rows,) = {node for node in seen if any(getattr(p, "variable", None) is x for p, _ in node.next_functions)}
    return sum(parent is rows for parent in edges) - 1


def test_the_knob_is_on_by_default_and_read_per_call(monkeypatch):
    assert uses_fused_lora_update()
    for value, expected in (("1", True), ("0", False), ("true", True), ("off", False)):
        monkeypatch.setenv(KNOB, value)
        assert uses_fused_lora_update() is expected


@pytest.mark.parametrize("lead", [(), (5,), (2, 5), (2, 3, 5)], ids=["1d", "rows", "batch", "4d"])
@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
@pytest.mark.parametrize("dropout", [0.0, 0.3], ids=["no_dropout", "dropout"])
@pytest.mark.parametrize("alpha", [8, 5], ids=["scaling_2", "scaling_1.25"])
def test_the_fused_forward_matches_pefts(lead, bias, dropout, alpha):
    layer = _layer(nn.Linear(IN, OUT, bias=bias), alpha=alpha, lora_dropout=dropout)
    x = _input(*lead)
    assert fusable_adapters(layer, x, (), {}) == ["default"]
    stock_out, stock_grads = _value_and_grads(_pefts, layer, x)
    fused_out, fused_grads = _value_and_grads(lambda module, t: module(t), layer, x)
    assert _accumulates_in_the_gemm(fused_out) and not _accumulates_in_the_gemm(stock_out)
    assert fused_out.shape == stock_out.shape
    torch.testing.assert_close(fused_out, stock_out, rtol=1e-12, atol=1e-12)
    assert len(fused_grads) == 4 + int(bias)
    for fused_grad, stock_grad in zip(fused_grads, stock_grads, strict=True):
        torch.testing.assert_close(fused_grad, stock_grad, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_in_the_run_dtype_the_fused_forward_is_as_close_to_fp64_as_pefts(dtype):
    """One rounding of the accumulated sum against PEFT's three: the product, its scaling and the sum."""
    reference = _layer(alpha=5, lora_dropout=0.1)
    layer = _layer(alpha=5, lora_dropout=0.1, dtype=dtype)
    with torch.no_grad():
        for exact, rounded in zip(reference.parameters(), layer.parameters(), strict=True):
            exact.copy_(rounded)
    x = _input(2, 5, dtype=dtype)
    exact_out, exact_grads = _value_and_grads(_pefts, reference, x.double())
    stock_out, stock_grads = _value_and_grads(_pefts, layer, x)
    fused_out, fused_grads = _value_and_grads(lambda module, t: module(t), layer, x)
    assert _accumulates_in_the_gemm(fused_out)
    for exact, stock, fused in zip(
        (exact_out, *exact_grads), (stock_out, *stock_grads), (fused_out, *fused_grads), strict=True
    ):
        assert fro_rel_err(fused, exact) <= 1.5 * fro_rel_err(stock, exact) + 1e-7


def _frozen_base_layer(dropout: float) -> LoraLinear:
    layer = _layer(nn.Linear(IN, OUT, bias=False), lora_dropout=dropout)
    layer.base_layer.weight.requires_grad_(False)
    return layer


def _node(out: torch.Tensor) -> str:
    return type(out.grad_fn.next_functions[0][0]).__name__


def _adapter_grads(forward, layer: LoraLinear, x: torch.Tensor, weights: tuple[str, ...] = ("lora_A", "lora_B")):
    torch.manual_seed(2)
    x = x.detach().clone().requires_grad_()
    out = forward(layer, x)
    return out, torch.autograd.grad(out.pow(3).sum(), (x, *(getattr(layer, w)["default"].weight for w in weights)))


def _assert_matches_pefts(layer: LoraLinear, x: torch.Tensor, weights: tuple[str, ...] = ("lora_A", "lora_B")):
    stock_out, stock_grads = _adapter_grads(_pefts, layer, x, weights)
    out, grads = _adapter_grads(lambda module, t: module(t), layer, x, weights)
    torch.testing.assert_close(out, stock_out, rtol=1e-12, atol=1e-12)
    for grad, stock_grad in zip(grads, stock_grads, strict=True):
        torch.testing.assert_close(grad, stock_grad, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dropout", [0.0, 0.3, 1.0])
def test_one_node_gives_the_input_a_single_gradient(monkeypatch, dropout):
    """With one adapter on a frozen base without a bias. The other knob value leaves autograd the sum of two."""
    layer, x = _frozen_base_layer(dropout), _input(2, 5).requires_grad_()
    out = layer(x)
    assert _node(out) == "_AdaptedProductBackward" and _input_gradient_adds(out, x) == 0
    _assert_matches_pefts(layer, x)
    monkeypatch.setenv(INPUT_GRADIENT_KNOB, "0")
    out = layer(x)
    assert _node(out) == "AddmmBackward0" and _input_gradient_adds(out, x) == 1
    _assert_matches_pefts(layer, x)


@pytest.mark.parametrize("name", ["base_layer", "lora_A", "lora_B", "lora_dropout"])
def test_hooked_projections_keep_pefts_forward(name):
    layer = _frozen_base_layer(0.0)
    module = getattr(layer, name)
    if name != "base_layer":
        module = module["default"]
    module.register_forward_hook(lambda _, inputs, out: out * 2)
    x = _input(2, 5)
    _assert_matches_pefts(layer, x)
    assert not fusable_adapters(layer, x, (), {})


def test_one_node_without_its_mask_fails_the_comparison(monkeypatch):
    backward = torch.ops.aten.native_dropout_backward
    monkeypatch.setattr(torch.ops.aten, "native_dropout_backward", lambda grad, mask, scale: grad * scale)
    with pytest.raises(AssertionError):
        _assert_matches_pefts(_frozen_base_layer(0.3), _input(2, 5))
    monkeypatch.setattr(torch.ops.aten, "native_dropout_backward", backward)
    _assert_matches_pefts(_frozen_base_layer(0.3), _input(2, 5))


def test_one_node_in_eval_mode_draws_nothing():
    layer, x = _frozen_base_layer(0.3).eval(), _input(2, 5).requires_grad_()
    state = torch.get_rng_state()
    out = layer(x)
    assert torch.equal(torch.get_rng_state(), state) and _node(out) == "_AdaptedProductBackward"
    _assert_matches_pefts(layer, x)


def test_one_node_with_a_frozen_adapter_weight_returns_no_gradient_for_it():
    layer = _frozen_base_layer(0.3)
    layer.lora_A["default"].weight.requires_grad_(False)
    assert _node(layer(_input(2, 5).requires_grad_())) == "_AdaptedProductBackward"
    _assert_matches_pefts(layer, _input(2, 5), weights=("lora_B",))


class _Scaled(nn.Dropout):
    pass


@pytest.mark.parametrize("case", ["base-bias", "trainable-base", "dropout-subclass", "knob-off"])
def test_a_layer_one_node_does_not_take_keeps_the_addmm_form(monkeypatch, case):
    layer = _layer(nn.Linear(IN, OUT, bias=case == "base-bias"), lora_dropout=0.3)
    layer.base_layer.weight.requires_grad_(case == "trainable-base")
    if case == "dropout-subclass":
        layer.lora_dropout["default"] = _Scaled(0.3)
    elif case == "knob-off":
        monkeypatch.setenv(INPUT_GRADIENT_KNOB, "0")
    assert _node(layer(_input(2, 5).requires_grad_())) == "AddmmBackward0"


def test_every_active_adapter_is_accumulated():
    layer = _layer(lora_dropout=0.2)
    layer.update_layer("second", RANK, lora_alpha=3, config=LoraConfig(r=RANK, lora_alpha=3))
    with torch.no_grad():
        layer.lora_B["second"].weight.normal_()
    layer.double().set_adapter(["default", "second"])
    x = _input(2, 5)
    assert fusable_adapters(layer, x, (), {}) == ["default", "second"]
    stock_out, stock_grads = _value_and_grads(_pefts, layer, x)
    fused_out, fused_grads = _value_and_grads(lambda module, t: module(t), layer, x)
    assert _accumulates_in_the_gemm(fused_out)
    torch.testing.assert_close(fused_out, stock_out, rtol=1e-12, atol=1e-12)
    for fused_grad, stock_grad in zip(fused_grads, stock_grads, strict=True):
        torch.testing.assert_close(fused_grad, stock_grad, rtol=1e-12, atol=1e-12)


def test_a_dropped_scaling_fails_the_comparison(monkeypatch):
    addmm_ = torch.Tensor.addmm_
    monkeypatch.setattr(torch.Tensor, "addmm_", lambda self, mat1, mat2, alpha=1: addmm_(self, mat1, mat2))
    layer, x = _layer(), _input(2, 5)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(layer(x), _pefts(layer, x), rtol=1e-12, atol=1e-12)


def test_the_fused_forward_leaves_its_input_and_the_base_weight_alone():
    layer, x = _layer(), _input(2, 5)
    before = x.clone(), layer.base_layer.weight.detach().clone()
    layer(x)
    assert torch.equal(x, before[0]) and torch.equal(layer.base_layer.weight, before[1])


class _SubclassedLinear(nn.Linear):
    pass


def _disabled(layer):
    layer.enable_adapters(False)


def _merged(layer):
    layer.merge()


def _inactive(layer):
    layer.set_adapter([])


@pytest.mark.parametrize(
    ("build", "mutate"),
    [
        (lambda: _layer(), _disabled),
        (lambda: _layer(), _merged),
        (lambda: _layer(), _inactive),
        (lambda: _layer(use_dora=True), None),
        (lambda: _layer(lora_bias=True), None),
        (lambda: _layer(_SubclassedLinear(IN, OUT)), None),
        (lambda: _layer(Conv1D(OUT, IN), fan_in_fan_out=True), None),
    ],
    ids=["disabled", "merged", "no-active-adapter", "dora", "lora-bias", "linear-subclass", "conv1d"],
)
def test_a_layer_the_fused_forward_does_not_take_runs_pefts(monkeypatch, build, mutate):
    layer = build()
    if mutate is not None:
        mutate(layer)
    x = _input(2, 5)
    assert fusable_adapters(layer, x, (), {}) == []
    monkeypatch.setattr(torch.Tensor, "addmm_", lambda *_, **__: pytest.fail("the fused forward took the call"))
    assert torch.equal(layer(x), _pefts(layer, x))


def test_a_call_the_fused_forward_does_not_take_runs_pefts(monkeypatch):
    layer, x = _layer(), _input(2, 5)
    names = ["default", "__base__"]
    assert fusable_adapters(layer, x, (), {"adapter_names": names}) == []
    assert fusable_adapters(layer, x.float(), (), {}) == [], "an input of another dtype than the weights"
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert fusable_adapters(layer, x, (), {}) == [], "an autocast region that casts the GEMMs away from the input"
    bf16_layer, bf16_x = _layer(dtype=torch.bfloat16), _input(2, 5, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert fusable_adapters(bf16_layer, bf16_x, (), {}) == ["default"]
        fused = bf16_layer(bf16_x)
        assert _accumulates_in_the_gemm(fused) and fused.dtype == torch.bfloat16
    monkeypatch.setenv(KNOB, "0")
    assert fusable_adapters(layer, x, (), {}) == []
    monkeypatch.setattr(torch.Tensor, "addmm_", lambda *_, **__: pytest.fail("the fused forward took the call"))
    assert torch.equal(layer(x), _pefts(layer, x))
    assert torch.equal(layer(x, adapter_names=names), _pefts(layer, x, adapter_names=names))


def test_loading_any_model_installs_the_fused_forward(monkeypatch):
    installs = []
    monkeypatch.setattr(model_preparation, "patch_lora_linear_forward", lambda: installs.append(True))
    model_preparation.apply_family_patches(Qwen3Config(), None)
    assert installs == [True]


def test_install_is_idempotent_and_leaves_one_wrapper():
    forward = LoraLinear.forward
    patch_lora_linear_forward()
    assert LoraLinear.forward is forward
    assert not hasattr(forward.__wrapped__, "__wrapped__")


def test_a_moved_upstream_signature_fails_install(monkeypatch):
    def forward(self, x, adapter_names=None):
        """The forward of a release that takes other arguments."""

    monkeypatch.setattr(LoraLinear, "forward", forward)
    with pytest.raises(RuntimeError, match="forward takes"):
        patch_lora_linear_forward()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
