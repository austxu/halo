#!/usr/bin/env python
"""The fused LoRA update on CUDA against an fp64 copy of PEFT's forward and PEFT's own, forward and backward, in bf16
and fp32 and under autocast, then a tiny Muse Glimmer with adapters on every projection, the knob on and off, through
both checkpointing modes, and that model under a plan that replays its frozen GEMMs. Each runs with the one-node form
of ``HALO_LORA_FUSED_INPUT_GRADIENT`` and without it."""

import contextlib
import copy
import os

import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn

import halo.models.gradient_checkpointing as gradient_checkpointing
import halo.models.lora_update as lora_update
from halo.models.gradient_checkpointing import DeviceMemory, RecomputePlan, enable_scoped_gradient_checkpointing
from halo.models.lora_update import patch_lora_linear_forward
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

KNOB = "HALO_LORA_FUSED_UPDATE"
INPUT_GRADIENT_KNOB = "HALO_LORA_FUSED_INPUT_GRADIENT"
# A fused output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what PEFT's forward loses at the same
# dtype against fp64, whichever is larger.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3}
STOCK_ERROR_RATIO = 1.5
# What a wrongly accumulated update must miss the same bound by.
CONTROL_MARGIN = 10.0
# In and out features of the reference row's projections, cut eight-fold, and one pair off a multiple of 8.
SHAPES = ((832, 512), (832, 32), (832, 2496), (2496, 832), (301, 77))
RANK, ALPHA = 64, 128
MODEL_LOSS_TOL = 1e-5
MODEL_GRAD_TOL = 1e-4
_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@contextlib.contextmanager
def knob(value: str, name: str = KNOB):
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name)
        else:
            os.environ[name] = previous


@contextlib.contextmanager
def counted_accumulations(alpha_scale: float = 1.0):
    """Count the in-place GEMMs the fused forward runs, each of which names its ``alpha``; ``alpha_scale`` off 1 is
    the negative control's wrong scaling."""
    addmm_ = torch.Tensor.addmm_
    calls = []

    def spy(self, mat1, mat2, *, alpha=None):
        if alpha is None:
            return addmm_(self, mat1, mat2)
        calls.append(alpha)
        return addmm_(self, mat1, mat2, alpha=alpha * alpha_scale)

    torch.Tensor.addmm_ = spy
    try:
        yield calls
    finally:
        torch.Tensor.addmm_ = addmm_


@contextlib.contextmanager
def counted_replays():
    """The forwards that hold a replay slot, first pass and recompute alike, on either node."""
    forwards = lora_update._ReplayedUpdate.forward, lora_update._AdaptedProduct.forward
    calls = []

    def spy(forward):
        def counted(ctx, *args):
            calls.extend([1] * (args[-1] is not None))
            return forward(ctx, *args)

        return staticmethod(counted)

    lora_update._ReplayedUpdate.forward, lora_update._AdaptedProduct.forward = map(spy, forwards)
    try:
        yield calls
    finally:
        lora_update._ReplayedUpdate.forward, lora_update._AdaptedProduct.forward = map(staticmethod, forwards)


def _layer(in_features: int, out_features: int, dtype: torch.dtype, dropout: float) -> LoraLinear:
    torch.manual_seed(in_features + out_features)
    config = LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=dropout)
    layer = LoraLinear(
        nn.Linear(in_features, out_features, bias=False), "default", config=config, r=RANK, lora_alpha=ALPHA
    )
    with torch.no_grad():
        layer.base_layer.weight.normal_(std=0.02).requires_grad_(False)
        layer.lora_B["default"].weight.normal_(std=0.02)
    return layer.cuda().to(dtype)


def _vjp(layer: LoraLinear, x: torch.Tensor, mode: str, autocast: bool = False) -> list[torch.Tensor]:
    """Output and gradients of the input and both adapter weights for a fixed cotangent, the dropout seeded alike."""
    torch.manual_seed(7)
    x = x.detach().clone().requires_grad_()
    with knob(mode), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        out = layer(x)
    cotangent = torch.randn(out.shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")
    weights = (layer.lora_A["default"].weight, layer.lora_B["default"].weight)
    return [out.detach(), *torch.autograd.grad(out, (x, *weights), cotangent.to(out.dtype))]


def _errors(layer: LoraLinear, x: torch.Tensor, autocast: bool = False) -> tuple[float, float]:
    """The worst error of the fused forward and of PEFT's against the fp64 copy; the fused forward must have run."""
    reference = _vjp(copy.deepcopy(layer).double(), x.double(), "0")
    stock = _vjp(layer, x, "0", autocast)
    with counted_accumulations() as calls:
        fused = _vjp(layer, x, "1", autocast)
    assert calls == [layer.scaling["default"]], "the fused forward fell back to PEFT's"
    worst = lambda tensors: max(fro_rel_err(t, r) for t, r in zip(tensors, reference, strict=True))  # noqa: E731
    return worst(fused), worst(stock)


def _input(rows: tuple[int, ...], features: int, dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(3)
    return torch.randn(*rows, features, generator=generator, device="cuda").to(dtype)


def test_fused_matches_fp64_no_worse_than_peft(dtype):
    for in_features, out_features in SHAPES:
        for dropout in (0.0, 0.05):
            for rows in ((1, 1), (2, 130)):
                layer = _layer(in_features, out_features, dtype, dropout)
                error, stock_error = _errors(layer, _input(rows, in_features, dtype))
                label = f"{dtype} {in_features}->{out_features} dropout {dropout} rows {rows}"
                assert error <= max(FLOORS[dtype], STOCK_ERROR_RATIO * stock_error), f"{label}: {error:.2e}"


def test_bf16_weights_under_bf16_autocast_are_fused():
    """The reference row's regime: bf16 weights inside the trainer's bf16 autocast."""
    layer = _layer(832, 512, torch.bfloat16, 0.05)
    error, stock_error = _errors(layer, _input((2, 130), 832, torch.bfloat16), autocast=True)
    assert error <= max(FLOORS[torch.bfloat16], STOCK_ERROR_RATIO * stock_error), f"{error:.2e}"


def test_fp32_weights_under_bf16_autocast_run_pefts_forward():
    """Autocast would run the base GEMM in bf16 and hand the in-place GEMM fp32 operands."""
    layer, x = _layer(832, 512, torch.float32, 0.0), _input((2, 130), 832, torch.float32)
    with counted_accumulations() as calls:
        fused, stock = _vjp(layer, x, "1", autocast=True), _vjp(layer, x, "0", autocast=True)
    assert not calls
    assert all(torch.equal(a, b) for a, b in zip(fused, stock, strict=True))


def test_one_node_draws_the_mask_of_the_stock_dropout():
    """Bit for bit at the run's dtype, where a second draw or another generator call would move every later mask."""
    layer, x = _layer(832, 512, torch.bfloat16, 0.05), _input((2, 130), 832, torch.bfloat16)
    low_ranks = []
    handle = layer.lora_A["default"].register_forward_hook(
        lambda module, args, output: low_ranks.append(output.detach())
    )
    torch.manual_seed(7)
    with knob("0", INPUT_GRADIENT_KNOB):
        layer(x)
    handle.remove()
    torch.manual_seed(7)
    out = layer(x.requires_grad_())
    node = out.grad_fn.next_functions[0][0]
    assert type(node).__name__ == "_AdaptedProductBackward", type(node).__name__
    assert torch.equal(node.saved_tensors[2], low_ranks[0])
    torch.manual_seed(7)
    with knob("0", INPUT_GRADIENT_KNOB):
        layer(x)
    after_stock = torch.rand(4, device="cuda")
    torch.manual_seed(7)
    layer(x)
    assert torch.equal(torch.rand(4, device="cuda"), after_stock)


def test_a_wrong_scaling_fails_the_comparison():
    dtype = torch.bfloat16
    layer, x = _layer(832, 512, dtype, 0.0), _input((2, 130), 832, dtype)
    reference = _vjp(copy.deepcopy(layer).double(), x.double(), "0")
    with counted_accumulations(alpha_scale=0.5):
        wrong = _vjp(layer, x, "1")
    stock = _vjp(layer, x, "0")
    stock_error = max(fro_rel_err(t, r) for t, r in zip(stock, reference, strict=True))
    error = max(fro_rel_err(t, r) for t, r in zip(wrong, reference, strict=True))
    assert error > CONTROL_MARGIN * max(FLOORS[dtype], STOCK_ERROR_RATIO * stock_error), f"{error:.2e}"


def _lora_model() -> nn.Module:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"])
    targets = [
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and "language_model" in name and name.endswith(_LORA_TARGETS)
    ]
    torch.manual_seed(3)
    peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, target_modules=targets))
    with torch.no_grad():
        for name, parameter in peft_model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.02)
    return peft_model.cuda().train()


def _loss_and_grads(model: nn.Module, batch: dict, mode: str, forwards: int):
    """Loss and gradients of one step. In mode ``1`` every adapted projection must have accumulated its update in each
    of the step's ``forwards`` runs of a layer, so a silent fallback cannot make the modes agree."""
    model.zero_grad()
    torch.manual_seed(7)
    with knob(mode), counted_accumulations() as calls:
        loss = model(use_cache=False, **batch).loss
        loss.backward()
    adapted = sum(isinstance(module, LoraLinear) for module in model.modules())
    expected = forwards * adapted if mode == "1" else 0
    assert adapted > 0 and len(calls) == expected, f"{len(calls)} of {expected} projections accumulated their update"
    return loss.item(), {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def test_model_matches_peft(reentrant):
    model = _lora_model()
    generator = torch.Generator().manual_seed(5)
    input_ids = torch.randint(5, model.config.text_config.vocab_size, (2, 19), generator=generator).cuda()
    batch = {"input_ids": input_ids, "labels": input_ids.clone()}
    forwards = 1
    if reentrant is not None:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
        model.train()
        forwards = 2
    stock_loss, stock = _loss_and_grads(model, batch, "0", forwards)
    loss, grads = _loss_and_grads(model, batch, "1", forwards)
    assert abs(loss - stock_loss) <= MODEL_LOSS_TOL * abs(stock_loss), (loss, stock_loss)
    assert grads.keys() == stock.keys() and any("lora_A" in name for name in grads)
    worst = max(fro_rel_err(grads[name], grad) for name, grad in stock.items() if grad.norm() > 0)
    assert worst < MODEL_GRAD_TOL, f"reentrant={reentrant}: {worst:.2e}"


def test_a_replayed_update_matches_the_recomputed_one(reentrant):
    """A plan with room for everything: its second step replays every frozen GEMM and keeps one layer."""
    model = _lora_model()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    model.train()
    generator = torch.Generator().manual_seed(5)
    input_ids = torch.randint(5, model.config.text_config.vocab_size, (2, 19), generator=generator).cuda()
    batch = {"input_ids": input_ids, "labels": input_ids.clone()}
    stock_loss, stock = _loss_and_grads(model, batch, "1", forwards=2)
    plan = RecomputePlan(lambda device, restart_peak: DeviceMemory(0, 0, 1 << 40, 1 << 40))
    previous, gradient_checkpointing.recompute_plan = gradient_checkpointing.recompute_plan, plan
    try:
        for _ in range(2):
            plan.begin_step(input_ids.numel(), input_ids.device)
            with counted_replays() as replays:
                model.zero_grad()
                torch.manual_seed(7)
                loss = model(use_cache=False, **batch).loss
                loss.backward()
            plan.end_step()
    finally:
        gradient_checkpointing.recompute_plan = previous
    adapted = sum(isinstance(module, LoraLinear) for module in model.modules())
    assert plan.kept_layers == 1 and 0 < len(replays) < 2 * adapted, f"{len(replays)} replayed forwards"
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    assert abs(loss.item() - stock_loss) <= MODEL_LOSS_TOL * abs(stock_loss), (loss.item(), stock_loss)
    assert grads.keys() == stock.keys()
    worst = max(fro_rel_err(grads[name], grad) for name, grad in stock.items() if grad.norm() > 0)
    assert worst < MODEL_GRAD_TOL, f"reentrant={reentrant}: {worst:.2e}"


@gpu_test_main(exact_world_size=1, prefix="lora_fused_update", partial_state=False)
def run(ctx) -> dict:
    patch_lora_linear_forward()
    checks: dict[str, bool] = {}

    def in_form(form, test, *args):
        with knob(form, INPUT_GRADIENT_KNOB):
            test(*args)

    for form in ("1", "0"):
        for dtype in FLOORS:
            record_check(
                checks,
                f"matches_fp64[{dtype},one_node={form}]",
                lambda: in_form(form, test_fused_matches_fp64_no_worse_than_peft, dtype),
            )
    record_check(checks, "bf16_autocast", test_bf16_weights_under_bf16_autocast_are_fused)
    record_check(checks, "fp32_under_bf16_autocast", test_fp32_weights_under_bf16_autocast_run_pefts_forward)
    record_check(checks, "wrong_scaling", test_a_wrong_scaling_fails_the_comparison)
    record_check(checks, "one_node_mask", test_one_node_draws_the_mask_of_the_stock_dropout)

    for form in ("1", "0"):
        for reentrant in (None, True, False):
            record_check(
                checks,
                f"model[reentrant={reentrant},one_node={form}]",
                lambda: in_form(form, test_model_matches_peft, reentrant),
            )
        for reentrant in (True, False):
            record_check(
                checks,
                f"replayed[reentrant={reentrant},one_node={form}]",
                lambda: in_form(form, test_a_replayed_update_matches_the_recomputed_one, reentrant),
            )
    return {"checks": checks}


if __name__ == "__main__":
    run()
