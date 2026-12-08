#!/usr/bin/env python
"""The gate-product kernels on CUDA against an fp64 ``silu(gate) * up``, output and both gradients, no worse than the
eager ops at the same dtype; a swapped pair as the control; then a tiny Muse Glimmer whose MLPs must run them and give
the knob-off loss and gradients through both checkpointing modes."""

import contextlib
import os

import torch
import torch.nn.functional as F

import halo.kernels.gated_product as gated_product_module
from halo.kernels.gated_product import gated_product
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

KNOB = "HALO_MUSE_GLIMMER_GATE_KERNEL"
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3}
STOCK_ERROR_RATIO = 1.5
CONTROL_MARGIN = 10.0
# Off a multiple of the kernels' block, and more than one block.
SHAPE = (3, 41, 157)
MODEL_LOSS_TOL = 1e-5
MODEL_GRAD_TOL = 1e-4


@contextlib.contextmanager
def knob(value: str):
    previous = os.environ.get(KNOB)
    os.environ[KNOB] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(KNOB)
        else:
            os.environ[KNOB] = previous


@contextlib.contextmanager
def counted_launches():
    launches = []
    apply = gated_product_module._GatedProduct.apply

    def spy(gate, up):
        launches.append(tuple(gate.shape))
        return apply(gate, up)

    gated_product_module._GatedProduct.apply = spy
    try:
        yield launches
    finally:
        gated_product_module._GatedProduct.apply = apply


def _eager(gate, up):
    return F.silu(gate) * up


def _vjp(product, gate, up):
    gate, up = gate.detach().clone().requires_grad_(), up.detach().clone().requires_grad_()
    out = product(gate, up)
    cotangent = torch.randn(out.shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")
    return [out.detach(), *torch.autograd.grad(out, (gate, up), cotangent.to(out.dtype))]


def _errors(dtype, product):
    generator = torch.Generator(device="cuda").manual_seed(0)
    gate = (torch.randn(SHAPE, generator=generator, device="cuda") * 3.0).to(dtype)
    up = torch.randn(SHAPE, generator=generator, device="cuda").to(dtype)
    reference = _vjp(_eager, gate.double(), up.double())
    worst = lambda tensors: max(fro_rel_err(t, r) for t, r in zip(tensors, reference, strict=True))  # noqa: E731
    return worst(_vjp(product, gate, up)), worst(_vjp(_eager, gate, up))


def test_kernels_match_fp64_no_worse_than_the_eager_ops(dtype):
    with counted_launches() as launches:
        error, stock_error = _errors(dtype, gated_product)
    assert launches == [SHAPE], "the product fell back to the eager ops"
    assert error <= max(FLOORS[dtype], STOCK_ERROR_RATIO * stock_error), f"{dtype}: {error:.2e} vs {stock_error:.2e}"


def test_a_swapped_pair_fails_the_comparison():
    dtype = torch.bfloat16
    error, stock_error = _errors(dtype, lambda gate, up: gated_product(up, gate))
    assert error > CONTROL_MARGIN * max(FLOORS[dtype], STOCK_ERROR_RATIO * stock_error), f"{error:.2e}"


def _loss_and_grads(model, batch, mode: str, launches_per_mlp: int):
    model.zero_grad()
    torch.manual_seed(7)
    with knob(mode), counted_launches() as launches:
        loss = model(use_cache=False, **batch).loss
        loss.backward()
    mlps = sum(type(module).__name__ == "MuseGlimmerTextMLP" for module in model.modules())
    expected = launches_per_mlp * mlps if mode == "1" else 0
    assert mlps > 0 and len(launches) == expected, f"{len(launches)} of {expected} gate products ran on the kernels"
    return loss.item(), {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def test_model_matches_upstream(reentrant):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).cuda().train()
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
    assert grads.keys() == stock.keys() and any("mlp" in name for name in grads)
    worst = max(fro_rel_err(grads[name], grad) for name, grad in stock.items() if grad.norm() > 0)
    assert worst < MODEL_GRAD_TOL, f"reentrant={reentrant}: {worst:.2e}"


@gpu_test_main(exact_world_size=1, prefix="gated_product_kernel", partial_state=False)
def run(ctx) -> dict:
    apply_muse_glimmer_patches()
    checks: dict[str, bool] = {}
    for dtype in FLOORS:
        record_check(
            checks, f"matches_fp64[{dtype}]", lambda: test_kernels_match_fp64_no_worse_than_the_eager_ops(dtype)
        )
    record_check(checks, "swapped_pair", test_a_swapped_pair_fails_the_comparison)
    for reentrant in (None, True, False):
        record_check(checks, f"model[reentrant={reentrant}]", lambda: test_model_matches_upstream(reentrant))
    return {"checks": checks}


if __name__ == "__main__":
    run()
