#!/usr/bin/env python
"""The rotary kernels on CUDA against upstream's eager ops, output and gradient bit for bit, over one table row per
batch row and one shared by the batch; swapped tables as the control; then a tiny Muse Glimmer whose attentions must
run them and give the knob-off loss and gradients through both checkpointing modes."""

import contextlib
import os

import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer

import halo.kernels.rotary_embedding as rotary_module
from halo.kernels.rotary_embedding import KERNEL_DTYPES, rotary_embedding, runs_rotary_kernel
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

KNOB = "HALO_MUSE_GLIMMER_ROTARY_KERNEL"
# More pairs than one program covers, and a count off a multiple of its block.
BATCH, HEADS, TOKENS, HEAD_DIM = 3, 5, 41, 14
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
    launch = rotary_module._launch

    def spy(states, cos, sin, sign):
        launches.append(sign)
        return launch(states, cos, sin, sign)

    rotary_module._launch = spy
    try:
        yield launches
    finally:
        rotary_module._launch = launch


def _eager(states, cos, sin):
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return (states * cos) + (modeling_muse_glimmer.rotate_half(states) * sin)


def _vjp(embed, states, cos, sin):
    states = states.detach().clone().requires_grad_()
    out = embed(states, cos, sin)
    cotangent = torch.randn(out.shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")
    return out.detach(), torch.autograd.grad(out, states, cotangent.to(out.dtype))[0]


def _inputs(dtype: torch.dtype, table_rows: int):
    generator = torch.Generator(device="cuda").manual_seed(0)
    states = torch.randn(BATCH, TOKENS, HEADS, HEAD_DIM, generator=generator, device="cuda").to(dtype).transpose(1, 2)
    angles = torch.randn(table_rows, TOKENS, HEAD_DIM, generator=generator, device="cuda") * 3.0
    return states, angles.cos().to(dtype), angles.sin().to(dtype)


def test_kernels_are_the_eager_ops_bit_for_bit(dtype, table_rows):
    states, cos, sin = _inputs(dtype, table_rows)
    assert runs_rotary_kernel(states, cos, sin)
    with counted_launches() as launches:
        out, grad = _vjp(rotary_embedding, states, cos, sin)
    assert launches == [1, -1]
    stock_out, stock_grad = _vjp(_eager, states, cos, sin)
    assert stock_out.abs().sum() > 0 and stock_grad.abs().sum() > 0
    assert torch.equal(out, stock_out), f"output off by {fro_rel_err(out.float(), stock_out.float()):.2e}"
    assert torch.equal(grad, stock_grad), f"gradient off by {fro_rel_err(grad.float(), stock_grad.float()):.2e}"


def test_swapped_tables_fail_the_comparison():
    states, cos, sin = _inputs(torch.bfloat16, BATCH)
    out, grad = _vjp(lambda s, c, n: rotary_embedding(s, n, c), states, cos, sin)
    stock_out, stock_grad = _vjp(_eager, states, cos, sin)
    assert not torch.equal(out, stock_out) and not torch.equal(grad, stock_grad)
    # A forward run as its own backward, the rotation's sign flipped.
    flipped = rotary_module._launch(states, cos, sin, -1)
    assert not torch.equal(flipped, stock_out)


def _loss_and_grads(model, batch, mode: str, forwards: int):
    model.zero_grad()
    torch.manual_seed(7)
    with knob(mode), counted_launches() as launches:
        loss = model(use_cache=False, **batch).loss
        loss.backward()
    rotated = sum(type(module).__name__ == "MuseGlimmerTextAttention" for module in model.modules())
    # Query and key, each forward and once backward.
    expected = 2 * (forwards + 1) * rotated if mode == "1" else 0
    assert rotated > 0 and len(launches) <= expected, f"{len(launches)} launches for {rotated} attentions"
    assert (len(launches) > 0) == (mode == "1"), f"{len(launches)} launches with the knob at {mode}"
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
    assert grads.keys() == stock.keys() and any("q_proj" in name for name in grads)
    worst = max(fro_rel_err(grads[name], grad) for name, grad in stock.items() if grad.norm() > 0)
    assert worst < MODEL_GRAD_TOL, f"reentrant={reentrant}: {worst:.2e}"


@gpu_test_main(exact_world_size=1, prefix="rotary_embedding_kernel", partial_state=False)
def run(ctx) -> dict:
    apply_muse_glimmer_patches()
    checks: dict[str, bool] = {}
    for dtype in KERNEL_DTYPES:
        for table_rows in (BATCH, 1):
            record_check(
                checks,
                f"eager_bits[{dtype},table_rows={table_rows}]",
                lambda: test_kernels_are_the_eager_ops_bit_for_bit(dtype, table_rows),
            )
    record_check(checks, "swapped_tables", test_swapped_tables_fail_the_comparison)
    for reentrant in (None, True, False):
        record_check(checks, f"model[reentrant={reentrant}]", lambda: test_model_matches_upstream(reentrant))
    return {"checks": checks}


if __name__ == "__main__":
    run()
