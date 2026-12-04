#!/usr/bin/env python
"""The mask kernel on CUDA against the backward of ``torch.native_dropout``, bit for bit down to the sign of a dropped
cell, in place and not; a wrong scale and a flipped mask as the controls; then a LoRA layer whose backward must launch
it and give the knob-off gradients bit for bit."""

import contextlib
import os

import torch
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn

import halo.models.lora_update as lora_update
from halo.kernels.masked_scale import KERNEL_DTYPES, masked_scale, runs_masked_scale_kernel
from tests.common.harness import gpu_test_main, record_check

KNOB = "HALO_LORA_MASK_KERNEL"
RATES = (0.05, 0.5, 1.0)
# Off a multiple of the kernel's block, and more than one block.
SHAPE = (41, 157)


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


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a, b) and torch.equal(a.signbit(), b.signbit())


def _values(dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(3)
    return (torch.randn(*SHAPE, generator=generator, device="cuda") * 3).to(dtype)


def test_kernel_is_the_stock_dropout_backward(dtype):
    values = _values(dtype)
    for rate in RATES:
        scale = 0.0 if rate == 1 else 1.0 / (1.0 - rate)
        torch.manual_seed(11)
        mask = torch.native_dropout(values, rate, True)[1]
        assert runs_masked_scale_kernel(values, mask)
        stock = torch.ops.aten.native_dropout_backward(values, mask, scale)
        assert _same_bits(masked_scale(values, mask, scale), stock), f"rate {rate}"
        written = values.clone()
        assert masked_scale(written, mask, scale, inplace=True) is written
        assert _same_bits(written, stock), f"in place, rate {rate}"


def test_a_wrong_scale_fails_the_comparison():
    values = _values(torch.bfloat16)
    mask = torch.native_dropout(values, 0.05, True)[1]
    stock = torch.ops.aten.native_dropout_backward(values, mask, 1.0 / 0.95)
    assert not torch.equal(masked_scale(values, mask, 1.0), stock)
    assert not torch.equal(masked_scale(values, ~mask, 1.0 / 0.95), stock)


def _layer(dtype: torch.dtype) -> LoraLinear:
    torch.manual_seed(0)
    config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.3)
    layer = LoraLinear(nn.Linear(301, 77, bias=False), "default", config=config, r=8, lora_alpha=16)
    with torch.no_grad():
        layer.base_layer.weight.requires_grad_(False)
        layer.lora_B["default"].weight.normal_(std=0.02)
    return layer.cuda().to(dtype)


def _grads(layer: LoraLinear, x: torch.Tensor, mode: str) -> tuple[list[torch.Tensor], int]:
    launches = []
    kernel = lora_update.masked_scale

    def spy(values, mask, scale, inplace=False):
        launches.append(runs_masked_scale_kernel(values, mask))
        return kernel(values, mask, scale, inplace=inplace)

    lora_update.masked_scale = spy
    try:
        torch.manual_seed(7)
        x = x.detach().clone().requires_grad_()
        with knob(mode):
            out = layer(x)
            weights = (layer.lora_A["default"].weight, layer.lora_B["default"].weight)
            grads = torch.autograd.grad(out.float().pow(3).sum(), (x, *weights))
    finally:
        lora_update.masked_scale = kernel
    return [out.detach(), *grads], sum(launches)


def test_a_lora_layer_masks_its_input_gradient_on_the_kernel(dtype):
    layer = _layer(dtype)
    x = torch.randn(2, 19, 301, generator=torch.Generator(device="cuda").manual_seed(5), device="cuda").to(dtype)
    stock, stock_launches = _grads(layer, x, "0")
    fused, launches = _grads(layer, x, "1")
    assert (stock_launches, launches) == (0, 1), (stock_launches, launches)
    assert stock[1].count_nonzero() > 0
    for name, a, b in zip(("output", "input", "lora_A", "lora_B"), fused, stock, strict=True):
        assert _same_bits(a, b), name


@gpu_test_main(exact_world_size=1, prefix="masked_scale_kernel", partial_state=False)
def run(ctx) -> dict:
    lora_update.patch_lora_linear_forward()
    checks: dict[str, bool] = {}
    for dtype in KERNEL_DTYPES:
        record_check(checks, f"stock_bits[{dtype}]", lambda: test_kernel_is_the_stock_dropout_backward(dtype))
    record_check(checks, "wrong_scale", test_a_wrong_scale_fails_the_comparison)
    for dtype in (torch.float32, torch.bfloat16):
        record_check(
            checks, f"lora_layer[{dtype}]", lambda: test_a_lora_layer_masks_its_input_gradient_on_the_kernel(dtype)
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
