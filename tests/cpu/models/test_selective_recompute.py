#!/usr/bin/env python
"""``RecomputePlan``: what a step spends against scripted device memory (the measured step, the ramp, the reserved
transient and margin, replay by input width, kept layers that free their replays, an overrun, a larger step), then a tiny LoRA Muse Glimmer through
both checkpoint modes, where a planned step must give the plain step's loss and gradients while its kept layer runs
once and its frozen GEMMs multiply once."""

from collections import UserDict

import pytest
import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from transformers.modeling_layers import GradientCheckpointingLayer

import halo.models.gradient_checkpointing as gradient_checkpointing
from halo.models.gradient_checkpointing import (
    DEVICE_MARGIN,
    PLAN_SLACK,
    DeviceMemory,
    RecomputePlan,
    enable_scoped_gradient_checkpointing,
)
from halo.models.lora_update import patch_lora_linear_forward
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

DEVICE = torch.device("cpu")
TOTAL, STATIC, TRANSIENT = 1000, 400, 100
LAYERS, TOKENS = 6, 10
WIDE, NARROW = (64, 20), (8, 5)
KEPT_LAYER_BYTES = 40
REPLAY_BYTES = LAYERS * (WIDE[1] + NARROW[1])
CEILING = TOTAL - int(DEVICE_MARGIN * TOTAL)
_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class _Device:
    """Scripted memory: a step's peak is its start, the checkpointed transient and ``overrun`` times what the plan
    was charged for. The peak statistic never falls unless the plan restarts it."""

    def __init__(self, allocated: int = STATIC, overrun: float = 1.0):
        self.allocated = self.peak = allocated
        self.overrun = overrun
        self.plan = RecomputePlan(self._read)
        self.layers = [_Layer() for _ in range(LAYERS)]

    def _read(self, device, restart_peak):
        if restart_peak:
            self.peak = self.allocated
        return DeviceMemory(self.allocated, self.peak, TOTAL, TOTAL)

    def step(self, tokens: int = TOKENS) -> tuple[int, int, int]:
        """``(layers kept, wide replays, narrow replays)``; a layer not kept asks for one GEMM of each width."""
        start, scale = self.allocated, tokens // TOKENS
        self.plan.begin_step(tokens, DEVICE)
        hidden = torch.zeros(tokens // 5, 5, 3)

        def keeping(layer, *args, **kwargs):
            self.allocated += KEPT_LAYER_BYTES * scale

        kept = sum(self.plan.run_kept(layer, keeping, (hidden,), {})[0] for layer in self.layers)
        replays = [
            sum(self.plan.replays(width, nbytes * scale) for _ in self.layers[kept:])
            for width, nbytes in (WIDE, NARROW)
        ]
        spent = self.allocated - start + scale * (replays[0] * WIDE[1] + replays[1] * NARROW[1])
        self.peak = max(self.peak, start + TRANSIENT * scale + int(spent * self.overrun))
        self.plan.end_step()
        self.allocated = start
        return kept, *replays


class _SharedStates(UserDict):
    """As transformers hands Gemma 4's layers their shared key/value states: a mapping that is no ``dict``."""


class _Layer(GradientCheckpointingLayer):
    def forward(self, hidden):
        return hidden


def _room(allocated: int, share: float = 1.0) -> int:
    return int(int((CEILING - allocated - TRANSIENT) * share) / PLAN_SLACK)


def test_the_plan_ramps_from_a_measured_step_to_the_whole_budget():
    device = _Device()
    assert device.step() == (0, 0, 0), "the first step is measured fully checkpointed"
    assert _room(STATIC, 0.5) - REPLAY_BYTES < TRANSIENT
    assert device.step() == (0, LAYERS, LAYERS), "half the budget: every replay, no room for an unmeasured layer"
    assert device.step() == (1, LAYERS - 1, LAYERS - 1), "the whole budget, and one unmeasured layer"
    # Half again, as that layer was unmeasured: two layers at 40 beside the four others' replays at 25 each.
    assert _room(STATIC, 0.5) == 219
    assert device.step() == (2, LAYERS - 2, LAYERS - 2)
    assert _room(STATIC) >= LAYERS * KEPT_LAYER_BYTES
    assert device.step() == (LAYERS, 0, 0), "every layer kept, so nothing is left to replay"
    assert device.peak == STATIC + TRANSIENT + LAYERS * KEPT_LAYER_BYTES


def _steady(allocated: int = STATIC, overrun: float = 1.0) -> _Device:
    device = _Device(overrun=overrun)
    for _ in range(5):
        device.step()
        assert device.peak <= CEILING
    device.allocated = allocated
    return device


def test_short_room_replays_the_widest_inputs_first_and_keeps_no_layer():
    tight = CEILING - TRANSIENT - 70
    device = _steady(tight)
    assert _room(tight) == int(70 / PLAN_SLACK)
    assert device.step() == (0, _room(tight) // WIDE[1], 0)


def test_no_room_is_a_fully_checkpointed_step():
    assert _steady(CEILING - TRANSIENT).step() == (0, 0, 0)


def test_a_kept_layer_frees_its_replays_for_the_next():
    crowded = 600
    assert _room(crowded) == 247 and _room(crowded) - REPLAY_BYTES < 3 * KEPT_LAYER_BYTES
    # Four kept at 40 and two replayed at 25: 210 of the 247, where replays charged for all six would keep two.
    assert _steady(crowded).step() == (4, 2, 2)


def test_a_step_that_spends_more_than_it_was_charged_shrinks_the_next():
    crowded, overrun = 600, 1.5
    device = _steady(crowded, overrun=overrun)
    assert int(_room(crowded) / overrun) - REPLAY_BYTES < KEPT_LAYER_BYTES
    assert device.step() == (0, LAYERS, LAYERS)
    assert CEILING - KEPT_LAYER_BYTES * overrun < device.peak <= CEILING


def test_a_larger_step_is_measured_before_anything_is_spent_on_it():
    device = _steady()
    assert device.step(2 * TOKENS) == (0, 0, 0)
    room = int((CEILING - STATIC - 2 * TRANSIENT) / PLAN_SLACK) - 2 * REPLAY_BYTES
    assert 0 <= room < 2 * KEPT_LAYER_BYTES
    assert device.step(2 * TOKENS) == (0, LAYERS, LAYERS)
    assert device.peak <= CEILING


def test_a_smaller_step_after_a_full_one_is_charged_its_own_peak():
    device = _steady()
    full = device.step()
    device.allocated = CEILING - TRANSIENT - 70
    device.step()
    device.allocated = STATIC
    device.step()
    assert device.step() == full, "a peak left over from the crowded step would have rescaled every charge"


def test_a_kept_layer_leaves_no_graph_in_a_mapping_every_layer_is_handed():
    """What ties the step's graph to the checkpointed layers' closures, which hold the dict too."""
    device = _steady()
    shared = _SharedStates(mask=torch.zeros(1))
    hidden = torch.zeros(TOKENS // 5, 5, 3)

    def writing(layer, hidden, shared):
        shared["keys"] = (hidden.clone().requires_grad_() * 2, torch.zeros(1))

    device.plan.begin_step(TOKENS, DEVICE)
    assert device.plan.run_kept(device.layers[-1], writing, (hidden,), {"shared": shared})[0]
    assert "keys" in shared, "the step's backward still reads it"
    device.plan.end_step()
    assert list(shared) == ["mask", "keys"] and all(value.grad_fn is None for value in shared["keys"])


def test_the_plan_rests_between_steps_and_on_a_step_without_tokens():
    device = _steady()
    assert not device.plan.is_active
    device.plan.begin_step(0, DEVICE)
    assert not device.plan.is_active


def test_a_plan_no_step_began_spends_nothing():
    plan = RecomputePlan(lambda device, restart_peak: None)
    plan.begin_step(TOKENS, DEVICE)
    plan.end_step()
    assert not plan.is_active
    assert plan.run_kept(_Layer(), lambda *args, **kwargs: "kept", (torch.zeros(2, 5, 3),), {}) == (False, None)


def _lora_model() -> nn.Module:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"])
    targets = [
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and "language_model" in name and name.endswith(_LORA_TARGETS)
    ]
    peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, target_modules=targets))
    with torch.no_grad():
        for name, parameter in peft_model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.02)
    return peft_model.train()


def _loss_and_grads(model: nn.Module, batch: dict):
    model.zero_grad()
    torch.manual_seed(7)
    loss = model(use_cache=False, **batch).loss
    loss.backward()
    return loss.item(), {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("reentrant", [False, True])
def test_a_planned_step_is_the_plain_step_with_less_recomputed(monkeypatch, reentrant):
    patch_lora_linear_forward()
    model = _lora_model()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    model.train()
    input_ids = torch.randint(
        5, model.config.text_config.vocab_size, (2, 19), generator=torch.Generator().manual_seed(5)
    )
    batch = {"input_ids": input_ids, "labels": input_ids.clone()}
    layers = [m for m in model.modules() if isinstance(m, GradientCheckpointingLayer) and m.gradient_checkpointing]
    layers = [layer for layer in layers if any(isinstance(m, LoraLinear) for m in layer.modules())]
    runs = dict.fromkeys(range(len(layers)), 0)
    for index, layer in enumerate(layers):
        next(layer.children()).register_forward_hook(lambda *_, index=index: runs.__setitem__(index, runs[index] + 1))
    # Products with a transposed frozen weight: one per forward of an adapted projection that multiplies.
    multiplies = []
    matmul = torch.Tensor.__matmul__

    def counted(a, b):
        if isinstance(b._base, nn.Parameter) and not b._base.requires_grad:
            multiplies.append(1)
        return matmul(a, b)

    monkeypatch.setattr(torch.Tensor, "__matmul__", counted)

    plain_loss, plain = _loss_and_grads(model, batch)
    adapted = sum(isinstance(m, LoraLinear) for layer in layers for m in layer.modules())
    assert set(runs.values()) == {2} and len(multiplies) == 2 * adapted

    plan = RecomputePlan(lambda device, restart_peak: DeviceMemory(0, 0, 1 << 40, 1 << 40))
    monkeypatch.setattr(gradient_checkpointing, "recompute_plan", plan)
    for kept in (0, 1):
        runs.update(dict.fromkeys(runs, 0))
        multiplies.clear()
        plan.begin_step(input_ids.numel(), input_ids.device)
        loss, grads = _loss_and_grads(model, batch)
        plan.end_step()
        assert plan.kept_layers == kept
        expected_runs = [2] * (len(layers) - kept) + [1] * kept
        assert [runs[index] for index in range(len(layers))] == expected_runs, f"kept {kept}: {runs}"
        # The measured step multiplies in both passes. After it every projection multiplies once, replayed or in a
        # kept layer: a recompute that multiplied again would add to it.
        expected = adapted if kept else 2 * adapted
        assert len(multiplies) == expected, f"kept {kept}: {len(multiplies)} products for {adapted} projections"
        assert loss == pytest.approx(plain_loss, rel=1e-5)
        assert grads.keys() == plain.keys() and any("lora_A" in name for name in grads)
        assert max(fro_rel_err(grads[name], grad) for name, grad in plain.items() if grad.norm() > 0) < 1e-5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
