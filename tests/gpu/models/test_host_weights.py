#!/usr/bin/env python
"""``idle_weights_on_host`` on CUDA: a frozen media tower's layer stack leaves the device, the first media call brings
it back after telling the caller, and the exit restores it and removes every hook. The knob set to 0 holds it on the
device."""

import os

import torch

from halo.models.host_weights import idle_weights_on_host
from tests.common.harness import gpu_test_main, record_check
from tests.cpu.models.test_host_weights import WIDTH, _Composite

KNOB = "HALO_HOST_MEDIA_TOWERS"


def _devices(module) -> set[str]:
    return {parameter.device.type for parameter in module.parameters()}


def test_idle_layers_leave_and_return():
    torch.manual_seed(0)
    model = _Composite().cuda()
    patches = torch.randn(2, WIDTH, device="cuda")
    features = model.vision_tower(patches)
    told = []
    with idle_weights_on_host(
        model, on_media_restore=lambda: told.append(_devices(model.vision_tower.layers))
    ) as freed:
        assert freed == sum(p.numel() * p.element_size() for p in model.vision_tower.layers.parameters())
        assert _devices(model.vision_tower.layers) == {"cpu"}
        assert model.vision_tower.patch_embedder.weight.is_cuda and model.embed_tokens.weight.is_cuda
        assert not told
        assert torch.equal(model.vision_tower(patches), features)
        assert told == [{"cpu"}], "the caller is told once, before the stack moves"
        assert _devices(model) == {"cuda"}
        model.vision_tower(patches)
        assert len(told) == 1
    assert not any(module._forward_pre_hooks or module._forward_hooks for module in model.modules())

    with idle_weights_on_host(model, on_media_restore=told.append):
        assert _devices(model.vision_tower.layers) == {"cpu"}
    assert _devices(model) == {"cuda"} and len(told) == 1, "an exit with the stack still away restores it untold"


def test_the_knob_holds_the_layers_on_the_device():
    model = _Composite().cuda()
    saved = os.environ.get(KNOB)
    os.environ[KNOB] = "0"
    try:
        with idle_weights_on_host(model, on_media_restore=lambda: None) as freed:
            assert freed == 0 and _devices(model) == {"cuda"}
    finally:
        os.environ.pop(KNOB) if saved is None else os.environ.__setitem__(KNOB, saved)


@gpu_test_main(exact_world_size=1, prefix="host_weights", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "leave_and_return", test_idle_layers_leave_and_return)
    record_check(checks, "knob", test_the_knob_holds_the_layers_on_the_device)
    return {"checks": checks}


if __name__ == "__main__":
    run()
