#!/usr/bin/env python
"""Which weights ``halo.models.host_weights`` holds on the host: the outermost layer stacks of a frozen media tower,
never the parameter ``model.device`` reads; and that off CUDA nothing moves."""

import pytest
import torch
from torch import nn

from halo.models.host_weights import idle_media_stacks, idle_weights_on_host

VOCAB, WIDTH = 11, 4


class _Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embedder = nn.Linear(WIDTH, WIDTH)
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.ModuleList([nn.Linear(WIDTH, WIDTH)])) for _ in range(2)
        )

    def forward(self, patches):
        hidden = self.patch_embedder(patches)
        for layer in self.layers:
            hidden = layer[0](hidden)
        return hidden


class _Composite(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_tower = _Tower()
        self.embed_tokens = nn.Embedding(VOCAB, WIDTH)
        self.decoder = nn.ModuleList(nn.Linear(WIDTH, WIDTH) for _ in range(2))
        self.lm_head = nn.Linear(WIDTH, VOCAB, bias=False)
        self.requires_grad_(False)
        self.decoder.requires_grad_(True)


def test_a_frozen_tower_gives_its_outermost_layer_stack_and_keeps_the_first_parameter():
    model = _Composite()
    assert next(model.parameters()) is model.vision_tower.patch_embedder.weight
    assert idle_media_stacks(model) == [(model.vision_tower, model.vision_tower.layers)]


def test_a_tower_that_trains_anything_stays():
    model = _Composite()
    model.vision_tower.layers[1][0].bias.requires_grad_(True)
    assert idle_media_stacks(model) == []


@pytest.mark.parametrize("alias", ["parameter", "buffer", "module"])
def test_state_shared_with_the_text_path_stays(alias):
    model = _Composite()
    layer = model.vision_tower.layers[0][0]
    if alias == "parameter":
        model.decoder[0].weight = layer.weight
    elif alias == "buffer":
        layer.register_buffer("scale", torch.ones(WIDTH))
        model.decoder[0].register_buffer("scale", layer.scale)
    else:
        model.decoder[0] = layer
    assert idle_media_stacks(model) == []


def test_a_stack_on_multiple_devices_keeps_its_placement():
    model = _Composite()
    model.vision_tower.layers[0].register_buffer("scale", torch.ones(WIDTH, device="meta"))
    assert idle_media_stacks(model) == []


def test_off_cuda_nothing_moves_and_no_hook_is_left():
    model = _Composite()
    with idle_weights_on_host(model, on_media_restore=pytest.fail) as freed:
        assert freed == 0
        model.vision_tower(torch.zeros(1, WIDTH))
    assert not any(module._forward_pre_hooks or module._forward_hooks for module in model.modules())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
