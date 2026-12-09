#!/usr/bin/env python
"""``apply_gemma4_patches``: the module's rotary function is replaced once, and a call the kernel does not take (any
CPU call, as here) returns upstream's result."""

import torch
from transformers.models.gemma4 import modeling_gemma4

from halo.models.families.gemma4 import apply_gemma4_patches


def _upstream(x, cos, sin, unsqueeze_dim):
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    half = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin


def test_the_patch_is_installed_once_and_falls_back_to_upstream():
    apply_gemma4_patches()
    patched = modeling_gemma4.apply_rotary_pos_emb
    apply_gemma4_patches()
    assert modeling_gemma4.apply_rotary_pos_emb is patched, "a second call wraps nothing"
    generator = torch.Generator().manual_seed(0)
    cos, sin = torch.randn(2, 1, 5, 8, generator=generator)
    for unsqueeze_dim, shape in ((2, (3, 5, 4, 8)), (1, (3, 4, 5, 8))):
        x = torch.randn(shape, generator=generator)
        assert torch.equal(patched(x, cos, sin, unsqueeze_dim=unsqueeze_dim), _upstream(x, cos, sin, unsqueeze_dim))
