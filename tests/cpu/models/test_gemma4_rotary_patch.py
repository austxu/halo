#!/usr/bin/env python
"""Gemma 4 rotary dispatch, including broadcast layouts that need the upstream implementation."""

import pytest
import torch
from transformers.models.gemma4 import modeling_gemma4

from halo.models.families import gemma4


class _CudaTensor(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def _upstream(x, cos, sin, unsqueeze_dim):
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    half = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin


def test_the_patch_is_installed_once_and_falls_back_to_upstream():
    gemma4.apply_gemma4_patches()
    patched = modeling_gemma4.apply_rotary_pos_emb
    gemma4.apply_gemma4_patches()
    assert modeling_gemma4.apply_rotary_pos_emb is patched, "a second call wraps nothing"
    generator = torch.Generator().manual_seed(0)
    cos, sin = torch.randn(2, 1, 5, 8, generator=generator)
    for unsqueeze_dim, shape in ((2, (3, 5, 4, 8)), (1, (3, 4, 5, 8))):
        x = torch.randn(shape, generator=generator)
        assert torch.equal(patched(x, cos, sin, unsqueeze_dim=unsqueeze_dim), _upstream(x, cos, sin, unsqueeze_dim))


def test_only_compatible_text_layouts_reach_the_kernel(monkeypatch):
    gemma4.apply_gemma4_patches()
    rotate = modeling_gemma4.apply_rotary_pos_emb
    monkeypatch.setenv("HALO_GEMMA4_ROTARY_KERNEL", "1")
    monkeypatch.setattr(gemma4, "rotary_embedding", lambda states, cos, sin: _upstream(states, cos, sin, 1) + 1)
    x = torch.randn(3, 5, 4, 8).as_subclass(_CudaTensor)
    cos, sin = torch.randn(2, 3, 5, 8)
    for c, s in ((cos, sin), (cos[:1], sin[:1])):
        assert torch.equal(rotate(x, c, s, 2), _upstream(x, c, s, 2) + 1)
    for c, s in ((cos[:1], sin), (cos, sin[:1]), (cos.double(), sin.double()), (cos.clone().requires_grad_(), sin)):
        assert torch.equal(rotate(x, c, s, 2), _upstream(x, c, s, 2))
    strided = x.transpose(1, 2).contiguous().transpose(1, 2)
    assert torch.equal(rotate(strided, cos, sin, 2), _upstream(x, cos, sin, 2))
    monkeypatch.setenv("HALO_GEMMA4_ROTARY_KERNEL", "0")
    assert torch.equal(rotate(x, cos, sin, 2), _upstream(x, cos, sin, 2))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
