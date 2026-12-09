"""Gemma 4 runtime patch: the text attention's rotary position embedding, eight elementwise kernels and three copies
of a layer's queries or keys, on the one launch of ``halo/kernels/rotary_embedding.py``, behind
``HALO_GEMMA4_ROTARY_KERNEL``. The result is the eager ops' bit for bit, and a call the kernel does not take (the
vision tower's, a table in another dtype) keeps upstream's."""

from __future__ import annotations

import functools

import torch
from torch import nn
from transformers.models.gemma4 import modeling_gemma4

from halo.env import env_flag
from halo.kernels.rotary_embedding import rotary_embedding, runs_rotary_kernel, warm_rotary_embedding
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_PATCHED_ATTR = "_halo_rotary_kernel"


def uses_rotary_kernel() -> bool:
    return env_flag("HALO_GEMMA4_ROTARY_KERNEL", True)


def _build_rotary(original):
    @functools.wraps(original)
    def apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=1):
        # The text attention rotates ``[batch, tokens, heads, head_dim]`` states, the kernel's own layout.
        if unsqueeze_dim != 2 or x.dim() != 4 or not uses_rotary_kernel():
            return original(x, cos, sin, unsqueeze_dim)
        states = x.transpose(1, 2)
        if not runs_rotary_kernel(states, cos, sin):
            return original(x, cos, sin, unsqueeze_dim)
        return rotary_embedding(states, cos, sin).transpose(1, 2)

    setattr(apply_rotary_pos_emb, _PATCHED_ATTR, True)
    return apply_rotary_pos_emb


def warm_rotary_kernels(model: nn.Module) -> None:
    """Compile the rotary kernels for each dtype a CUDA attention of ``model`` hands them: its projections' own and,
    under autocast, bf16 or fp16. Rank-local, no collective; a no-op with the knob off."""
    if not uses_rotary_kernel() or not torch.cuda.is_available():
        return
    layouts = set()
    for module in model.modules():
        if isinstance(module, modeling_gemma4.Gemma4TextAttention):
            weight = module.q_proj.weight
            layouts |= {(weight.device, weight.dtype), (weight.device, torch.bfloat16), (weight.device, torch.float16)}
    for device, dtype in sorted(layouts, key=str):
        warm_rotary_embedding(device, dtype)


def apply_gemma4_patches() -> None:
    """Idempotent. Replace the module's ``apply_rotary_pos_emb`` with the kernel form that falls back to upstream's; a
    moved upstream signature raises."""
    register_kernel_warmup(warm_rotary_kernels)
    rotary = modeling_gemma4.apply_rotary_pos_emb
    if getattr(rotary, _PATCHED_ATTR, False):
        return
    verify_upstream_parameters(rotary, ("x", "cos", "sin", "unsqueeze_dim"), "apply_gemma4_patches")
    modeling_gemma4.apply_rotary_pos_emb = _build_rotary(rotary)
