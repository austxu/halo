"""PEFT's LoRA ``Linear`` forward with each adapter's update accumulated into the base layer's output by the ``lora_B``
GEMM itself, behind ``HALO_LORA_FUSED_UPDATE``: no scaled copy of the update and no sum, forward or backward. The saved
PEFT forward runs every call the fused one does not take (see ``fusable_adapters``)."""

from __future__ import annotations

import functools

import torch
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.models.gradient_checkpointing import frozen_gemm_replay_slot, patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_FORWARD_ATTR = "_halo_fused_lora_update"


def uses_fused_lora_update() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_LORA_FUSED_UPDATE", True)


def fusable_adapters(layer: LoraLinear, x: torch.Tensor, args: tuple, kwargs: dict) -> list[str]:
    """The active adapters of ``layer`` the fused forward accumulates for ``x``, empty where PEFT's forward runs: the
    knob off, any extra argument, adapters disabled or merged, a base layer that is not a plain ``nn.Linear``, an
    adapter with a variant (DoRA) or a ``lora_B`` bias, and a weight or an autocast region of another dtype than
    ``x``, where the in-place GEMM would meet operands of two dtypes."""
    if not uses_fused_lora_update() or args or kwargs or layer.disable_adapters or layer.merged:
        return []
    base = layer.base_layer
    if type(base) is not nn.Linear or base.weight.dtype != x.dtype:
        return []
    device_type = x.device.type
    if torch.is_autocast_enabled(device_type) and torch.get_autocast_dtype(device_type) != x.dtype:
        return []
    adapters = [adapter for adapter in layer.active_adapters if adapter in layer.lora_A]
    for adapter in adapters:
        lora_a, lora_b = layer.lora_A[adapter], layer.lora_B[adapter]
        if adapter in layer.lora_variant or lora_b.bias is not None:
            return []
        if lora_a.weight.dtype != x.dtype or lora_b.weight.dtype != x.dtype:
            return []
    return adapters


class _ReplayedUpdate(torch.autograd.Function):
    """``rows @ weight.T + scaling * low_rank @ lora_b.T`` for a frozen ``weight``, computed by the first pass of a
    checkpoint and read back from ``slot`` by its recompute, which multiplies nothing. Both passes save the same two
    tensors, as a non-reentrant checkpoint matches them by position."""

    @staticmethod
    def forward(ctx, rows, weight, low_rank, lora_b, scaling, slot):
        output = slot.get("output")
        if output is None:
            output = (rows @ weight.t()).addmm_(low_rank, lora_b.t(), alpha=scaling)
            # Shares the first pass's storage, so a later in-place write to that output shows in the version.
            slot["output"], slot["version"] = output.detach(), output._version
        elif output._version != slot["version"]:
            raise RuntimeError(
                "A LoRA layer's output was modified in place after its first checkpoint pass cached it for the "
                "recompute, so the replay would return the modified values. Set HALO_SELECTIVE_RECOMPUTE=0 for this "
                "model, or make the op that follows the layer out-of-place."
            )
        ctx.weight, ctx.scaling = weight, scaling
        ctx.save_for_backward(low_rank, lora_b)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        low_rank, lora_b = ctx.saved_tensors
        rows_grad = grad_output @ ctx.weight if ctx.needs_input_grad[0] else None
        low_rank_grad = (grad_output @ lora_b) * ctx.scaling
        lora_b_grad = (low_rank.t() @ grad_output).t() * ctx.scaling
        return rows_grad, None, low_rank_grad, lora_b_grad, None, None


def _build_forward(original):
    @functools.wraps(original)
    def forward(self, x, *args, **kwargs):
        adapters = fusable_adapters(self, x, args, kwargs)
        if not adapters:
            return original(self, x, *args, **kwargs)
        # On rows the base output is no view of another tensor, so the GEMM writes into it and autograd hands its
        # gradient on as it arrives.
        rows = x.reshape(-1, x.shape[-1])
        base = self.base_layer
        slot = frozen_gemm_replay_slot(self, rows, base.weight) if len(adapters) == 1 and base.bias is None else None
        if slot is not None:
            low_rank = self.lora_A[adapters[0]](self.lora_dropout[adapters[0]](rows))
            lora_b, scaling = self.lora_B[adapters[0]].weight, self.scaling[adapters[0]]
            result = _ReplayedUpdate.apply(rows, base.weight, low_rank, lora_b, scaling, slot)
            return result.view(*x.shape[:-1], result.shape[-1])
        result = base(rows)
        for adapter in adapters:
            low_rank = self.lora_A[adapter](self.lora_dropout[adapter](rows))
            result.addmm_(low_rank, self.lora_B[adapter].weight.t(), alpha=self.scaling[adapter])
        return result.view(*x.shape[:-1], result.shape[-1])

    setattr(forward, _FORWARD_ATTR, True)
    return forward


def patch_lora_linear_forward() -> None:
    """Idempotent. Replace PEFT's LoRA ``Linear.forward`` with the fused forward that falls back to it; a moved
    upstream signature raises."""
    if getattr(LoraLinear.forward, _FORWARD_ATTR, False):
        return
    verify_upstream_parameters(LoraLinear.forward, ("self", "x", "args", "kwargs"), "patch_lora_linear_forward")
    patch_layer_forward(LoraLinear, _build_forward(LoraLinear.forward))
