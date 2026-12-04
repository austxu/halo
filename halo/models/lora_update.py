"""PEFT's LoRA ``Linear`` forward with each adapter's update accumulated into the base layer's output by the ``lora_B``
GEMM itself, behind ``HALO_LORA_FUSED_UPDATE``: no scaled copy of the update and no sum, forward or backward. Under
``HALO_LORA_FUSED_INPUT_GRADIENT`` one node holds the layer, and its backward accumulates the frozen weight's product
into the adapter's input gradient, masked in place on one launch (``HALO_LORA_MASK_KERNEL``). The saved PEFT forward
runs every call the fused one does not take (see ``fusable_adapters``)."""

from __future__ import annotations

import functools

import torch
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.masked_scale import masked_scale, warm_masked_scale
from halo.models.gradient_checkpointing import frozen_gemm_replay_slot, patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_FORWARD_ATTR = "_halo_fused_lora_update"


def uses_fused_lora_update() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_LORA_FUSED_UPDATE", True)


def uses_fused_input_gradient() -> bool:
    return env_flag("HALO_LORA_FUSED_INPUT_GRADIENT", True)


def uses_mask_kernel() -> bool:
    return env_flag("HALO_LORA_MASK_KERNEL", True)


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


def _store_or_verify(slot: dict, compute) -> torch.Tensor:
    """The first pass's ``compute()``, cached in ``slot`` for the recompute, which gets it back unless an in-place
    write changed it since."""
    output = slot.get("output")
    if output is None:
        output = compute()
        # Shares the first pass's storage, so a later in-place write to that output shows in the version.
        slot["output"], slot["version"] = output.detach(), output._version
    elif output._version != slot["version"]:
        raise RuntimeError(
            "A LoRA layer's output was modified in place after its first checkpoint pass cached it for the "
            "recompute, so the replay would return the modified values. Set HALO_SELECTIVE_RECOMPUTE=0 for this "
            "model, or make the op that follows the layer out-of-place."
        )
    return output


class _ReplayedUpdate(torch.autograd.Function):
    """``rows @ weight.T + scaling * low_rank @ lora_b.T`` for a frozen ``weight``, computed by the first pass of a
    checkpoint and read back from ``slot`` by its recompute, which multiplies nothing. Both passes save the same two
    tensors, as a non-reentrant checkpoint matches them by position."""

    @staticmethod
    def forward(ctx, rows, weight, low_rank, lora_b, scaling, slot):
        output = _store_or_verify(slot, lambda: (rows @ weight.t()).addmm_(low_rank, lora_b.t(), alpha=scaling))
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


class _AdaptedProduct(torch.autograd.Function):
    """``rows @ weight.T + scaling * dropout(rows) @ lora_a.T @ lora_b.T`` for a frozen ``weight`` as one node, so
    ``rows`` gets one gradient: the adapter's, masked, with the frozen product accumulated into it by its GEMM.
    ``rate`` is None where the dropout is idle. With a ``slot`` the recompute reads the first pass's output and
    multiplies by no frozen weight; both passes save the same tensors, as a non-reentrant checkpoint matches them by
    position."""

    @staticmethod
    def forward(ctx, rows, weight, lora_a, lora_b, scaling, rate, slot):
        # The draw of ``F.dropout``, which keeps only the output of this call.
        dropped, mask = (rows, None) if rate is None else torch.native_dropout(rows, rate, True)
        low_rank = dropped @ lora_a.t()

        def product():
            return (rows @ weight.t()).addmm_(low_rank, lora_b.t(), alpha=scaling)

        output = product() if slot is None else _store_or_verify(slot, product)
        ctx.weight, ctx.scaling, ctx.rate = weight, scaling, rate
        ctx.save_for_backward(lora_a, lora_b, low_rank, dropped, *(() if mask is None else (mask,)))
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        lora_a, lora_b, low_rank, dropped, *mask = ctx.saved_tensors
        needs_rows, _, needs_a, needs_b, *_ = ctx.needs_input_grad
        low_rank_grad = (grad_output @ lora_b) * ctx.scaling
        rows_grad = None
        if needs_rows:
            rows_grad = low_rank_grad @ lora_a
            if mask:
                kept = 0.0 if ctx.rate == 1 else 1.0 / (1.0 - ctx.rate)
                if uses_mask_kernel():
                    masked_scale(rows_grad, mask[0], kept, inplace=True)
                else:
                    rows_grad = torch.ops.aten.native_dropout_backward(rows_grad, mask[0], kept)
            rows_grad.addmm_(grad_output, ctx.weight)
        lora_a_grad = low_rank_grad.t() @ dropped if needs_a else None
        lora_b_grad = (low_rank.t() @ grad_output).t() * ctx.scaling if needs_b else None
        return rows_grad, None, lora_a_grad, lora_b_grad, None, None, None


def _dropout_rate(dropout: nn.Module) -> tuple[bool, float | None]:
    """Whether ``_AdaptedProduct`` can draw for ``dropout``, and the rate it draws at, None for no draw."""
    if type(dropout) is nn.Identity:
        return True, None
    if type(dropout) is not nn.Dropout or dropout.inplace:
        return False, None
    return True, dropout.p if dropout.training else None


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
        single = len(adapters) == 1 and base.bias is None
        slot = frozen_gemm_replay_slot(self, rows, base.weight) if single else None
        if single and not base.weight.requires_grad and uses_fused_input_gradient():
            lora_a, lora_b = self.lora_A[adapters[0]], self.lora_B[adapters[0]].weight
            drawable, rate = _dropout_rate(self.lora_dropout[adapters[0]])
            if drawable and lora_a.bias is None:
                result = _AdaptedProduct.apply(
                    rows, base.weight, lora_a.weight, lora_b, self.scaling[adapters[0]], rate, slot
                )
                return result.view(*x.shape[:-1], result.shape[-1])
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


def warm_mask_kernel(model: nn.Module) -> None:
    """Compile the mask kernel for each dtype a CUDA ``nn.Linear`` of ``model`` holds, the dtypes an adapter over it
    would hand the kernel. Rank-local, no collective; a no-op with the knob off."""
    if not uses_mask_kernel() or not torch.cuda.is_available():
        return
    layouts = {(m.weight.device, m.weight.dtype) for m in model.modules() if isinstance(m, nn.Linear)}
    for device, dtype in sorted(layouts, key=str):
        warm_masked_scale(device, dtype)


def patch_lora_linear_forward() -> None:
    """Idempotent. Replace PEFT's LoRA ``Linear.forward`` with the fused forward that falls back to it; a moved
    upstream signature raises."""
    register_kernel_warmup(warm_mask_kernel)
    if getattr(LoraLinear.forward, _FORWARD_ATTR, False):
        return
    verify_upstream_parameters(LoraLinear.forward, ("self", "x", "args", "kwargs"), "patch_lora_linear_forward")
    patch_layer_forward(LoraLinear, _build_forward(LoraLinear.forward))
