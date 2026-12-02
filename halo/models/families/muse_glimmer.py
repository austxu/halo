"""Muse Glimmer's norms on the grouped RMS-norm Triton kernels of ``halo/kernels/gated_residual.py``, behind
``HALO_MUSE_GLIMMER_NORM_KERNELS``: a layer's four sandwich norms and its query and key norm. The saved upstream
forwards are the reference, and they run every call the kernels do not take, so the knob off is upstream's arithmetic."""

from __future__ import annotations

import functools
import logging

import torch
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.kernels.gated_residual import grouped_rms_norm
from halo.log import warn_once
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The dtypes the warm-up compiles the kernels for.
_KERNEL_DTYPES = (torch.bfloat16, torch.float32)
# Triton compiles one binary per class of an integer argument: 1, a multiple of 16, any other value. A query or key
# norm sees all of a projection's heads or, under tensor parallelism, a rank's share of them, so each class is warmed.
_WARMED_HEAD_COUNTS = (1, 2, 16)
_FORWARD_ATTR = "_halo_norm_kernel"
# The reason of a call off CUDA or with no element: expected, so never logged.
_EXPECTED_FALLBACK = "off CUDA or empty input"
_warned_fallbacks: set[str] = set()


def uses_norm_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_MUSE_GLIMMER_NORM_KERNELS", True)


def _unfusable_reason(module: nn.Module, x: torch.Tensor) -> str | None:
    """Why the kernels cannot run this sandwich norm call, or ``None``."""
    weight = module.weight
    if not x.is_cuda or x.numel() == 0:
        return _EXPECTED_FALLBACK
    # A DTensor parameter is a subclass of Tensor, which this layer cannot import to test for.
    if type(weight) is not nn.Parameter:
        return "a weight that is not a plain tensor, as a sharded DTensor is"
    if weight.dtype not in _KERNEL_DTYPES or x.dtype != weight.dtype:
        return f"{x.dtype} activations on a {weight.dtype} weight (both bf16 or both fp32)"
    if x.shape[-1] != weight.numel() or weight.device != x.device:
        return (
            f"activations of width {x.shape[-1]} on {x.device} against a weight of {weight.numel()} on {weight.device}"
        )
    return None


def is_sandwich_norm_fusable(module: nn.Module, x: torch.Tensor) -> bool:
    """Whether ``module`` runs on the kernels for ``x``: the knob is on, ``x`` is CUDA bf16 or fp32 of the weight's
    dtype and width, and the weight is a plain tensor on its device, frozen or trained. A call the knob would take but
    the kernels cannot run logs its reason once on rank 0."""
    if not uses_norm_kernels():
        return False
    reason = _unfusable_reason(module, x)
    if reason is None:
        return True
    if reason != _EXPECTED_FALLBACK and is_global_main_process():
        warn_once(
            logger,
            _warned_fallbacks,
            reason,
            "Muse Glimmer's sandwich norms run upstream's forward where they have %s.",
            reason,
        )
    return False


def is_qk_norm_fusable(module: nn.Module, hidden_states: torch.Tensor) -> bool:
    """Whether the weightless ``module`` runs on the kernels for ``hidden_states``: the knob is on and the states are
    the attention's ``[batch, heads, tokens, head_dim]`` view of a CUDA bf16 or fp32 projection, so that a token's
    heads are one contiguous row once transposed back."""
    if module.with_scale or hidden_states.dim() != 4 or not uses_norm_kernels():
        return False
    if not hidden_states.is_cuda or hidden_states.numel() == 0 or hidden_states.dtype not in _KERNEL_DTYPES:
        return False
    return hidden_states.transpose(1, 2).is_contiguous()


def _build_sandwich_forward(original):
    @functools.wraps(original)
    def forward(self, x):
        if not is_sandwich_norm_fusable(self, x):
            return original(self, x)
        return grouped_rms_norm(x.reshape(-1, x.shape[-1]), self.weight, self.eps, 1).view(x.shape)

    setattr(forward, _FORWARD_ATTR, True)
    return forward


def _build_qk_forward(original):
    @functools.wraps(original)
    def forward(self, hidden_states):
        if not is_qk_norm_fusable(self, hidden_states):
            return original(self, hidden_states)
        rows = hidden_states.transpose(1, 2)
        heads, head_dim = rows.shape[-2:]
        # A zero weight is the kernels' unit scale: each head is one group of a row.
        unit = rows.new_zeros(heads * head_dim)
        normed = grouped_rms_norm(rows.reshape(-1, heads * head_dim), unit, self.eps, heads)
        return normed.view(rows.shape).transpose(1, 2)

    setattr(forward, _FORWARD_ATTR, True)
    return forward


def norm_kernel_layouts(model: nn.Module) -> set[tuple]:
    """``(device, activation dtype, weight dtype, features, groups, eps)`` of each kernel variant the norms of ``model``
    run: one per sandwich norm in its weight's dtype, and per class of head count of a query and key norm in every
    kernel dtype, as that norm holds no weight to tell the dtype it will meet."""
    layouts = set()
    for module in model.modules():
        if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm):
            weight = module.weight
            layouts.add((weight.device, weight.dtype, weight.dtype, weight.numel(), 1, module.eps))
        elif isinstance(module, modeling_muse_glimmer.MuseGlimmerTextAttention):
            device = module.o_proj.weight.device
            for heads in _WARMED_HEAD_COUNTS:
                for dtype in _KERNEL_DTYPES:
                    layouts.add((device, dtype, dtype, heads * module.head_dim, heads, module.qk_norm.eps))
    return layouts


def warm_norm_kernels(model: nn.Module) -> None:
    """Compile the kernels each CUDA norm of ``model`` runs, forward and backward, so no step compiles one. Rank-local,
    no collective; a no-op with the knob off."""
    if not uses_norm_kernels() or not torch.cuda.is_available():
        return
    for device, dtype, weight_dtype, features, groups, eps in sorted(norm_kernel_layouts(model), key=str):
        if device.type != "cuda" or weight_dtype not in _KERNEL_DTYPES:
            continue
        x = torch.zeros(1, features, device=device, dtype=dtype, requires_grad=True)
        weight = torch.zeros(features, device=device, dtype=weight_dtype)
        grouped_rms_norm(x, weight, eps, groups).sum().backward()


def apply_muse_glimmer_patches() -> None:
    """Idempotent. Replace the forwards of ``MuseGlimmerTextCenteredRMSNorm`` and ``MuseGlimmerRMSNorm`` with the kernel
    forwards that fall back to upstream's; a moved upstream signature raises."""
    register_kernel_warmup(warm_norm_kernels)
    sandwich_cls = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    qk_cls = modeling_muse_glimmer.MuseGlimmerRMSNorm
    if getattr(sandwich_cls.forward, _FORWARD_ATTR, False):
        return
    patch = "apply_muse_glimmer_patches"
    verify_upstream_parameters(sandwich_cls.__init__, ("self", "dim", "eps"), patch)
    verify_upstream_parameters(sandwich_cls.forward, ("self", "x"), patch)
    verify_upstream_parameters(qk_cls.__init__, ("self", "dim", "eps", "with_scale"), patch)
    verify_upstream_parameters(qk_cls.forward, ("self", "hidden_states"), patch)
    patch_layer_forward(sandwich_cls, _build_sandwich_forward(sandwich_cls.forward))
    patch_layer_forward(qk_cls, _build_qk_forward(qk_cls.forward))
