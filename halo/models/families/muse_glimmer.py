"""Muse Glimmer's norms on the grouped RMS-norm Triton kernels of ``halo/kernels/gated_residual.py``, behind
``HALO_MUSE_GLIMMER_NORM_KERNELS``: a layer's four sandwich norms and its query and key norm. Its MLP's gate product on
the kernels of ``halo/kernels/gated_product.py``, behind ``HALO_MUSE_GLIMMER_GATE_KERNEL``, and its rotary embedding
on those of ``halo/kernels/rotary_embedding.py``, behind ``HALO_MUSE_GLIMMER_ROTARY_KERNEL``. The saved upstream
forwards are the reference, and they run every call the kernels do not take, so a knob off is upstream's arithmetic."""

from __future__ import annotations

import functools
import logging

import torch
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.kernels.fused_glu import is_silu_activation
from halo.kernels.gated_product import gated_product, runs_gated_product_kernel, warm_gated_product
from halo.kernels.gated_residual import grouped_rms_norm
from halo.kernels.rotary_embedding import rotary_embedding, runs_rotary_kernel, warm_rotary_embedding
from halo.log import warn_once
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_KERNEL_DTYPES = (torch.bfloat16, torch.float32)
_FORWARD_ATTR = "_halo_norm_kernel"
_SILU_GATE_ATTR = "_halo_silu_gate"
# The reason of a call off CUDA or with no element: expected, so never logged.
_EXPECTED_FALLBACK = "off CUDA or empty input"
_warned_fallbacks: set[str] = set()


def uses_norm_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_MUSE_GLIMMER_NORM_KERNELS", True)


def uses_gate_kernel() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_MUSE_GLIMMER_GATE_KERNEL", True)


def uses_rotary_kernel() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_MUSE_GLIMMER_ROTARY_KERNEL", True)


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
        head_dim = rows.shape[-1]
        # Each head is one row, so the head count is no argument a binary is compiled for; a zero weight is the
        # kernels' unit scale.
        normed = grouped_rms_norm(rows.reshape(-1, head_dim), rows.new_zeros(head_dim), self.eps, 1)
        return normed.view(rows.shape).transpose(1, 2)

    setattr(forward, _FORWARD_ATTR, True)
    return forward


def _has_silu_gate(mlp: nn.Module) -> bool:
    """Probed once per module: the probe runs the activation."""
    verdict = getattr(mlp, _SILU_GATE_ATTR, None)
    if verdict is None:
        verdict = is_silu_activation(mlp.act_fn)
        setattr(mlp, _SILU_GATE_ATTR, verdict)
    return verdict


def _build_mlp_forward(original):
    @functools.wraps(original)
    def forward(self, x):
        if not uses_gate_kernel() or not x.is_cuda or not _has_silu_gate(self):
            return original(self, x)
        gate, up = self.gate_proj(x), self.up_proj(x)
        if not runs_gated_product_kernel(gate, up):
            return self.down_proj(self.act_fn(gate) * up)
        return self.down_proj(gated_product(gate, up))

    setattr(forward, _FORWARD_ATTR, True)
    return forward


def _build_rotary(original):
    @functools.wraps(original)
    def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
        if unsqueeze_dim != 1 or not uses_rotary_kernel():
            return original(q, k, cos, sin, unsqueeze_dim)
        if not (runs_rotary_kernel(q, cos, sin) and runs_rotary_kernel(k, cos, sin)):
            return original(q, k, cos, sin, unsqueeze_dim)
        return rotary_embedding(q, cos, sin), rotary_embedding(k, cos, sin)

    setattr(apply_rotary_pos_emb, _FORWARD_ATTR, True)
    return apply_rotary_pos_emb


def norm_kernel_layouts(model: nn.Module) -> set[tuple]:
    """``(device, dtype, features, eps)`` of each kernel variant the norms of ``model`` run: one per sandwich norm in its
    weight's dtype, and one per query and key norm in the dtype its projection hands it, which is the projection's own
    or, for an fp32 projection under autocast, bf16."""
    layouts = set()
    for module in model.modules():
        if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm):
            weight = module.weight
            layouts.add((weight.device, weight.dtype, weight.numel(), module.eps))
        elif isinstance(module, modeling_muse_glimmer.MuseGlimmerTextAttention):
            weight = module.o_proj.weight
            for dtype in {weight.dtype, torch.bfloat16}:
                layouts.add((weight.device, dtype, module.head_dim, module.qk_norm.eps))
    return layouts


def warm_norm_kernels(model: nn.Module) -> None:
    """Compile the kernels each CUDA norm of ``model`` runs, forward and backward, so no step compiles one. Rank-local,
    no collective; a no-op with the knob off."""
    if not uses_norm_kernels() or not torch.cuda.is_available():
        return
    for device, dtype, features, eps in sorted(norm_kernel_layouts(model), key=str):
        if device.type != "cuda" or dtype not in _KERNEL_DTYPES:
            continue
        x = torch.zeros(1, features, device=device, dtype=dtype, requires_grad=True)
        grouped_rms_norm(x, torch.zeros_like(x[0]), eps, 1).sum().backward()


def warm_gate_kernels(model: nn.Module) -> None:
    """Compile the gate-product kernels for each dtype a CUDA MLP of ``model`` hands them: its projections' own and,
    under autocast, bf16 or fp16. Rank-local, no collective; a no-op with the knob off."""
    if not uses_gate_kernel() or not torch.cuda.is_available():
        return
    layouts = set()
    for module in model.modules():
        if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextMLP):
            weight = module.down_proj.weight
            layouts |= {(weight.device, weight.dtype), (weight.device, torch.bfloat16), (weight.device, torch.float16)}
    for device, dtype in sorted(layouts, key=str):
        warm_gated_product(device, dtype)


def warm_rotary_kernels(model: nn.Module) -> None:
    """Compile the rotary kernels for each dtype a CUDA attention of ``model`` hands them: its projections' own and,
    under autocast, bf16 or fp16. Rank-local, no collective; a no-op with the knob off."""
    if not uses_rotary_kernel() or not torch.cuda.is_available():
        return
    layouts = set()
    for module in model.modules():
        if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextAttention):
            weight = module.q_proj.weight
            layouts |= {(weight.device, weight.dtype), (weight.device, torch.bfloat16), (weight.device, torch.float16)}
    for device, dtype in sorted(layouts, key=str):
        warm_rotary_embedding(device, dtype)


def apply_muse_glimmer_patches() -> None:
    """Idempotent. Replace the forwards of ``MuseGlimmerTextCenteredRMSNorm``, ``MuseGlimmerRMSNorm`` and
    ``MuseGlimmerTextMLP`` and the module's ``apply_rotary_pos_emb`` with the kernel forms that fall back to
    upstream's; a moved upstream signature raises."""
    register_kernel_warmup(warm_norm_kernels)
    register_kernel_warmup(warm_gate_kernels)
    register_kernel_warmup(warm_rotary_kernels)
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
    mlp_cls = modeling_muse_glimmer.MuseGlimmerTextMLP
    verify_upstream_parameters(mlp_cls.forward, ("self", "x"), patch)
    patch_layer_forward(mlp_cls, _build_mlp_forward(mlp_cls.forward))
    rotary = modeling_muse_glimmer.apply_rotary_pos_emb
    verify_upstream_parameters(rotary, ("q", "k", "cos", "sin", "unsqueeze_dim"), patch)
    modeling_muse_glimmer.apply_rotary_pos_emb = _build_rotary(rotary)
