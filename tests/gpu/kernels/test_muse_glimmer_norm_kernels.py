#!/usr/bin/env python
"""Muse Glimmer's sandwich norm and query and key norm on the grouped RMS-norm kernels against upstream's formula in
fp64 and upstream's own forward, forward and backward, then the tiny model with the kernels on and off through LoRA,
both checkpointing modes and FSDP2, and the kernels' compile count after the warm-up."""

import contextlib
import copy
import os
from unittest import mock

import torch
from peft import LoraConfig, get_peft_model
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels import gated_residual as kernels
from halo.kernels.gated_residual import grouped_rms_norm
from halo.models.families import muse_glimmer as family
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches, warm_norm_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

KNOB = "HALO_MUSE_GLIMMER_NORM_KERNELS"
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what upstream's form loses at the same
# dtype against fp64, whichever is larger.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3}
STOCK_ERROR_RATIO = 1.5
# Upstream's own forward sits within this of the fp64 reference, so a reference that is not upstream's formula fails.
UPSTREAM_ERROR_CEILINGS = {torch.float32: 1e-6, torch.bfloat16: 1e-2}
# What a wrongly computed norm must miss the same bound by.
CONTROL_MARGIN = 10.0
# Heads of the query norm the negative control normalizes as one row.
CONTROL_HEADS = 4
# Sandwich widths: the release's, one off the 512 tile and one past it.
WIDTHS = (6656, 300, 1100)
# Heads and head width of a query or key norm: the release's two, the tiny model's, and counts off a power of two.
HEAD_LAYOUTS = ((32, 128), (2, 128), (4, 32), (3, 70))
# Batch and tokens, down to one row.
ROW_SHAPES = ((1, 1), (2, 19), (1, 130))
MODEL_FP32_LOSS_TOL = 1e-5
MODEL_FP32_GRAD_TOL = 1e-4
_KERNEL_FUNCTIONS = (kernels._norm_fwd_kernel, kernels._norm_bwd_kernel)
_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@contextlib.contextmanager
def knob(value: str):
    previous = os.environ.get(KNOB)
    os.environ[KNOB] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(KNOB)
        else:
            os.environ[KNOB] = previous


def _sandwich(width: int, dtype: torch.dtype, *, trained: bool = True) -> torch.nn.Module:
    torch.manual_seed(width)
    norm = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(width, eps=1e-5).cuda()
    with torch.no_grad():
        norm.weight.normal_(std=0.3)
    return norm.to(dtype).requires_grad_(trained)


def _stream(rows: tuple[int, int], width: int, dtype: torch.dtype) -> torch.Tensor:
    x = torch.randn(*rows, width, generator=torch.Generator(device="cuda").manual_seed(3), device="cuda") * 3
    x[0, 0] = 0  # A row of zeros, as an all-padding position's.
    return x.to(dtype)


def _exact_norm(module: torch.nn.Module, states: torch.Tensor) -> torch.Tensor:
    """Upstream's formula in the precision of ``states``, where upstream's forward computes in fp32 whatever it is fed."""
    normed = states * torch.rsqrt(states.pow(2).mean(-1, keepdim=True) + module.eps)
    return normed * (1.0 + module.weight) if hasattr(module, "weight") else normed


def _vjp(module: torch.nn.Module, x: torch.Tensor, mode: str, view=lambda t: t, forward=torch.nn.Module.__call__):
    """Output, input gradient and weight gradient of one norm for a fixed cotangent."""
    module.zero_grad()
    x = x.detach().clone().requires_grad_()
    with knob(mode):
        out = forward(module, view(x))
    cotangent = torch.randn(out.shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")
    out.backward(cotangent.to(out.dtype))
    grads = [p.grad for p in module.parameters() if p.grad is not None]
    return [out.detach(), x.grad, *grads]


def _worst(candidate: list, reference: list) -> float:
    assert len(candidate) == len(reference)
    return max(fro_rel_err(tensor, ref) for tensor, ref in zip(candidate, reference, strict=True) if ref.norm() > 0)


def _heads_view(heads: int, head_dim: int):
    return lambda projection: projection.view(*projection.shape[:2], heads, head_dim).transpose(1, 2)


def _fp64_reference(module: torch.nn.Module, x: torch.Tensor, view) -> list[torch.Tensor]:
    return _vjp(copy.deepcopy(module).double(), x.double(), "0", view, _exact_norm)


def _compare(module: torch.nn.Module, x: torch.Tensor, view=lambda t: t) -> tuple[float, float]:
    """The worst error of the kernel path and of upstream's against the fp64 reference; the kernel must have run."""
    reference = _fp64_reference(module, x, view)
    stock = _vjp(module, x, "0", view)
    assert _worst(stock, reference) <= UPSTREAM_ERROR_CEILINGS[x.dtype], "the reference is not upstream's formula"
    with mock.patch.object(family, "grouped_rms_norm", wraps=grouped_rms_norm) as kernel:
        fused = _vjp(module, x, "1", view)
    assert kernel.call_count == 1, "the kernel path fell back to upstream's forward"
    return _worst(fused, reference), _worst(stock, reference)


def _cases(dtype: torch.dtype):
    for rows in ROW_SHAPES:
        for width in WIDTHS:
            yield f"sandwich {width} {rows}", _sandwich(width, dtype), _stream(rows, width, dtype), lambda t: t
        for heads, head_dim in HEAD_LAYOUTS:
            qk = modeling_muse_glimmer.MuseGlimmerRMSNorm(eps=1e-6, with_scale=False)
            x = _stream(rows, heads * head_dim, dtype)
            yield f"qk {heads}x{head_dim} {rows}", qk, x, _heads_view(heads, head_dim)


def test_norms_match_fp64_no_worse_than_upstream(dtype):
    for label, module, x, view in _cases(dtype):
        error, stock_error = _compare(module, x, view)
        bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * stock_error)
        assert error <= bound, f"{dtype} {label}: {error:.2e} against upstream's {stock_error:.2e}"


def test_the_kernel_path_runs_for_trained_and_frozen_weights():
    for trained in (True, False):
        module = _sandwich(300, torch.bfloat16, trained=trained)
        error, stock_error = _compare(module, _stream((2, 19), 300, torch.bfloat16))
        assert error <= max(FLOORS[torch.bfloat16], STOCK_ERROR_RATIO * stock_error), trained


def test_calls_the_kernels_cannot_run_return_upstreams_bits():
    upstream = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward.__wrapped__
    module, x = _sandwich(300, torch.float32), _stream((2, 19), 300, torch.float32)
    with mock.patch.object(family, "grouped_rms_norm", side_effect=AssertionError("the kernel took the call")):
        with knob("0"):
            assert torch.equal(module(x), upstream(module, x)), "knob off"
        with knob("1"):
            assert torch.equal(module(x.bfloat16()), upstream(module, x.bfloat16())), (
                "activations off the weight's dtype"
            )
            assert torch.equal(module.cpu()(x.cpu()), upstream(module, x.cpu())), "off CUDA"


def _weightless_norm(rows, weight, eps, groups):
    return grouped_rms_norm(rows, weight * 0, eps, groups)


def _whole_token_norm(rows, weight, eps, groups):
    heads = CONTROL_HEADS
    return grouped_rms_norm(rows.view(-1, heads * rows.shape[-1]), weight.repeat(heads), eps, 1).view_as(rows)


def test_negative_controls_fail_the_comparison():
    """A norm that drops its weight, and one over a token's whole row where each head is a row, miss the bound."""
    dtype = torch.bfloat16
    module, x = _sandwich(300, dtype), _stream((2, 19), 300, dtype)
    qk = modeling_muse_glimmer.MuseGlimmerRMSNorm(eps=1e-6, with_scale=False)
    cases = (
        (module, x, lambda t: t, _weightless_norm),
        (qk, _stream((2, 19), CONTROL_HEADS * 32, dtype), _heads_view(CONTROL_HEADS, 32), _whole_token_norm),
    )
    for norm, stream, view, wrong in cases:
        reference = _fp64_reference(norm, stream, view)
        stock_error = _worst(_vjp(norm, stream, "0", view), reference)
        with mock.patch.object(family, "grouped_rms_norm", wrong):
            error = _worst(_vjp(norm, stream, "1", view), reference)
        assert error > CONTROL_MARGIN * max(FLOORS[dtype], STOCK_ERROR_RATIO * stock_error), f"{error:.2e}"


def test_runs_repeat_bitwise():
    module, x = _sandwich(1100, torch.bfloat16), _stream((2, 130), 1100, torch.bfloat16)
    first, second = _vjp(module, x, "1"), _vjp(module, x, "1")
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


def _tiny_model(dtype: torch.dtype = torch.float32) -> torch.nn.Module:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).cuda().to(dtype)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm):
                module.weight.normal_(std=0.3)
    return model.train()


def _batch(model: torch.nn.Module, rows: tuple[int, int] = (2, 19)) -> dict:
    generator = torch.Generator().manual_seed(5)
    input_ids = torch.randint(5, model.config.text_config.vocab_size, rows, generator=generator).cuda()
    return {"input_ids": input_ids, "labels": input_ids.clone()}


def _norm_counts(model: torch.nn.Module) -> tuple[int, int]:
    """Kernel-run norms of one forward of the model's text layers: four sandwich norms and a query and a key norm a
    layer, each run again in a checkpoint's recompute."""
    layers = sum(isinstance(m, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer) for m in model.modules())
    return 6 * layers, 12 * layers


def _loss_and_grads(model: torch.nn.Module, batch: dict, mode: str, *, recomputed: bool = False):
    """Loss and gradients of one step. In mode ``1`` every norm of every layer must have run the kernels, so a silent
    fallback cannot make the modes agree."""
    model.zero_grad()
    torch.manual_seed(7)
    with knob(mode), mock.patch.object(family, "grouped_rms_norm", wraps=grouped_rms_norm) as norm:
        loss = model(use_cache=False, **batch).loss
        loss.backward()
    expected = _norm_counts(model)[int(recomputed)] if mode == "1" else 0
    assert norm.call_count == expected, f"{norm.call_count} of {expected} norm runs used the kernels"
    grads = {n: p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad for n, p in model.named_parameters()}
    return loss.item(), {n: g.detach().clone() for n, g in grads.items() if g is not None}


def _assert_grads_agree(grads: dict, reference: dict, label: str) -> None:
    assert grads.keys() == reference.keys()
    worst = max(fro_rel_err(grads[n], g) for n, g in reference.items() if g.norm() > 0)
    assert worst < MODEL_FP32_GRAD_TOL, f"{label}: {worst:.2e}"


def _assert_models_agree(model: torch.nn.Module, batch: dict, label: str, *, recomputed: bool = False) -> None:
    stock_loss, stock = _loss_and_grads(model, batch, "0")
    loss, grads = _loss_and_grads(model, batch, "1", recomputed=recomputed)
    assert abs(loss - stock_loss) <= MODEL_FP32_LOSS_TOL * abs(stock_loss), (label, loss, stock_loss)
    _assert_grads_agree(grads, stock, label)


def test_no_compile_after_the_warm_up_for_any_row_or_head_count():
    for dtype in FLOORS:
        model = _tiny_model(dtype)
        _clear_kernel_caches()
        assert _compiled_binaries() == 0
        with knob("1"):
            warm_norm_kernels(model)
        warm = _compiled_binaries()
        assert warm > 0, f"{dtype}: the warm-up compiled nothing"
        for rows in ((1, 1), (2, 19), (2, 32)):
            _loss_and_grads(model, _batch(model, rows), "1")
        # A tensor-parallel rank holds a share of a projection's heads; a head is a row, so no count compiles a binary.
        attention = next(m for m in model.modules() if isinstance(m, modeling_muse_glimmer.MuseGlimmerTextAttention))
        with mock.patch.object(family, "grouped_rms_norm", wraps=grouped_rms_norm) as kernel:
            for heads in (1, 3, 16, 48):
                states = _stream((2, 19), heads * attention.head_dim, dtype)
                _vjp(attention.qk_norm, states, "1", _heads_view(heads, attention.head_dim))
        assert kernel.call_count == 4, "a head count fell back to upstream's forward"
        assert _compiled_binaries() == warm, f"{dtype}: {_compiled_binaries() - warm} binaries compiled after warm-up"


def test_a_removed_warm_up_is_caught_by_the_count():
    """Negative control: with no warm-up the first step compiles, so the count above would fail."""
    model = _tiny_model()
    _clear_kernel_caches()
    _loss_and_grads(model, _batch(model), "1")
    assert _compiled_binaries() > 0


def test_model_matches_upstream(model):
    _assert_models_agree(model, _batch(model), "plain")


def _lora_model(model: torch.nn.Module) -> torch.nn.Module:
    targets = [
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and "language_model" in name and name.endswith(_LORA_TARGETS)
    ]
    torch.manual_seed(3)
    peft_model = get_peft_model(copy.deepcopy(model), LoraConfig(r=4, lora_dropout=0.05, target_modules=targets))
    with torch.no_grad():
        for name, parameter in peft_model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.02)
    return peft_model


def test_lora_under_checkpointing_matches_upstream(model, reentrant):
    """The reference row's shape: frozen norm weights, adapters on every projection and a checkpointed layer."""
    peft_model = _lora_model(model)
    batch = _batch(peft_model)
    _, plain = _loss_and_grads(peft_model, batch, "1")
    assert any("lora_A" in n and g.abs().sum() > 0 for n, g in plain.items())
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    peft_model.train()
    _assert_models_agree(peft_model, batch, f"lora reentrant={reentrant}", recomputed=True)
    _, checkpointed = _loss_and_grads(peft_model, batch, "1", recomputed=True)
    _assert_grads_agree(checkpointed, plain, f"checkpointed against plain, reentrant={reentrant}")


def test_fsdp2_matches_a_plain_run(model):
    """The layer's pre-forward hook hands the norms plain parameters, so the kernels see no DTensor and run."""
    batch = _batch(model)
    _, plain = _loss_and_grads(model, batch, "1")
    mesh = DeviceMesh("cuda", [0])
    for reshard in (False, True):
        sharded = copy.deepcopy(model)
        layers = [m for m in sharded.modules() if isinstance(m, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer)]
        for layer in layers:
            fully_shard(layer, mesh=mesh, reshard_after_forward=reshard)
        fully_shard(sharded, mesh=mesh, reshard_after_forward=reshard)
        assert isinstance(layers[0].input_layernorm.weight, DTensor)
        _, grads = _loss_and_grads(sharded, batch, "1")
        _assert_grads_agree(grads, plain, f"reshard={reshard}")


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_norm_kernels", partial_state=False)
def run(ctx) -> dict:
    apply_muse_glimmer_patches()
    checks: dict[str, bool] = {}
    for dtype in FLOORS:
        record_check(checks, f"matches_fp64[{dtype}]", lambda: test_norms_match_fp64_no_worse_than_upstream(dtype))
    record_check(checks, "trained_and_frozen", test_the_kernel_path_runs_for_trained_and_frozen_weights)
    record_check(checks, "fallbacks", test_calls_the_kernels_cannot_run_return_upstreams_bits)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up_for_any_row_or_head_count)
    record_check(checks, "no_warm_up_compiles_in_a_step", test_a_removed_warm_up_is_caught_by_the_count)
    model = _tiny_model()
    record_check(checks, "model", lambda: test_model_matches_upstream(model))
    for reentrant in (True, False):
        record_check(
            checks,
            f"lora_checkpointing[reentrant={reentrant}]",
            lambda: test_lora_under_checkpointing_matches_upstream(model, reentrant),
        )
    record_check(checks, "fsdp2", lambda: test_fsdp2_matches_a_plain_run(model))
    return {"checks": checks}


if __name__ == "__main__":
    run()
