#!/usr/bin/env python
"""Causal attention with the GEMM backward on CUDA: its output and three input gradients against an fp64 copy of
masked matmul attention, no worse than mem-efficient SDPA's own autograd at the same dtype, on both forwards (SDPA's
below the GEMM forward's first length, the GEMM one from it), with several chunks of queries and with a wrong scale as
the control."""

import torch
import torch.nn.functional as F

import halo.kernels.causal_attention_backward as causal_attention_module
from halo.kernels.causal_attention_backward import causal_attention, runs_gemm_backward
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

# The reference row's global layers, cut in length: a KV group of two query heads at head_dim 512, and a length off
# a multiple of the kernel's column block.
BATCH, HEADS, KV_HEADS, DIM = 2, 4, 2, 512
SEQ = 1100
SCALES = (DIM**-0.5, 1.0)
DTYPES = (torch.bfloat16, torch.float16)
FLOOR = 2e-2
STOCK_ERROR_RATIO = 1.5
CONTROL_MARGIN = 5.0


def _inputs(dtype: torch.dtype, seq: int = SEQ):
    generator = torch.Generator(device="cuda").manual_seed(0)

    def draw(heads):
        return torch.randn(BATCH, heads, seq, DIM, generator=generator, device="cuda").to(dtype)

    return draw(HEADS), draw(KV_HEADS), draw(KV_HEADS), draw(HEADS).float()


def _matmul(query, key, value, scale):
    group = query.shape[1] // key.shape[1]
    key, value = key.repeat_interleave(group, dim=1), value.repeat_interleave(group, dim=1)
    scores = query @ key.transpose(-1, -2) * scale
    hidden = torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device).triu(1)
    return scores.masked_fill(hidden, float("-inf")).softmax(-1) @ value


def _stock(query, key, value, scale):
    group = query.shape[1] // key.shape[1]
    key, value = key.repeat_interleave(group, dim=1), value.repeat_interleave(group, dim=1)
    with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=False, enable_mem_efficient=True):
        return F.scaled_dot_product_attention(query, key, value, is_causal=True, scale=scale)


def _output_and_grads(attention, query, key, value, probe, scale):
    leaves = [tensor.detach().clone().requires_grad_() for tensor in (query, key, value)]
    out = attention(*leaves, scale)
    return out.detach(), *torch.autograd.grad((out.to(probe.dtype) * probe).sum(), leaves)


def _errors(dtype, attention, seq: int = SEQ):
    worst, worst_stock = 0.0, 0.0
    for scale in SCALES:
        query, key, value, probe = _inputs(dtype, seq)
        assert runs_gemm_backward(query, key, value)
        reference = _output_and_grads(_matmul, query.double(), key.double(), value.double(), probe.double(), scale)
        stock = _output_and_grads(_stock, query, key, value, probe, scale)
        ours = _output_and_grads(attention, query, key, value, probe, scale)
        worst = max(worst, *(fro_rel_err(a.double(), r) for a, r in zip(ours, reference, strict=True)))
        worst_stock = max(worst_stock, *(fro_rel_err(a.double(), r) for a, r in zip(stock, reference, strict=True)))
    return worst, worst_stock


def _with(name: str, value, fn):
    kept = getattr(causal_attention_module, name)
    setattr(causal_attention_module, name, value)
    try:
        return fn()
    finally:
        setattr(causal_attention_module, name, kept)


def _assert_matches(dtype, label):
    error, stock_error = _errors(dtype, causal_attention)
    assert error <= max(FLOOR, STOCK_ERROR_RATIO * stock_error), f"{label} {dtype}: {error:.2e} vs {stock_error:.2e}"


def test_sdpa_forward_and_gemm_backward_match_fp64(dtype):
    _assert_matches(dtype, "sdpa forward")


def test_gemm_forward_and_backward_match_fp64(dtype):
    _with("GEMM_FORWARD_MIN_SEQ", SEQ, lambda: _assert_matches(dtype, "gemm forward"))


def test_chunks_cover_every_query_once(dtype):
    """A budget of a few GEMM alignments of queries per chunk, on both forwards."""
    budget = (
        3 * causal_attention_module.GEMM_ALIGNMENT * BATCH * HEADS * SEQ * causal_attention_module._BYTES_PER_SCORE
    )
    for first_gemm_seq in (SEQ, SEQ + 1):
        _with(
            "CHUNK_BUDGET_BYTES",
            budget,
            lambda: _with("GEMM_FORWARD_MIN_SEQ", first_gemm_seq, lambda: _assert_matches(dtype, "chunked")),
        )


def test_value_only_adapter_matches_fp64(dtype):
    query, key, value, probe = _inputs(dtype, seq=17)
    value.requires_grad_()
    actual = torch.autograd.grad((causal_attention(query, key, value, 0.125) * probe).sum(), value)[0]
    reference_value = value.detach().double().requires_grad_()
    reference = _matmul(query.double(), key.double(), reference_value, 0.125)
    expected = torch.autograd.grad((reference * probe.double()).sum(), reference_value)[0]
    assert fro_rel_err(actual.double(), expected) < FLOOR


def test_a_wrong_scale_fails_the_comparison():
    dtype = torch.bfloat16

    def wrong(query, key, value, scale):
        return causal_attention(query, key, value, 1.5 * scale)

    for first_gemm_seq in (SEQ, SEQ + 1):
        error, stock_error = _with("GEMM_FORWARD_MIN_SEQ", first_gemm_seq, lambda: _errors(dtype, wrong))
        assert error > CONTROL_MARGIN * max(FLOOR, STOCK_ERROR_RATIO * stock_error), f"{error:.2e}"


@gpu_test_main(exact_world_size=1, prefix="causal_attention_backward", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype in DTYPES:
        record_check(checks, f"sdpa_forward[{dtype}]", lambda: test_sdpa_forward_and_gemm_backward_match_fp64(dtype))
        record_check(checks, f"gemm_forward[{dtype}]", lambda: test_gemm_forward_and_backward_match_fp64(dtype))
        record_check(checks, f"value_only[{dtype}]", lambda: test_value_only_adapter_matches_fp64(dtype))
        record_check(checks, f"chunks[{dtype}]", lambda: test_chunks_cover_every_query_once(dtype))
    record_check(checks, "wrong_scale", test_a_wrong_scale_fails_the_comparison)
    return {"checks": checks}


if __name__ == "__main__":
    run()
