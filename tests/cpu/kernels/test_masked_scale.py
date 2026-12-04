#!/usr/bin/env python
"""``masked_scale`` off CUDA is the eager ``values * mask * scale`` of ``torch.native_dropout``'s backward, bit for
bit, in place or not."""

import pytest
import torch

from halo.kernels.masked_scale import masked_scale, runs_masked_scale_kernel

RATE = 0.3
SCALE = 1.0 / (1.0 - RATE)


def _values(dtype: torch.dtype) -> torch.Tensor:
    return torch.randn(3, 5, 7, generator=torch.Generator().manual_seed(0)).to(dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_off_cuda_it_is_the_dropout_backward_of_its_mask(dtype):
    values = _values(dtype)
    mask = torch.rand(values.shape, generator=torch.Generator().manual_seed(1)) > RATE
    assert not runs_masked_scale_kernel(values, mask) and 0 < mask.sum() < mask.numel()
    stock = torch.ops.aten.native_dropout_backward(values, mask, SCALE)
    out = masked_scale(values, mask, SCALE)
    assert out is not values and torch.equal(out, stock)
    assert torch.equal(out.signbit(), stock.signbit()), "a dropped cell keeps its sign"
    assert not torch.equal(out, values * SCALE)


def test_in_place_writes_the_values_it_was_given():
    values = _values(torch.float32)
    mask = torch.rand(values.shape, generator=torch.Generator().manual_seed(2)) > RATE
    expected = values * mask * SCALE
    assert masked_scale(values, mask, SCALE, inplace=True) is values
    assert torch.equal(values, expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
