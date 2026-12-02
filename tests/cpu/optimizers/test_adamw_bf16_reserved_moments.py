#!/usr/bin/env python
"""AdamWBF16 takes its moments' memory when it is built and adopts it in the first step: which parameters it reserves
for, that the optimizer still starts with no state, the adoption, and what a loaded or written-in state leaves of it."""

import copy
import gc
import weakref

import pytest
import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16

_PARAMS = (((40, 24), torch.bfloat16), ((24,), torch.bfloat16), ((8, 24), torch.float32))
_STEPS = 3


class _CudaParameter(nn.Parameter):
    """A CPU parameter that reads as on CUDA, which is all the reservation asks of it."""

    @property
    def is_cuda(self):
        return True


def _build(parameter_cls: type[nn.Parameter] = _CudaParameter) -> tuple[list[nn.Parameter], AdamWBF16]:
    """The eager step, so a parameter that only reads as on CUDA never reaches the kernel."""
    generator = torch.Generator().manual_seed(0)
    params = [parameter_cls(torch.randn(shape, generator=generator).to(dtype)) for shape, dtype in _PARAMS]
    groups = [{"params": params, "param_names": [f"p{i}" for i in range(len(params))]}]
    return params, AdamWBF16(groups, lr=1e-2, use_triton=False)


def _step(params: list[nn.Parameter], optimizer: AdamWBF16, step: int) -> None:
    generator = torch.Generator().manual_seed(step)
    for p in params:
        p.grad = torch.randn(p.shape, generator=generator).to(p.dtype)
    optimizer.step()


def _assert_same_run(params, optimizer, twin_params, twin) -> None:
    for p, q in zip(params, twin_params, strict=True):
        assert torch.equal(p, q)
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(optimizer.state[p][key], twin.state[q][key])
        assert optimizer.state[p]["step"] == twin.state[q]["step"]


def test_the_build_reserves_zero_moments_for_cuda_parameters_and_keeps_no_state():
    params, optimizer = _build()
    assert not optimizer.state and not optimizer.state_dict()["state"]
    assert {id(p) for p in optimizer._reserved_moments} == {id(p) for p in params}
    for p, moments in optimizer._reserved_moments.items():
        assert len(moments) == 2 and moments[0] is not moments[1]
        for moment in moments:
            assert moment.shape == p.shape and moment.dtype == p.dtype and not moment.any()


def test_a_parameter_off_cuda_gets_its_moments_in_the_first_step():
    params, optimizer = _build(nn.Parameter)
    assert not optimizer._reserved_moments
    _step(params, optimizer, 1)
    assert all(optimizer.state[p]["exp_avg"].shape == p.shape for p in params)


def test_the_first_step_adopts_the_reserved_moments():
    params, optimizer = _build()
    reserved = dict(optimizer._reserved_moments)
    _step(params, optimizer, 1)
    assert not optimizer._reserved_moments
    for p in params:
        assert optimizer.state[p]["exp_avg"] is reserved[p][0]
        assert optimizer.state[p]["exp_avg_sq"] is reserved[p][1]


def test_adopted_moments_step_as_ones_built_in_the_first_step():
    params, optimizer = _build()
    twin_params, twin = _build()
    twin._reserved_moments.clear()
    for step in range(1, _STEPS + 1):
        _step(params, optimizer, step)
        _step(twin_params, twin, step)
    _assert_same_run(params, optimizer, twin_params, twin)


def test_a_loaded_state_takes_the_place_of_the_reservation():
    source_params, source = _build()
    _step(source_params, source, 1)
    params, optimizer = _build()
    with torch.no_grad():
        for p, q in zip(params, source_params, strict=True):
            p.copy_(q)
    reserved = weakref.ref(next(iter(optimizer._reserved_moments.values()))[0])
    optimizer.load_state_dict(copy.deepcopy(source.state_dict()))
    gc.collect()
    assert not optimizer._reserved_moments and reserved() is None, "a resume holds the reserved moments too"
    _step(source_params, source, 2)
    _step(params, optimizer, 2)
    _assert_same_run(params, optimizer, source_params, source)


def test_a_step_drops_the_reservation_a_written_in_state_left_unadopted():
    params, optimizer = _build()
    written = {"step": 3, "exp_avg": torch.zeros_like(params[0]), "exp_avg_sq": torch.zeros_like(params[0])}
    optimizer.state[params[0]] = written
    _step(params, optimizer, 1)
    assert not optimizer._reserved_moments
    assert optimizer.state[params[0]]["step"] == 4 and optimizer.state[params[0]]["exp_avg"] is written["exp_avg"]
    assert optimizer.state[params[1]]["step"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
