#!/usr/bin/env python
"""AdamWBF16's reserved moments on CUDA: the memory a step's gradients free goes back to the device, where moments
first allocated in that step pin it, and the fused step over adopted moments writes the bits of one over moments
built in the step."""

import gc

import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16
from tests.common.harness import gpu_test_main, record_check

# One rank-64 LoRA matrix of a 6656-wide projection in bf16, 0.81 MiB: the allocator's small pool, two to a segment.
NUMEL = 64 * 6656
COUNT = 96
STEPS = 3
MIB = 2**20


def _build(reserve: bool) -> tuple[list[nn.Parameter], AdamWBF16]:
    generator = torch.Generator(device="cuda").manual_seed(0)
    values = torch.randn(COUNT, NUMEL, generator=generator, device="cuda").to(torch.bfloat16)
    params = [nn.Parameter(row.clone()) for row in values]
    optimizer = AdamWBF16([(f"p{i}", p) for i, p in enumerate(params)], lr=1e-2)
    if not reserve:
        optimizer._reserved_moments.clear()
    return params, optimizer


def _cached() -> float:
    """MiB the allocator holds and cannot hand back to the device."""
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return (torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / MIB


def _pinned_after_one_step(reserve: bool) -> float:
    """What one step leaves pinned once its gradients are freed. Its backward allocates each gradient beside a
    transient of its size, freed before the step, as a layer's activations are."""
    before = _cached()
    params, optimizer = _build(reserve)
    transients = []
    for p in params:
        p.grad = torch.ones_like(p)
        transients.append(torch.empty_like(p))
    del transients
    optimizer.step()
    for p in params:
        p.grad = None
    return _cached() - before


def test_reserved_moments_leave_the_gradients_memory_to_the_device():
    gradients = COUNT * NUMEL * 2 / MIB
    reserved, in_step = _pinned_after_one_step(True), _pinned_after_one_step(False)
    assert in_step - reserved > 0.5 * gradients, (
        f"moments built in the step pin {in_step:.0f} MiB and reserved ones {reserved:.0f} MiB of a step whose "
        f"gradients hold {gradients:.0f} MiB"
    )


def test_adopted_moments_step_bit_for_bit_as_ones_built_in_the_step():
    (params, optimizer), (twin_params, twin) = _build(True), _build(False)
    assert optimizer._reserved_moments and not optimizer.state
    for step in range(1, STEPS + 1):
        generator = torch.Generator(device="cuda").manual_seed(step)
        for p, q in zip(params, twin_params, strict=True):
            p.grad = torch.randn(NUMEL, generator=generator, device="cuda").to(torch.bfloat16)
            q.grad = p.grad.clone()
        optimizer.step()
        twin.step()
    assert not optimizer._reserved_moments
    for p, q in zip(params, twin_params, strict=True):
        assert torch.equal(p, q)
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(optimizer.state[p][key], twin.state[q][key])


@gpu_test_main(exact_world_size=1, prefix="adamw_bf16_moment_placement", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "gradients_memory_released", test_reserved_moments_leave_the_gradients_memory_to_the_device)
    record_check(checks, "bitwise_as_built_in_step", test_adopted_moments_step_bit_for_bit_as_ones_built_in_the_step)
    return {"checks": checks}


if __name__ == "__main__":
    run()
