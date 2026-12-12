"""Frozen weights a text-only training step never multiplies, held on the host while a single-process run trains: the
layer stacks of a composite's media towers, which the first media row brings back to the device."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from itertools import chain

import torch
from torch import nn

from halo.env import env_flag
from halo.models.introspection.module_tree import media_module_names

logger = logging.getLogger(__name__)


def uses_host_media_towers() -> bool:
    return env_flag("HALO_HOST_MEDIA_TOWERS", True)


def _is_idle(module: nn.Module, anchor: nn.Parameter | None) -> bool:
    """Whether ``module`` holds parameters, all frozen, none of them ``anchor``."""
    parameters = list(module.parameters())
    return bool(parameters) and not any(parameter.requires_grad or parameter is anchor for parameter in parameters)


def idle_media_stacks(model: nn.Module) -> list[tuple[nn.Module, nn.ModuleList]]:
    """``(tower, stack)`` for each outermost ``nn.ModuleList`` inside a media tower that trains nothing. A stack that
    holds the model's first parameter stays, as ``model.device`` reads that parameter. Stacks with shared parameters
    or buffers, or state on multiple devices, keep their existing placement."""
    anchor = next(model.parameters(), None)
    found: list[tuple[nn.Module, nn.ModuleList]] = []
    for name in media_module_names(model):
        tower = model.get_submodule(name)
        if any(parameter.requires_grad for parameter in tower.parameters()):
            continue
        stacks: list[nn.ModuleList] = []
        for module in tower.modules():
            nested = any(module is inner for outer in stacks for inner in outer.modules())
            if isinstance(module, nn.ModuleList) and not nested and _is_idle(module, anchor):
                stacks.append(module)
        found.extend((tower, stack) for stack in stacks)
    if not found:
        return []
    # Moving one registration of a tied tensor can move another user's state or break the tie.
    registrations = chain(model.named_parameters(remove_duplicate=False), model.named_buffers(remove_duplicate=False))
    counts = Counter(id(tensor) for _, tensor in registrations)
    eligible = []
    for tower, stack in found:
        device = next(stack.parameters()).device
        if all(counts[id(t)] == 1 and t.device == device for t in chain(stack.parameters(), stack.buffers())):
            eligible.append((tower, stack))
    return eligible


def _device_bytes(module: nn.Module) -> int:
    return sum(parameter.numel() * parameter.element_size() for parameter in module.parameters())


@contextmanager
def idle_weights_on_host(model: nn.Module, on_media_restore: Callable[[], None]) -> Iterator[int]:
    """Inside, the model's idle media stacks live on the host, under ``HALO_HOST_MEDIA_TOWERS`` and only from a CUDA
    device; yields the device bytes that freed. The first call of a media tower moves its stacks back for the rest of
    the block, after ``on_media_restore()``: the step then running measured its free memory without them. On exit
    every stack is back on its device."""
    away: list[tuple[nn.ModuleList, torch.device]] = []
    handles = []

    def restore_media(*_) -> None:
        if not away:
            return
        on_media_restore()
        logger.warning(
            f"A media row reached the model: {len(away)} media tower layer stack(s) return to the device for the rest "
            "of the run. Set HALO_HOST_MEDIA_TOWERS=0 for a run with media rows to hold them there from the start."
        )
        while away:
            stack, device = away.pop()
            stack.to(device)

    freed = 0
    try:
        for tower, stack in idle_media_stacks(model) if uses_host_media_towers() else []:
            device = next(stack.parameters()).device
            if device.type != "cuda":
                continue
            away.append((stack, device))
            stack.to("cpu")
            freed += _device_bytes(stack)
            handles.append(tower.register_forward_pre_hook(restore_media))
            handles.extend(layer.register_forward_pre_hook(restore_media) for layer in stack)
        if freed:
            # Each weight came back to the allocator as its own block: hand them to the device whole.
            torch.cuda.empty_cache()
            logger.info(f"{freed >> 20} MiB of frozen media tower layers are held on the host while the run trains.")
        yield freed
    finally:
        for handle in handles:
            handle.remove()
        for stack, device in away:
            stack.to(device)
