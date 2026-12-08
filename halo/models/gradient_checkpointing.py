"""Recompute scopes shared by an activation checkpoint's two passes, and the gradient-checkpointing enable that
installs them. A scope makes the pass count an exact recompute signal and lets a layer replay first-pass results. Also
the input a reentrant checkpoint needs for its layer's trainable parameters to take a gradient, the forward
replacement that keeps a transformers layer checkpointing, and the plan that keeps the last layers' activations
where the device has measured room for them."""

from __future__ import annotations

import functools
import inspect
import threading
from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn as nn
from torch.utils._pytree import tree_leaves
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag
from halo.log import info_logger

logger = info_logger(__name__)

# The share of the device no plan spends: what the allocator loses to fragmentation.
DEVICE_MARGIN = 0.04
# What a plan charges is its measured bytes times this.
PLAN_SLACK = 1.05

_local = threading.local()


def _stack() -> list[RecomputeScope]:
    """Per thread, as the recompute pass runs on an autograd engine thread."""
    stack = getattr(_local, "stack", None)
    if stack is None:
        stack = _local.stack = []
    return stack


class RecomputeScope:
    """``slot(owner, name)`` hands out that owner's cache dict in call order within the pass: the first pass creates
    slots, the recompute re-reads them positionally. Keyed by checkpoint frame, as a 1F1B pipeline schedule keeps
    several microbatches in flight and the non-reentrant checkpoint runs both passes with grad enabled."""

    __slots__ = ("_slots", "_cursors", "_pass", "grad_enabled")

    def __init__(self):
        self._slots: dict[tuple[int, str], list[dict]] = {}
        self._cursors: dict[tuple[int, str], int] = {}
        self._pass = 0
        # Read before the checkpoint's internal no_grad, so this tells a training microbatch from a no_grad reference
        # or eval forward through the same checkpointed block.
        self.grad_enabled = torch.is_grad_enabled()

    @property
    def is_recompute(self) -> bool:
        return self._pass > 1

    def slot(self, owner: object, name: str) -> dict:
        key = (id(owner), name)
        index = self._cursors.get(key, 0)
        self._cursors[key] = index + 1
        slots = self._slots.setdefault(key, [])
        if index == len(slots):
            if self.is_recompute:
                raise RuntimeError(
                    f"{type(owner).__name__}: checkpoint recompute reached call {index + 1} of "
                    f"'{name}' but the original forward made only {len(slots)} — the recompute took "
                    f"a different path than the forward it must reproduce."
                )
            slots.append({})
        return slots[index]

    def __enter__(self) -> RecomputeScope:
        self._pass += 1
        self._cursors.clear()
        _stack().append(self)
        return self

    def __exit__(self, *exc_info) -> bool:
        _stack().pop()
        # The last pass that reads the slots; the reentrant checkpoint keeps this scope until the loss is dropped, and
        # with it every layer's replay cache, DeepEP receive buffers included.
        if self.is_recompute:
            self._slots.clear()
        return False


def current_graph_task() -> int:
    """``-1`` outside backward."""
    return torch._C._current_graph_task_id()


def in_backward_pass() -> bool:
    """A training forward reaching a layer here is a checkpoint recompute (the signal torch's FSDP2 uses)."""
    return current_graph_task() != -1


def active_recompute_scope() -> RecomputeScope | None:
    stack = _stack()
    return stack[-1] if stack else None


def counts_toward_expert_load() -> bool:
    """Inside a scope, the original pass of a grad-driven invocation; outside one, a grad-enabled pass, as a frozen
    reference forward would skew the balance. The scope's outer grad mode is read, as the reentrant checkpoint runs its
    original forward under ``no_grad``."""
    scope = active_recompute_scope()
    if scope is not None:
        return scope.grad_enabled and not scope.is_recompute
    return torch.is_grad_enabled()


def scoped_checkpoint_func(inner: Callable) -> Callable:
    """Wrapping the installed function keeps the checkpoint kwargs the model resolved, ``use_reentrant`` above all."""
    if getattr(inner, "_ep_scoped", False):
        return inner

    @functools.wraps(inner)
    def scoped(function: Callable, *args, **kwargs):
        scope = RecomputeScope()

        def in_scope(*call_args, **call_kwargs):
            with scope:
                return function(*call_args, **call_kwargs)

        return inner(in_scope, *args, **kwargs)

    scoped._ep_scoped = True
    return scoped


def install_recompute_scopes(model) -> int:
    """Run after the model's own ``gradient_checkpointing_enable``. Returns the checkpoint functions now scoped,
    already-scoped ones included, so a caller re-enabling GC can tell scopes in place from no checkpoint function."""
    installed = 0
    for module in model.modules():
        inner = getattr(module, "_gradient_checkpointing_func", None)
        if inner is None:
            continue
        module._gradient_checkpointing_func = scoped_checkpoint_func(inner)
        installed += 1
    return installed


def _split_enable_kwargs(
    gradient_checkpointing_kwargs: dict | None, every_n_layers: int = 1, offload: bool = False
) -> tuple[dict | None, int, bool]:
    """Left in the checkpoint kwargs they would reach ``torch.utils.checkpoint`` and fail the first recompute (TRL's
    re-enable passes the args dict unchanged)."""
    kwargs = dict(gradient_checkpointing_kwargs or {})
    every_n_layers = kwargs.pop("every_n_layers", every_n_layers)
    offload = kwargs.pop("offload", offload)
    return kwargs or None, every_n_layers, offload


def _scoped_enable(model: nn.Module, enable: Callable, kwargs_name: str) -> Callable:
    """``enable`` followed by the scope install, taking the checkpoint kwargs first or as ``kwargs_name``."""

    @functools.wraps(enable)
    def enable_with_scopes(checkpointing_kwargs=None, every_n_layers: int = 1, offload: bool = False, **named):
        checkpointing_kwargs = named.pop(kwargs_name, checkpointing_kwargs)
        kwargs, every_n_layers, offload = _split_enable_kwargs(checkpointing_kwargs, every_n_layers, offload)
        result = enable(**{kwargs_name: kwargs}, every_n_layers=every_n_layers, offload=offload, **named)
        install_recompute_scopes(model)
        return result

    enable_with_scopes._ep_scoped = True
    return enable_with_scopes


def _rescope_on_reenable(model: nn.Module) -> None:
    """A re-enable installs HF's bare checkpoint function, and online GRPO re-enables every step. Both spellings are
    wrapped: TRL calls ``gradient_checkpointing_enable``, transformers' Trainer ``activation_checkpointing_enable``."""
    for method, kwargs_name in (
        ("gradient_checkpointing_enable", "gradient_checkpointing_kwargs"),
        ("activation_checkpointing_enable", "activation_checkpointing_kwargs"),
    ):
        enable = getattr(model, method, None)
        if enable is not None and not getattr(enable, "_ep_scoped", False):
            setattr(model, method, _scoped_enable(model, enable, kwargs_name))


def enable_scoped_gradient_checkpointing(model: nn.Module, *, gradient_checkpointing_kwargs: dict) -> None:
    """An EP layer replays its DeepEP dispatch/combine from the scope, as a fresh all-to-all in the recompute would
    invalidate the handle the first pass's backward still holds."""
    if not hasattr(model, "gradient_checkpointing_enable"):
        raise RuntimeError(
            f"gradient_checkpointing=True but {type(model).__name__} has no "
            f"gradient_checkpointing_enable(): the EP path has already disabled HF Trainer's own GC "
            f"setup, so returning here would train with NO gradient checkpointing at the memory "
            f"profile of a run that asked for it. Disable gradient_checkpointing for this model."
        )

    kwargs, every_n_layers, offload = _split_enable_kwargs(gradient_checkpointing_kwargs)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs=kwargs, every_n_layers=every_n_layers, offload=offload
    )
    scoped = install_recompute_scopes(model)
    if scoped == 0:
        raise RuntimeError(
            f"gradient_checkpointing=True but {type(model).__name__}.gradient_checkpointing_enable() "
            f"installed no checkpoint function: EP's dispatch replay hangs off that function, so the "
            f"run would issue a second DeepEP dispatch inside backward and corrupt every gradient."
        )
    _rescope_on_reenable(model)
    logger.info(
        f"Gradient checkpointing enabled on {scoped} modules (kwargs={kwargs}, every_n_layers={every_n_layers})"
    )


def patch_layer_forward(owner: type, forward: Callable) -> None:
    """Replace ``owner.forward`` with ``forward``. transformers checkpoints a ``GradientCheckpointingLayer`` inside the
    wrapper its ``__init_subclass__`` puts around the class's ``forward``, and only while that wrapper is the class's
    outermost ``forward``. A bare replacement on such a layer therefore runs it unchecked with no error, so the
    replacement is wrapped the same way, and the wrapper it replaces passes through as an inner one."""
    owner.forward = forward
    if issubclass(owner, GradientCheckpointingLayer):
        GradientCheckpointingLayer.__init_subclass__.__func__(owner)


def _declares_non_reentrant(checkpoint_func: Callable) -> bool:
    """Read through :func:`scoped_checkpoint_func` to the ``partial`` transformers installs. A function that declares
    nothing counts as reentrant, as the input it then gets changes no gradient under a non-reentrant one."""
    while (wrapped := getattr(checkpoint_func, "__wrapped__", None)) is not None:
        checkpoint_func = wrapped
    return getattr(checkpoint_func, "keywords", {}).get("use_reentrant") is False


def _with_gradient_carrying_input(layer: GradientCheckpointingLayer, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """A reentrant checkpoint's outputs carry a gradient only if a positional input does. transformers' input-grad hook
    gives that to the text embedding and to a tower declaring ``get_input_embeddings``; any other layer behind frozen
    modules, a tower block behind its patch embedding above all, would keep its trainable parameters at no gradient, and
    a frozen one would drop a gradient arriving in another argument. A hidden state passed by keyword moves to the
    positional slot it names, and a detached alias leaves the caller's tensor out of the graph. A layer with nothing
    trainable and no gradient arriving takes no new input."""
    if any(isinstance(arg, torch.Tensor) and arg.requires_grad for arg in args):
        return args, kwargs
    if _declares_non_reentrant(layer._gradient_checkpointing_func):
        return args, kwargs
    if not args:
        first_parameter = next(iter(inspect.signature(layer.forward).parameters), None)
        if isinstance(kwargs.get(first_parameter), torch.Tensor):
            args = (kwargs[first_parameter],)
            kwargs = {name: value for name, value in kwargs.items() if name != first_parameter}
            if args[0].requires_grad:
                return args, kwargs
    arriving = any(isinstance(leaf, torch.Tensor) and leaf.requires_grad for leaf in tree_leaves((args, kwargs)))
    if not arriving and not any(param.requires_grad for param in layer.parameters()):
        return args, kwargs
    for index, arg in enumerate(args):
        if isinstance(arg, torch.Tensor) and arg.is_floating_point():
            return (*args[:index], arg.detach().requires_grad_(), *args[index + 1 :]), kwargs
    raise ValueError(
        f"{type(layer).__name__} trains or takes a gradient under reentrant gradient checkpointing, and takes no "
        f"floating tensor as its first argument or positionally, so its checkpoint's outputs could carry no gradient. "
        f"Pass its hidden state positionally, or train it without gradient checkpointing."
    )


def uses_selective_recompute() -> bool:
    return env_flag("HALO_SELECTIVE_RECOMPUTE", True)


class DeviceMemory(NamedTuple):
    """Bytes: in live tensors now, at their highest so far, within this process's reach, and on the device."""

    allocated: int
    peak: int
    reachable: int
    total: int


def read_device_memory(device: torch.device, restart_peak: bool = False) -> DeviceMemory | None:
    """None off CUDA. Reads counters only, with no synchronization; ``restart_peak`` first restarts the device's peak
    statistics, as the efficiency callback does at each step."""
    if device.type != "cuda":
        return None
    if restart_peak:
        torch.cuda.reset_peak_memory_stats(device)
    free, total = torch.cuda.mem_get_info(device)
    return DeviceMemory(
        torch.cuda.memory_allocated(device),
        torch.cuda.max_memory_allocated(device),
        free + torch.cuda.memory_reserved(device),
        total,
    )


def _carries_graph(value: object) -> bool:
    """A tensor of an autograd graph, or a tuple or list holding one."""
    if isinstance(value, tuple | list):
        return any(_carries_graph(item) for item in value)
    return isinstance(value, torch.Tensor) and value.grad_fn is not None


def _detached(value):
    if isinstance(value, tuple | list):
        return type(value)(_detached(item) for item in value)
    return value.detach() if isinstance(value, torch.Tensor) else value


def _is_shared_state(value: object) -> bool:
    """A mapping a layer may write to, ``dict`` or not (transformers' ``KVSharingDict`` is its own class)."""
    return callable(getattr(value, "items", None)) and hasattr(value, "__setitem__")


def _row_tokens(args: tuple, kwargs: dict) -> int:
    """Rows times positions of the first ``[rows, positions, width]`` floating tensor a layer is called with."""
    for leaf in tree_leaves((args, kwargs)):
        if isinstance(leaf, torch.Tensor) and leaf.is_floating_point() and leaf.dim() == 3:
            return leaf.shape[0] * leaf.shape[1]
    return 0


class RecomputePlan:
    """Per training step, what a checkpoint recompute is spared where the device has measured room for it. A frozen
    GEMM's output is cached by its first pass and replayed (``replays``), the widest inputs first, as a cached byte
    spares GEMM time in proportion to the input width. With every such output cached, the last layers of the forward
    run unchecked (``run_kept``): their activations stay, backward frees them before any recompute, and their GEMMs
    cache nothing.

    The budget is measured, never what happens to be free: a step with more tokens than any before runs fully
    checkpointed, and its transient (peak minus the step's start) is reserved from then on next to
    :data:`DEVICE_MARGIN` of the device; that step also counts the bytes of each frozen GEMM output; what a kept
    layer holds is measured whenever it is kept and charged per token, a layer not kept yet at the most its type has
    held (the first one runs alone), as one type's layers differ: Gemma 4's global layers save a score matrix. The first plans spend half the
    budget, and a step whose peak shows more spent than charged rescales every later charge by the ratio.
    Rank-local, so only a single-process run may drive it: FSDP2 needs every rank to run a layer equally often."""

    def __init__(self, read_memory: Callable[[torch.device, bool], DeviceMemory | None] = read_device_memory):
        self._read_memory = read_memory
        self._device: torch.device | None = None
        self._tokens = 0
        self._start = 0
        self._calibrating = False
        self._calibrated_tokens = 0
        self._transient = 0
        self._layers: list[tuple[int, type]] = []
        # By layer, and by layer type for a layer not yet kept: the widest of its type seen so far.
        self._layer_bytes_per_token: dict[int | type, float] = {}
        self._layer_measured_tokens: dict[int, int] = {}
        self._shared_state: dict[int, object] = {}
        self._replay_bytes: dict[int, int] = {}
        self._replay_allowance: dict[int, int] = {}
        self._kept: frozenset[int] = frozenset()
        self._logged = (0, 0)
        self._spent = 0
        self._cost_scale = 1.0
        self._measured = True
        self._verified = False

    @property
    def is_active(self) -> bool:
        return self._device is not None

    @property
    def kept_layers(self) -> int:
        return len(self._kept)

    def begin_step(self, tokens: int, device: torch.device) -> None:
        """Plan the step of ``tokens`` row positions about to run, and restart the device's peak statistics so
        ``end_step`` reads this step's own peak. A step without tokens, or off CUDA, plans nothing."""
        memory = self._read_memory(device, True) if tokens else None
        if memory is None:
            self._device = None
            return
        self._device, self._tokens, self._start = device, tokens, memory.allocated
        self._spent = 0
        self._calibrating = tokens > self._calibrated_tokens
        if self._calibrating:
            self._layers, self._replay_bytes, self._replay_allowance, self._kept = [], {}, {}, frozenset()
            return
        budget = memory.reachable - int(DEVICE_MARGIN * memory.total) - memory.allocated - self._transient
        if not self._verified:
            budget //= 2
        budget = int(budget / (self._cost_scale * PLAN_SLACK))
        scale = tokens / self._calibrated_tokens
        replay_bytes = {width: int(nbytes * scale) for width, nbytes in self._replay_bytes.items()}
        # A kept layer opens no checkpoint, so its GEMMs replay nothing: what they would have cached keeps more layers.
        kept: frozenset[int] = frozenset()
        while True:
            left, allowance = budget, {}
            for width in sorted(replay_bytes, reverse=True):
                needed = replay_bytes[width] * (len(self._layers) - len(kept)) // max(len(self._layers), 1)
                allowance[width] = max(0, min(needed, left))
                left -= needed
            more, cost = self._kept_within(left, tokens)
            if len(more) <= len(kept):
                break
            kept = more
        self._replay_allowance, self._spent = allowance, cost
        replayed = sum(self._replay_allowance.values()) >> 20
        if (len(kept), replayed) != self._logged:
            self._logged = (len(kept), replayed)
            logger.info(
                f"Selective recompute at {tokens} tokens: {len(kept)} of {len(self._layers)} checkpointed layers keep "
                f"their activations and up to {replayed} MiB of frozen GEMM outputs are replayed, beside "
                f"{memory.allocated >> 20} MiB held at the step's start and {self._transient >> 20} MiB reserved for "
                f"a checkpointed step, of {memory.reachable >> 20} MiB in reach (costs scaled {self._cost_scale:.2f})."
            )
        self._kept = kept

    def end_step(self) -> None:
        """Read the peak of the step ``begin_step`` planned, after its backward. A fully checkpointed step gives the
        transient to reserve; a planned one gives what it spent as the device saw it, against what the plan charged.
        The plan then rests until the next ``begin_step``, so a forward outside a training step spends nothing.

        A kept layer runs in the step's own graph, so a tensor it leaves in a mapping handed to every layer (Gemma 4's
        shared key/value states) ties that graph to the checkpointed layers' closures, which hold the same mapping: a
        cycle through autograd nodes that Python's collector cannot see, a layer's keys and a mask leaked per step.
        Those entries are detached here, after the backward that needed them."""
        if self._device is None:
            return
        peak = self._read_memory(self._device, False).peak
        self._device = None
        for state in self._shared_state.values():
            for name, value in list(state.items()):
                if _carries_graph(value):
                    state[name] = _detached(value)
        self._shared_state.clear()
        if self._calibrating:
            self._transient = max(self._transient, peak - self._start)
            self._calibrated_tokens = self._tokens
        elif self._spent:
            self._cost_scale = max(self._cost_scale, (peak - self._start - self._transient) / self._spent)
            self._verified = self._measured

    def replays(self, in_features: int, nbytes: int) -> bool:
        """Whether a frozen GEMM over ``in_features`` caches its ``nbytes`` output for this step's recompute, charged
        to the step's allowance. Asked by the first pass only."""
        if self._calibrating:
            self._replay_bytes[in_features] = self._replay_bytes.get(in_features, 0) + nbytes
            return False
        left = self._replay_allowance.get(in_features, 0)
        if nbytes > left:
            return False
        self._replay_allowance[in_features] = left - nbytes
        self._spent += nbytes
        return True

    def run_kept(self, layer: GradientCheckpointingLayer, call: Callable, args: tuple, kwargs: dict):
        """``(True, output)`` of ``layer`` run unchecked where this step keeps it, else ``(False, None)``. A
        calibrating step records the layers that take the step's tokens."""
        if self._device is None or in_backward_pass():
            return False, None
        if self._calibrating:
            if _row_tokens(args, kwargs) == self._tokens:
                self._layers.append((id(layer), type(layer)))
            return False, None
        if id(layer) not in self._kept or _row_tokens(args, kwargs) != self._tokens:
            return False, None
        # Each read of the device's counters costs a short row's layer a tenth of its time, so a layer is measured again
        # only on a step of more tokens than it has been measured at.
        measures = self._tokens > self._layer_measured_tokens.get(id(layer), 0)
        before = self._read_memory(self._device, False).allocated if measures else 0
        layer.gradient_checkpointing = False
        try:
            output = call(layer, *args, **kwargs)
        finally:
            layer.gradient_checkpointing = True
        # What it wrote into a mapping its checkpointed neighbours' closures hold too is detached in ``end_step``.
        self._shared_state.update((id(value), value) for value in kwargs.values() if _is_shared_state(value))
        if measures:
            held = (self._read_memory(self._device, False).allocated - before) / self._tokens
            self._layer_measured_tokens[id(layer)] = self._tokens
            for key in (id(layer), type(layer)):
                self._layer_bytes_per_token[key] = max(held, self._layer_bytes_per_token.get(key, 0.0))
        return True, output

    def _kept_within(self, budget: int, tokens: int) -> tuple[frozenset[int], int]:
        """The last layers of the forward ``budget`` keeps, and what they are charged."""
        kept, spent = set(), 0
        self._measured = True
        for layer_id, layer_type in reversed(self._layers):
            per_token = self._layer_bytes_per_token.get(layer_id, self._layer_bytes_per_token.get(layer_type))
            if per_token is not None:
                cost = int(per_token * tokens)
            elif self._measured:
                # Its recompute fits the reserved transient, so its activations do: one such layer a step.
                cost = self._transient
            else:
                break
            if cost > budget - spent:
                break
            spent += cost
            self._measured = per_token is not None
            kept.add(layer_id)
        return frozenset(kept), spent


recompute_plan = RecomputePlan()


def frozen_gemm_replay_slot(owner: nn.Module, rows: torch.Tensor, weight: torch.Tensor) -> dict | None:
    """The cache the two passes of the open checkpoint share for ``owner``'s product of ``rows`` with a frozen
    ``weight``, where this step's plan replays it: empty in the first pass, which stores what the recompute reads.
    None where the plan spends nothing on it or no checkpoint is open; both passes get the first pass's answer."""
    scope = active_recompute_scope()
    if scope is None or not scope.grad_enabled or not recompute_plan.is_active or weight.requires_grad:
        return None
    slot = scope.slot(owner, "frozen_gemm")
    if not scope.is_recompute:
        slot["replays"] = recompute_plan.replays(
            weight.shape[1], rows.shape[0] * weight.shape[0] * rows.element_size()
        )
    return slot if slot["replays"] else None


_stock_layer_call = GradientCheckpointingLayer.__call__


@functools.wraps(_stock_layer_call)
def _call_with_gradient_carrying_input(self, *args, **kwargs):
    if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
        kept, output = recompute_plan.run_kept(self, _stock_layer_call, args, kwargs)
        if kept:
            return output
        args, kwargs = _with_gradient_carrying_input(self, args, kwargs)
    return _stock_layer_call(self, *args, **kwargs)


# At import, as every trainer imports this module and every transformers layer that checkpoints itself runs this call.
GradientCheckpointingLayer.__call__ = _call_with_gradient_carrying_input
