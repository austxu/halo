"""What the preparation tool leaves out around a tokenizer load: the second parse of a ``tokenizer.json`` that
transformers reads once for its added tokens and once for its model, and the collector's walks over the objects the
load builds and the bake keeps."""

import contextlib
import gc
import json
from collections.abc import Iterator

from transformers import tokenization_utils_base, tokenization_utils_tokenizers

# The modules whose reads of one tokenizer file a load repeats.
_LOADER_MODULES = (tokenization_utils_base, tokenization_utils_tokenizers)


class _JsonParsedOnce:
    """The ``json`` module, with a ``load`` that parses a named file once and hands every later read the same
    object."""

    def __init__(self) -> None:
        self._parsed: dict[str, object] = {}

    def __getattr__(self, name: str):
        return getattr(json, name)

    def load(self, handle, **kwargs):
        name = getattr(handle, "name", None)
        if kwargs or not isinstance(name, str):
            return json.load(handle, **kwargs)
        if name not in self._parsed:
            self._parsed[name] = json.load(handle)
        return self._parsed[name]


@contextlib.contextmanager
def patch_tokenizer_file_parsing() -> Iterator[None]:
    """Within the block a tokenizer load parses each of its JSON files once, and at its end the loader's modules hold
    the ``json`` they held before it. The loader's reads share the parsed object, which is sound while they keep to
    their own parts of it: the first takes the added tokens out, the second reads the model, the normalizer and the
    post-processor."""
    held = [module.json for module in _LOADER_MODULES]
    parsed_once = _JsonParsedOnce()
    for module in _LOADER_MODULES:
        module.json = parsed_once
    try:
        yield
    finally:
        for module, held_json in zip(_LOADER_MODULES, held, strict=True):
            module.json = held_json


@contextlib.contextmanager
def collector_resting() -> Iterator[None]:
    """Within the block the cyclic collector rests: a large vocabulary loads as over a million objects that all stay,
    and every collection the allocations trigger walks each of them. Reference counting frees objects as before."""
    collecting = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if collecting:
            gc.enable()


@contextlib.contextmanager
def live_objects_frozen() -> Iterator[None]:
    """Within the block the objects alive at its start are out of the collector's generations, in this process and in
    the workers it forks, so no collection walks a loaded vocabulary; at its end they are back. The collector holds
    one frozen set, so where the process had frozen objects before the block, they all stay frozen after it."""
    held = gc.get_freeze_count()
    gc.freeze()
    try:
        yield
    finally:
        if not held:
            gc.unfreeze()
