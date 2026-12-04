"""What a tokenizer load in the preparation tool leaves out: the second parse of a ``tokenizer.json`` that
transformers reads once for its added tokens and once for its model, and the collector's walks over the objects the
load is still building."""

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
    """Within the block a tokenizer load parses each of its JSON files once. The loader's reads share the parsed
    object, which is sound while they keep to their own parts of it: the first takes the added tokens out, the second
    reads the model, the normalizer and the post-processor."""
    parsed_once = _JsonParsedOnce()
    for module in _LOADER_MODULES:
        module.json = parsed_once
    try:
        yield
    finally:
        for module in _LOADER_MODULES:
            module.json = json


@contextlib.contextmanager
def loaded_objects_kept() -> Iterator[None]:
    """Within the block the cyclic collector rests, and what the block leaves alive is moved out of its generations.
    A large vocabulary loads as over a million objects that all stay, and every collection the allocations trigger
    walks each of them, as would the first collection after the load. Reference counting frees them as before."""
    collecting = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        gc.freeze()
        if collecting:
            gc.enable()
