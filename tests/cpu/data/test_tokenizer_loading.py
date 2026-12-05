#!/usr/bin/env python
""":mod:`halo.data.preprocessed.tokenizer_loading`: a tokenizer whose class builds its own backend loads to the
tokenizer the unpatched loader gives, from one parse of its ``tokenizer.json``, the collector rests for the
load alone, and live objects stay frozen for a block alone."""

import gc
import json
import os

import pytest
from transformers import AutoTokenizer, GemmaTokenizer, tokenization_utils_base, tokenization_utils_tokenizers

from halo.data.preprocessed.tokenizer_loading import (
    collector_resting,
    live_objects_frozen,
    patch_tokenizer_file_parsing,
)

_TEXT = "low lower <turn> newest <ghost>lowest"


@pytest.fixture
def saved_tokenizer(tmp_path) -> str:
    """A BPE tokenizer with added tokens, saved as a release whose config does not list them: the loader then reads
    them out of ``tokenizer.json`` before it reads the model from the same file."""
    symbols = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "▁", "l", "o", "w", "e", "r", "n", "s", "t"]
    merges = [("l", "o"), ("lo", "w"), ("▁", "low"), ("e", "r"), ("e", "s"), ("es", "t")]
    vocab = {token: index for index, token in enumerate(symbols + ["".join(pair) for pair in merges])}
    tokenizer = GemmaTokenizer(vocab=vocab, merges=merges)
    tokenizer.add_tokens(["<ghost>"])
    tokenizer.add_special_tokens({"additional_special_tokens": ["<turn>"]})
    tokenizer.save_pretrained(tmp_path)
    config_path = tmp_path / "tokenizer_config.json"
    config = json.loads(config_path.read_text())
    config.pop("added_tokens_decoder", None)
    config_path.write_text(json.dumps(config))
    return str(tmp_path)


def _count_parses(monkeypatch, name: str) -> list[str]:
    parsed = []
    plain = json.load

    def counting_load(handle, **kwargs):
        if os.path.basename(getattr(handle, "name", "")) == name:
            parsed.append(handle.name)
        return plain(handle, **kwargs)

    monkeypatch.setattr(json, "load", counting_load)
    return parsed


def test_the_tokenizer_is_the_unpatched_loaders(saved_tokenizer, monkeypatch) -> None:
    expected = AutoTokenizer.from_pretrained(saved_tokenizer)
    parsed = _count_parses(monkeypatch, "tokenizer.json")
    with patch_tokenizer_file_parsing():
        loaded = AutoTokenizer.from_pretrained(saved_tokenizer)
    assert len(parsed) == 1, f"tokenizer.json was parsed {len(parsed)} times"
    assert type(loaded) is type(expected) is GemmaTokenizer
    assert loaded.backend_tokenizer.to_str() == expected.backend_tokenizer.to_str()
    assert loaded.added_tokens_decoder == expected.added_tokens_decoder
    assert {"<ghost>", "<turn>"} <= {token.content for token in loaded.added_tokens_decoder.values()}
    assert loaded.special_tokens_map == expected.special_tokens_map
    assert loaded(_TEXT)["input_ids"] == expected(_TEXT)["input_ids"]


def test_the_loader_modules_get_back_what_they_held(saved_tokenizer, monkeypatch) -> None:
    with pytest.raises(OSError):
        with patch_tokenizer_file_parsing():
            assert tokenization_utils_base.json is not json
            AutoTokenizer.from_pretrained(os.path.join(saved_tokenizer, "missing"))
    assert tokenization_utils_base.json is json
    assert tokenization_utils_tokenizers.json is json
    with patch_tokenizer_file_parsing():
        outer = tokenization_utils_base.json
        with patch_tokenizer_file_parsing():
            assert tokenization_utils_base.json is not outer
        assert tokenization_utils_base.json is outer, "a nested block ended the outer one's parsing"
        assert tokenization_utils_tokenizers.json is outer
    assert tokenization_utils_base.json is json


def test_the_collector_rests_for_the_block_alone() -> None:
    assert gc.isenabled()
    with collector_resting():
        assert not gc.isenabled()
    assert gc.isenabled()
    gc.disable()
    try:
        with collector_resting():
            pass
        assert not gc.isenabled(), "a collector found resting stays so"
    finally:
        gc.enable()


def test_live_objects_are_frozen_for_the_block_alone() -> None:
    gc.unfreeze()
    kept = [[index] for index in range(1000)]
    with live_objects_frozen():
        assert gc.get_freeze_count() >= len(kept)
    assert gc.get_freeze_count() == 0, "the objects stayed out of the collector's reach"
    gc.freeze()
    try:
        held = gc.get_freeze_count()
        more = [[index] for index in range(1000)]
        with live_objects_frozen():
            assert gc.get_freeze_count() >= held + len(more)
        assert gc.get_freeze_count() >= held, "objects another owner froze were released"
    finally:
        gc.unfreeze()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
