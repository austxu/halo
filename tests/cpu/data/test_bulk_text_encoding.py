#!/usr/bin/env python
"""The bulk text encoder (:mod:`halo.data.pipeline.text_encoding`, :mod:`halo.data.pipeline.bpe_pieces`) writes the
rows of the per-row text map and its rejected-row filter, for the batch encoder and for piecewise BPE, and refuses
every tokenizer whose pieces it cannot prove independent."""

import dataclasses
import re

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import AddedToken, normalizers, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import text_encoding
from halo.data.pipeline.bpe_pieces import PieceEncoder, find_piece_split
from halo.data.pipeline.forked_tables import supports_forked_tables
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_encoding import close_rows, encode_text_rows, supports_bulk_text_encoding
from halo.data.pipeline.text_rows import build_text_row_processor
from tests.common.whole_text_bpe import (
    CORPUS,
    EDGE_TEXTS,
    build_unigram_tokenizer,
    build_whole_text_bpe,
    build_word_level_tokenizer,
)

pytestmark = pytest.mark.skipif(not supports_forked_tables(), reason="the platform cannot fork")


def _with_added_tokens(prepend: str | None) -> PreTrainedTokenizerFast:
    """Added tokens the edge texts hold: one inside another, one that strips the spaces after it, and plain ones."""
    tokenizer = build_whole_text_bpe(merges_across_spaces=False, prepend=prepend)
    plain = [AddedToken(content, normalized=False) for content in ("\n\n", "\n\n\n", "dog", "the q", "</")]
    tokenizer.backend_tokenizer.add_tokens([*plain, AddedToken("fox", normalized=False, rstrip=True)])
    return tokenizer


_TOKENIZERS = {
    "piecewise": lambda: build_whole_text_bpe(merges_across_spaces=False),
    "piecewise_with_blockers": lambda: build_whole_text_bpe(merges_across_spaces=True),
    "byte_fallback": lambda: build_whole_text_bpe(merges_across_spaces=False, byte_fallback=True),
    "prepended": lambda: build_whole_text_bpe(merges_across_spaces=False, prepend="normalizer"),
    "prepended_with_blockers": lambda: build_whole_text_bpe(merges_across_spaces=True, prepend="normalizer"),
    "metaspace_always": lambda: build_whole_text_bpe(merges_across_spaces=True, prepend="always"),
    "metaspace_first": lambda: build_whole_text_bpe(merges_across_spaces=False, prepend="first"),
    "metaspace_never": lambda: build_whole_text_bpe(merges_across_spaces=False, prepend="never"),
    "added_tokens": lambda: _with_added_tokens(None),
    "added_tokens_prepended": lambda: _with_added_tokens("normalizer"),
    "added_tokens_metaspace_first": lambda: _with_added_tokens("first"),
    "word_level": build_word_level_tokenizer,
}
_KNOBS = [
    {"max_length": 4096, "append_eos": True, "truncate": False},
    {"max_length": 9, "append_eos": True, "truncate": True},
    {"max_length": 5, "append_eos": False, "truncate": True},
    {"max_length": 5, "append_eos": False, "truncate": False},
]


def _row_map_rows(tokenizer, texts: list, **knobs) -> Dataset:
    """What a bake did before: ``datasets``' map of the text row processor, then the rejected-row filter."""
    process_row = build_text_row_processor(tokenizer=tokenizer, text_field="text", **knobs)
    return Dataset.from_dict({"text": texts}).map(process_row, remove_columns=["text"]).filter(is_valid_example)


def _texts() -> list:
    return CORPUS[:6] + EDGE_TEXTS + CORPUS[:6] + EDGE_TEXTS[::-1]


@pytest.mark.parametrize("name", _TOKENIZERS)
@pytest.mark.parametrize("knobs", _KNOBS, ids=str)
@pytest.mark.parametrize("num_proc", [1, 5])
def test_rows_equal_the_row_map_and_filter(tmp_path, name, knobs, num_proc) -> None:
    tokenizer, texts = _TOKENIZERS[name](), _texts()
    dataset = Dataset.from_dict({"id": list(range(len(texts))), "text": texts})
    assert supports_bulk_text_encoding(tokenizer, dataset, "text")
    assert (find_piece_split(tokenizer.backend_tokenizer) is not None) == (name != "word_level")
    encoded = encode_text_rows(
        dataset, tokenizer, text_field="text", num_proc=num_proc, path_stem=str(tmp_path / "rows"), **knobs
    )
    expected = _row_map_rows(tokenizer, texts, **knobs)
    assert len(expected) > 20, "the texts must leave rows to compare"
    assert encoded.to_list() == expected.to_list()
    assert encoded.features == expected.features


def test_a_selection_encodes_its_own_rows(tmp_path) -> None:
    tokenizer, texts = build_whole_text_bpe(merges_across_spaces=False), _texts()
    picked = list(range(len(texts) - 1, -1, -3))
    dataset = Dataset.from_dict({"text": texts}).select(picked)
    knobs = {"max_length": 4096, "append_eos": True, "truncate": False}
    encoded = encode_text_rows(
        dataset, tokenizer, text_field="text", num_proc=2, path_stem=str(tmp_path / "r"), **knobs
    )
    assert encoded.to_list() == _row_map_rows(tokenizer, [texts[row] for row in picked], **knobs).to_list()


def _with_batch_size(batch: pa.Table) -> pa.Table:
    return batch.append_column("batch_size", pa.array([batch.num_rows] * batch.num_rows, pa.int64()))


@pytest.mark.parametrize("num_proc", [1, 4])
def test_batches_hold_exactly_the_rows_a_map_over_the_kept_rows_would(tmp_path, num_proc) -> None:
    """Rejected rows fall anywhere, the last batch is the remainder, and no batch is empty though the texts end on
    rejected rows."""
    tokenizer = build_whole_text_bpe(merges_across_spaces=False)
    texts = (_texts() * 3)[:150] + ["", None]
    knobs = {"max_length": 4096, "append_eos": True, "truncate": False}
    kept = _row_map_rows(tokenizer, texts, **knobs)
    encoded = encode_text_rows(
        Dataset.from_dict({"text": texts}),
        tokenizer,
        text_field="text",
        num_proc=num_proc,
        path_stem=str(tmp_path / "rows"),
        batch_rows=9,
        finish_batch=_with_batch_size,
        **knobs,
    )
    assert len(kept) % 9 not in (0, len(kept)), "the kept rows must leave a remainder batch"
    assert encoded["batch_size"] == [9] * (len(kept) - len(kept) % 9) + [len(kept) % 9] * (len(kept) % 9)
    assert encoded["input_ids"] == kept["input_ids"]


@pytest.mark.parametrize(
    ("texts", "append_eos"), [(["the dog", "the fox"], False), (["", None], True)], ids=["no_eos", "no_text"]
)
def test_batches_are_refused_where_the_kept_rows_are_not_known_up_front(tmp_path, texts, append_eos) -> None:
    with pytest.raises(ValueError, match="need an EOS on every row and a non-empty text"):
        encode_text_rows(
            Dataset.from_dict({"text": texts}),
            build_word_level_tokenizer(),
            text_field="text",
            max_length=16,
            append_eos=append_eos,
            truncate=False,
            num_proc=2,
            path_stem=str(tmp_path / "rows"),
            batch_rows=4,
            finish_batch=_with_batch_size,
        )


def test_the_rows_keep_the_inputs_info_as_a_maps_do(tmp_path) -> None:
    dataset = Dataset.from_dict({"text": ["the dog", "the fox"]})
    dataset.info.description = "two texts"
    encoded = encode_text_rows(
        dataset,
        build_word_level_tokenizer(),
        text_field="text",
        max_length=16,
        append_eos=True,
        truncate=True,
        num_proc=1,
        path_stem=str(tmp_path / "rows"),
    )
    mapped = dataset.map(lambda row: {"input_ids": [1], "attention_mask": [1]}, remove_columns=["text"])
    assert encoded.info.description == "two texts"
    assert encoded.info.features == encoded.features
    assert encoded.split == mapped.split


def test_only_rejected_rows_leave_an_empty_typed_dataset(tmp_path) -> None:
    dataset = Dataset.from_dict({"text": ["", None, ""]})
    encoded = encode_text_rows(
        dataset,
        build_word_level_tokenizer(),
        text_field="text",
        max_length=8,
        append_eos=True,
        truncate=True,
        num_proc=2,
        path_stem=str(tmp_path / "rows"),
    )
    assert len(encoded) == 0
    assert encoded.column_names == ["input_ids", "attention_mask"]


@pytest.mark.parametrize("cap", [None, 0, 1, 3, 50])
@pytest.mark.parametrize("eos_id", [None, 7])
def test_close_rows_matches_the_row_arithmetic(cap, eos_id) -> None:
    generator = np.random.default_rng(0)
    lengths = generator.integers(0, 9, size=200)
    ids = generator.integers(10, 99, size=int(lengths.sum()))
    rows, start = [], 0
    for length in lengths.tolist():
        row = ids[start : start + length].tolist()
        start += length
        row = (row if cap is None else row[:cap]) + ([] if eos_id is None else [eos_id])
        if row:
            rows.append(row)
    closed, kept = close_rows(ids, lengths, cap, eos_id)
    assert kept.tolist() == list(map(len, rows))
    assert closed.tolist() == [token for row in rows for token in row]


def test_the_careful_cut_keeps_a_token_spanning_a_space_whole() -> None:
    """``>▁</`` is one token, so ``> </`` must not be cut after ``>``; the plain cut would give other ids."""
    backend = build_whole_text_bpe(merges_across_spaces=False).backend_tokenizer
    split = find_piece_split(backend)
    assert split.cut.pattern == "(?<![▁>])▁(?!▁)"
    whole = backend.encode("a> </b", add_special_tokens=False).ids
    assert backend.token_to_id(">▁</") in whole
    ids, lengths = PieceEncoder(backend, split).encode(["a b", "a> </b"])
    assert ids[lengths[0] :].tolist() == whole


def test_a_wrong_split_raises_on_the_first_text() -> None:
    backend = build_whole_text_bpe(merges_across_spaces=False).backend_tokenizer
    careless = dataclasses.replace(find_piece_split(backend), cut=re.compile("▁"))
    with pytest.raises(RuntimeError, match="Piecewise BPE encoding disagrees"):
        PieceEncoder(backend, careless).encode(["a> </b"])


@pytest.mark.parametrize(
    ("trap", "text"), [("  ", "the  dog"), ("▁", "fox▁ dog"), ("> ", "a> </b")], ids=["spaces", "delimiter", "blocker"]
)
def test_each_split_trap_keeps_a_text_off_the_plain_split(trap, text) -> None:
    """A text holding a trap cuts by pattern; cut at every space instead, it encodes to other ids."""
    backend = build_whole_text_bpe(merges_across_spaces=False).backend_tokenizer
    split = find_piece_split(backend)
    assert sorted(split.split_traps) == ["  ", "> ", "▁"]
    whole = backend.encode(text, add_special_tokens=False).ids
    assert PieceEncoder(backend, split).encode([text])[0].tolist() == whole
    without = dataclasses.replace(split, split_traps=tuple(set(split.split_traps) - {trap}))
    with pytest.raises(RuntimeError, match="Piecewise BPE encoding disagrees"):
        PieceEncoder(backend, without).encode([text])


def test_an_encoder_off_the_tokenizer_call_is_not_used(tmp_path, monkeypatch) -> None:
    tokenizer = build_whole_text_bpe(merges_across_spaces=False)
    careless = dataclasses.replace(find_piece_split(tokenizer.backend_tokenizer), cut=re.compile("▁"))
    monkeypatch.setattr(text_encoding, "find_piece_split", lambda backend: careless)
    # PieceEncoder checks only the first text of a call, so the second reaches the comparison with the call.
    dataset = Dataset.from_dict({"text": ["the dog", "a> </b"]})
    encoded = encode_text_rows(
        dataset,
        tokenizer,
        text_field="text",
        max_length=64,
        append_eos=True,
        truncate=False,
        num_proc=2,
        path_stem=str(tmp_path / "rows"),
    )
    assert encoded is None
    assert not list(tmp_path.iterdir()), "nothing is written before the comparison"


def _with(change) -> PreTrainedTokenizerFast:
    tokenizer = build_whole_text_bpe(merges_across_spaces=False)
    change(tokenizer.backend_tokenizer)
    return tokenizer


def _set(name: str, value):
    return lambda backend: setattr(backend, name, value)


@pytest.mark.parametrize(
    "tokenizer",
    [
        build_word_level_tokenizer(),
        build_whole_text_bpe(merges_across_spaces=False, dropout=0.1),
        build_whole_text_bpe(merges_across_spaces=False, ignore_merges=True),
        build_whole_text_bpe(merges_across_spaces=False, end_of_word_suffix="</w>"),
        _with(_set("normalizer", normalizers.NFKC())),
        _with(_set("normalizer", normalizers.Sequence([normalizers.Replace(" ", "▁")]))),
        _with(_set("normalizer", normalizers.Replace(" ", "▁▁"))),
        _with(_set("normalizer", normalizers.Sequence([normalizers.Prepend("_"), normalizers.Replace(" ", "▁")]))),
        _with(_set("pre_tokenizer", pre_tokenizers.Whitespace())),
        _with(_set("pre_tokenizer", pre_tokenizers.Split("▁", "merged_with_previous"))),
        build_whole_text_bpe(merges_across_spaces=False, prepend="normalizer", dropout=0.1),
        _with(_set("pre_tokenizer", pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="first", split=True))),
        _with(lambda backend: backend.add_tokens([AddedToken("fox", normalized=True)])),
    ],
    ids=[
        "word_level",
        "dropout",
        "ignore_merges",
        "end_of_word_suffix",
        "other_normalizer",
        "normalizer_sequence",
        "two_character_replacement",
        "another_prepended_character",
        "working_pre_tokenizer",
        "split_on_the_delimiter",
        "prepended_with_dropout",
        "splitting_metaspace",
        "normalized_added_token",
    ],
)
def test_no_piece_split_where_pieces_are_not_provably_independent(tokenizer) -> None:
    assert find_piece_split(tokenizer.backend_tokenizer) is None


def test_blockers_are_the_characters_before_a_space_inside_a_token() -> None:
    backend = build_whole_text_bpe(merges_across_spaces=True).backend_tokenizer
    held = {token[at - 1] for token in backend.get_vocab() for at in range(1, len(token)) if token[at] == "▁"} - {"▁"}
    assert len(held) > 1, "the trained vocabulary must hold several such tokens"
    pattern = find_piece_split(backend).cut.pattern
    assert set(re.sub(r"\\(.)", r"\1", pattern[pattern.index("[") + 1 : pattern.index("]")])) == held | {"▁"}


def test_stochastic_bpe_keeps_the_row_map() -> None:
    tokenizer = build_whole_text_bpe(merges_across_spaces=False, dropout=0.1)
    assert not supports_bulk_text_encoding(tokenizer, Dataset.from_dict({"text": ["the dog"]}), "text")


def test_split_special_tokens_uses_the_backend(tmp_path) -> None:
    tokenizer = build_whole_text_bpe(merges_across_spaces=False)
    tokenizer.split_special_tokens = True
    texts = ["the dog", "dog <eos> fox"] * 15
    options = {"max_length": 100, "truncate": False, "append_eos": False}
    got = encode_text_rows(
        Dataset.from_dict({"text": texts}),
        tokenizer,
        text_field="text",
        num_proc=2,
        path_stem=str(tmp_path / "rows"),
        **options,
    )
    assert got.to_list() == _row_map_rows(tokenizer, texts, **options).to_list()


def test_a_unigram_tokenizer_keeps_the_row_map() -> None:
    """A map worker's pickled copy rounds its scores, so ties may break another way than in the copy a fork holds."""
    dataset = Dataset.from_dict({"text": ["the dog"]})
    assert not supports_bulk_text_encoding(build_unigram_tokenizer(), dataset, "text")
    assert supports_bulk_text_encoding(build_word_level_tokenizer(), dataset, "text")


class _RewritingTokenizer(PreTrainedTokenizerFast):
    def _encode_plus(self, text, *args, **kwargs):
        return super()._encode_plus(text.upper(), *args, **kwargs)


def test_only_a_stock_call_path_and_a_string_column_are_supported() -> None:
    tokenizer = build_word_level_tokenizer()
    texts = Dataset.from_dict({"text": ["the dog"], "n": [1], "parts": [["the", "dog"]]})
    assert supports_bulk_text_encoding(tokenizer, texts, "text")
    assert not supports_bulk_text_encoding(tokenizer, texts, "n")
    assert not supports_bulk_text_encoding(tokenizer, texts, "parts")
    assert not supports_bulk_text_encoding(tokenizer, texts, "missing")
    rewriting = _RewritingTokenizer(tokenizer_object=tokenizer.backend_tokenizer, eos_token="<eos>")
    assert not supports_bulk_text_encoding(rewriting, texts, "text")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
