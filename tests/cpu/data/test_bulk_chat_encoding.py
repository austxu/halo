#!/usr/bin/env python
"""Chat rows encoded in bulk (:mod:`halo.data.pipeline.chat_encoding`) are the rows the chat row map and its
rejected-row filter leave, published once and read back, and every case the encoder cannot reproduce maps row by row."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
from datasets import Dataset, DatasetDict
from tokenizers import processors

from halo.data.pipeline import chat_encoding
from halo.data.pipeline.chat_encoding import close_and_keep_rows, encode_chat_splits, supports_bulk_chat_encoding
from halo.data.pipeline.forked_tables import supports_forked_tables
from halo.data.pipeline.text_rows import build_chat_row_processor
from halo.entrypoints import data_setup
from halo.entrypoints.data_setup import prepare_chat_text_split
from tests.common.whole_text_bpe import (
    CORPUS,
    EDGE_TEXTS,
    build_unigram_tokenizer,
    build_whole_text_bpe,
    build_word_level_tokenizer,
)

pytestmark = pytest.mark.skipif(not supports_forked_tables(), reason="the platform cannot fork")

_TOKENIZERS = {
    "piecewise": lambda: build_whole_text_bpe(merges_across_spaces=False),
    "piecewise_with_blockers": lambda: build_whole_text_bpe(merges_across_spaces=True),
    "word_level": build_word_level_tokenizer,
}
# Every turn ends on the eos, or the last one is left open for the row to close.
_TEMPLATES = {
    "closed": "{% for m in messages %}{{ m['role'] }} : {{ m['content'] }}<eos>\n{% endfor %}",
    "open": "{% for m in messages %}{{ m['role'] }} : {{ m['content'] }}{% if not loop.last %}<eos>\n{% endif %}"
    "{% endfor %}",
}
_ARGS = SimpleNamespace(
    conversation_field="messages",
    system_prompt=None,
    model_supports_system_role=True,
    interleaved_thinking=False,
    tools_field=None,
    reasoning_effort_field=None,
)
_RENDER_KWARGS = vars(_ARGS)


def _conversations() -> list[list[dict]]:
    texts = (CORPUS + EDGE_TEXTS) * 6
    return [
        [{"role": "user", "content": texts[at]}, {"role": "assistant", "content": texts[-at - 1]}]
        + ([{"role": "user", "content": texts[at // 2]}] if at % 5 == 0 else [])
        for at in range(len(texts))
    ]


def _splits(as_json_text: bool = False) -> DatasetDict:
    conversations = [json.dumps(c) for c in _conversations()] if as_json_text else _conversations()
    rows = {"id": list(range(len(conversations))), "messages": conversations}
    return DatasetDict({"train": Dataset.from_dict(rows), "test": Dataset.from_dict(rows).select(range(7))})


def _tokenizer(name: str, template: str):
    tokenizer = _TOKENIZERS[name]()
    tokenizer.chat_template = _TEMPLATES[template]
    return tokenizer


def _prepare(tokenizer, splits: DatasetDict, max_length: int) -> tuple[Dataset, Dataset]:
    config = SimpleNamespace(dataset_num_proc=3, max_length=max_length)
    return prepare_chat_text_split(splits, tokenizer, _ARGS, config, None, None, desc="Processing dataset")


@pytest.fixture(autouse=True)
def _datasets_cache(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))


@pytest.mark.parametrize("name", _TOKENIZERS)
@pytest.mark.parametrize("template", _TEMPLATES)
@pytest.mark.parametrize("rejecting", [True, False], ids=["rejecting", "keeping"])
@pytest.mark.parametrize("as_json_text", [False, True], ids=["lists", "json_text"])
def test_the_rows_are_the_row_maps(monkeypatch, name, template, rejecting, as_json_text) -> None:
    tokenizer = _tokenizer(name, template)
    renders = [tokenizer.apply_chat_template(conversation, tokenize=False) for conversation in _conversations()]
    lengths = sorted(len(ids) for ids in tokenizer(renders, add_special_tokens=False)["input_ids"])
    # The median: half the rows are over it.
    max_length = lengths[len(lengths) // 2] if rejecting else 4096
    builds = []
    real = chat_encoding.build_tables_in_forks
    monkeypatch.setattr(chat_encoding, "build_tables_in_forks", lambda *a, **k: builds.append(1) or real(*a, **k))
    bulk = _prepare(tokenizer, _splits(as_json_text), max_length)
    assert len(builds) == 2, "the rows were not encoded in bulk"
    monkeypatch.setattr(data_setup, "encode_chat_splits", lambda *args, **kwargs: None)
    mapped = _prepare(tokenizer, _splits(as_json_text), max_length)
    for split, bulk_rows, mapped_rows in zip(("train", "test"), bulk, mapped, strict=True):
        assert len(mapped_rows) > 0, "the conversations must leave rows to compare"
        if rejecting:
            assert len(mapped_rows) < len(_splits()[split]), "no row was rejected"
        assert bulk_rows.to_list() == mapped_rows.to_list()
        assert bulk_rows.features == mapped_rows.features
        assert bulk_rows.data.schema.types == mapped_rows.data.schema.types, "stored at another width"
        assert bulk_rows.info == mapped_rows.info
        assert bulk_rows.split == mapped_rows.split
        assert bulk_rows.format == mapped_rows.format


def test_an_open_last_turn_is_closed_in_bulk() -> None:
    tokenizer = _tokenizer("piecewise", "open")
    train, _ = _prepare(tokenizer, _splits(), 4096)
    conversations = _conversations()
    assert len(train) == len(conversations)
    renders = [tokenizer.apply_chat_template(conversation, tokenize=False) for conversation in conversations]
    closed = [
        row[-1] == tokenizer.eos_token_id and not render.rstrip().endswith("<eos>")
        for row, render in zip(train["input_ids"], renders, strict=True)
    ]
    assert any(closed), "no row had its last turn closed"
    assert not any(
        was_closed and conversation[-1]["role"] != "assistant"
        for was_closed, conversation in zip(closed, conversations, strict=True)
    )


def test_published_rows_are_read_back_without_a_build(tmp_path, monkeypatch) -> None:
    tokenizer = _tokenizer("piecewise", "closed")
    first = _prepare(tokenizer, _splits(), 4096)
    published = sorted(os.listdir(tmp_path / "cache"))
    assert len(published) == 2 and all(name.endswith(".arrow") for name in published), published
    monkeypatch.setattr(chat_encoding, "build_tables_in_forks", None)
    second = _prepare(tokenizer, _splits(), 4096)
    assert [rows.to_list() for rows in second] == [rows.to_list() for rows in first]
    assert sorted(os.listdir(tmp_path / "cache")) == published


def test_another_max_length_is_another_file(tmp_path) -> None:
    tokenizer = _tokenizer("piecewise", "closed")
    short, _ = _prepare(tokenizer, _splits(), 24)
    long, _ = _prepare(tokenizer, _splits(), 4096)
    assert len(short) < len(long)
    assert len(os.listdir(tmp_path / "cache")) == 4


def test_a_split_of_rejected_rows_keeps_its_columns() -> None:
    train, test = _prepare(_tokenizer("piecewise", "closed"), _splits(), 1)
    assert len(train) == len(test) == 0
    assert train.column_names == ["input_ids", "attention_mask"]


def _encode(tokenizer, splits: DatasetDict, process_row=None, max_length: int = 4096) -> DatasetDict | None:
    eos = frozenset({tokenizer.eos_token_id})
    process_row = process_row or build_chat_row_processor(
        tokenizer=tokenizer, max_length=max_length, eos_token_ids=eos, **_RENDER_KWARGS
    )
    return encode_chat_splits(
        splits,
        tokenizer,
        process_row,
        remove_columns=sorted(splits["train"].column_names),
        max_length=max_length,
        eos_token_ids=eos,
        render_kwargs=_RENDER_KWARGS,
        desc="Processing dataset",
        cache_key_extras={},
        num_proc=2,
    )


@pytest.mark.parametrize("where", ["first", "last"])
def test_rows_the_map_makes_otherwise_are_left_to_it(tmp_path, where) -> None:
    """Rows from one end of a split to the other are compared against the row map's own before any worker starts."""
    tokenizer = _tokenizer("piecewise", "closed")
    real = build_chat_row_processor(
        tokenizer=tokenizer, max_length=4096, eos_token_ids=frozenset({tokenizer.eos_token_id}), **_RENDER_KWARGS
    )
    splits = _splits()
    odd_one = splits["train"]["id"][0 if where == "first" else -1]

    def one_id_more(row):
        out = real(row)
        if row["id"] != odd_one:
            return out
        return {"input_ids": [*out["input_ids"], 7], "attention_mask": [*out["attention_mask"], 1]}

    assert _encode(tokenizer, splits, one_id_more) is None
    assert not os.path.exists(tmp_path / "cache")
    assert _encode(tokenizer, splits) is not None


def _bos_adding_tokenizer():
    tokenizer = _tokenizer("piecewise", "closed")
    tokenizer.backend_tokenizer.post_processor = processors.TemplateProcessing(
        single="<eos> $A", special_tokens=[("<eos>", tokenizer.eos_token_id)]
    )
    tokenizer.bos_token = "<eos>"
    return tokenizer


def test_what_the_encoder_cannot_reproduce_is_refused() -> None:
    tokenizer, splits = _tokenizer("piecewise", "closed"), _splits()
    columns = sorted(splits["train"].column_names)
    assert supports_bulk_chat_encoding(tokenizer, splits, columns)
    assert not supports_bulk_chat_encoding(tokenizer, splits, ["messages"]), "a column the map would keep"
    assert not supports_bulk_chat_encoding(tokenizer, splits.with_format("numpy"), columns)
    empty = DatasetDict({"train": splits["train"], "test": splits["test"].select([])})
    assert not supports_bulk_chat_encoding(tokenizer, empty, columns)
    unigram = build_unigram_tokenizer()
    unigram.chat_template = _TEMPLATES["closed"]
    assert not supports_bulk_chat_encoding(unigram, splits, columns)
    assert not supports_bulk_chat_encoding(_bos_adding_tokenizer(), splits, columns), "a call that adds a special"


def test_a_refused_tokenizer_still_gets_its_rows() -> None:
    tokenizer = _bos_adding_tokenizer()
    train, test = _prepare(tokenizer, _splits(), 4096)
    assert len(train) == len(_conversations()) and len(test) == 7
    assert all(row[0] == tokenizer.eos_token_id for row in train["input_ids"]), "the call's own special is missing"


def test_a_row_a_worker_cannot_render_fails_the_call() -> None:
    tokenizer = _tokenizer("piecewise", "closed")
    splits = _splits()
    conversations = _conversations()
    probed = set(np.linspace(0, len(conversations) - 1, chat_encoding._PROBE_ROWS).astype(np.int64).tolist())
    unprobed = next(at for at in range(len(conversations)) if at not in probed)
    conversations[unprobed] = [{"role": "narrator", "content": "aside"}]
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m['content'] }}{% if m['role'] == 'narrator' %}{{ m['voice'].upper() }}{% endif %}"
        "<eos>{% endfor %}"
    )
    broken = Dataset.from_dict({"id": list(range(len(conversations))), "messages": conversations})
    with pytest.raises(RuntimeError, match="A forked table worker failed"):
        _encode(tokenizer, DatasetDict({"train": broken, "test": splits["test"]}))


def test_rows_close_then_drop() -> None:
    ids = np.array([5, 6, 7, 8, 9, 3], dtype=np.int32)
    lengths = np.array([2, 0, 3, 1])
    closers = np.array([-1, -1, 2, 2], dtype=np.int32)
    kept_ids, kept = close_and_keep_rows(ids, lengths, closers, max_length=3)
    assert kept_ids.tolist() == [5, 6, 3, 2] and kept.tolist() == [2, 2]
    assert kept_ids.dtype == np.int32


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
