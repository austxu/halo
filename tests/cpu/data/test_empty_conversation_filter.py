#!/usr/bin/env python
"""``filter_empty_conversations``: a list-typed column read as Arrow keeps the rows, the order and the format the
row-by-row read keeps, and any other column type is still read row by row."""

import pytest
from datasets import Dataset

from halo.data import render_columns
from halo.data.render_columns import filter_empty_conversations

_TURN = {"role": "user", "content": "hi"}
_CONVERSATIONS = [[_TURN], [], None, [_TURN, _TURN], [], [{"role": "user", "content": ""}], None, [_TURN]]


def _rows(repeats: int = 1) -> Dataset:
    conversations = _CONVERSATIONS * repeats
    return Dataset.from_dict({"id": list(range(len(conversations))), "messages": conversations})


def _row_by_row(dataset: Dataset) -> Dataset:
    return dataset.filter(lambda row: row["messages"] is not None and len(row["messages"]) > 0)


@pytest.fixture(autouse=True)
def _datasets_cache(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))


@pytest.mark.parametrize("repeats", [1, 400], ids=["one_batch", "many_batches"])
def test_a_list_column_keeps_the_rows_the_row_read_keeps(repeats) -> None:
    rows = _rows(repeats)
    kept = filter_empty_conversations(rows, "messages", "train")
    expected = _row_by_row(rows)
    assert len(expected) == 4 * repeats
    assert kept["id"] == expected["id"]
    assert kept._indices.column("indices").to_pylist() == expected._indices.column("indices").to_pylist()
    assert kept.format == rows.format
    assert kept[0] == expected[0]


def test_rows_already_selected_keep_their_order() -> None:
    rows = _rows(3).select([23, 0, 9, 3, 1, 16, 7])
    kept = filter_empty_conversations(rows, "messages", "train")
    assert kept["id"] == _row_by_row(rows)["id"] == [23, 0, 3, 16, 7]


def test_the_format_of_the_rows_is_kept() -> None:
    rows = _rows().with_format("numpy", columns=["id"], output_all_columns=True)
    kept = filter_empty_conversations(rows, "messages", "train")
    assert kept.format == rows.format


def test_filter_respects_transformed_conversations() -> None:
    def render(batch):
        return {**batch, "messages": [[] if idx % 2 else [_TURN] for idx in batch["id"]]}

    rows = _rows().with_transform(render)
    kept = filter_empty_conversations(rows, "messages", "train")
    assert kept.with_format(None)["id"][:] == [0, 2, 4, 6]


def test_a_list_column_is_never_decoded(monkeypatch) -> None:
    seen = []
    real = render_columns.has_conversation_rows
    monkeypatch.setattr(render_columns, "has_conversation_rows", lambda batch: seen.append(type(batch)) or real(batch))
    filter_empty_conversations(_rows(), "messages", "train")
    assert seen and all(kind.__module__.startswith("pyarrow") for kind in seen)


def test_json_text_is_read_row_by_row() -> None:
    rows = Dataset.from_dict({"messages": ['[{"role": "user"}]', "", None, "[]"]})
    assert filter_empty_conversations(rows, "messages", "train")["messages"] == ['[{"role": "user"}]', "[]"]


def test_rows_without_the_column_pass_through() -> None:
    rows = Dataset.from_dict({"text": ["a"]})
    assert filter_empty_conversations(rows, "messages", "train") is rows


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
