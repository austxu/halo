#!/usr/bin/env python
"""``find_in_memory_input`` (:mod:`halo.data.preprocessed.prepare_dataset_tool`) reads a small flat parquet file into
the dataset ``load_dataset`` gives it, and leaves every other input to the cached loader; a row map on several workers
reads it back from a file."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset

from halo.data.pipeline.coordinated_map import memory_map_rows
from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.prepare_dataset_tool import (
    PrepareDatasetArguments,
    find_in_memory_input,
    load_input_dataset,
)
from halo.data.sources.loading import load_dataset_from_source

_GIB = 1 << 30


@pytest.fixture
def flat_parquet(tmp_path, monkeypatch) -> str:
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(prepare_dataset_tool, "available_host_ram_bytes", lambda: _GIB)
    path = str(tmp_path / "rows.parquet")
    Dataset.from_dict(
        {"id": list(range(50)), "text": [f"text {n}" for n in range(50)], "score": [0.5] * 50}
    ).to_parquet(path)
    return path


def test_the_rows_and_features_are_the_cached_loaders(flat_parquet) -> None:
    in_memory = find_in_memory_input(flat_parquet)
    cached = load_dataset_from_source(flat_parquet)["train"]
    assert not in_memory.cache_files, "the input took an Arrow copy in the datasets cache"
    assert in_memory.features == cached.features
    assert in_memory.to_list() == cached.to_list()
    assert in_memory._fingerprint == find_in_memory_input(flat_parquet)._fingerprint, "one file, one identity"


def test_map_workers_read_the_rows_from_a_file(flat_parquet) -> None:
    """A table in memory is pickled to every map worker; a memory-mapped one is opened by each."""
    in_memory = find_in_memory_input(flat_parquet).select(range(5, 45))
    assert memory_map_rows(in_memory, 1) is in_memory, "one process maps the rows where they are"
    mapped = memory_map_rows(in_memory, 4)
    assert len(mapped.cache_files) == 1
    assert mapped.to_list() == in_memory.to_list()
    assert (mapped.features, mapped.info, mapped._fingerprint) == (
        in_memory.features,
        in_memory.info,
        in_memory._fingerprint,
    )
    assert memory_map_rows(mapped, 4) is mapped


def test_the_tool_cuts_its_test_split_from_it(flat_parquet, tmp_path) -> None:
    splits = load_input_dataset(
        PrepareDatasetArguments(input=flat_parquet, output=str(tmp_path / "out"), test_size=0.2)
    )
    cached = load_dataset_from_source(flat_parquet)["train"]
    assert {name: len(split) for name, split in splits.items()} == {"train": 40, "test": 10}
    assert sorted([*splits["train"]["id"], *splits["test"]["id"]]) == list(cached["id"])


def test_a_file_past_the_memory_share_is_left_to_the_cached_loader(flat_parquet, monkeypatch) -> None:
    decoded = pq.ParquetFile(flat_parquet).metadata.row_group(0).total_byte_size
    share = prepare_dataset_tool._IN_MEMORY_INPUT_FRACTION
    monkeypatch.setattr(prepare_dataset_tool, "available_host_ram_bytes", lambda: int(decoded / share) - 1)
    assert find_in_memory_input(flat_parquet) is None
    monkeypatch.setattr(prepare_dataset_tool, "available_host_ram_bytes", lambda: int(decoded / share) + 1)
    assert find_in_memory_input(flat_parquet) is not None
    monkeypatch.setattr(prepare_dataset_tool, "available_host_ram_bytes", lambda: None)
    assert find_in_memory_input(flat_parquet) is None, "unknown memory is not enough memory"


def test_nested_columns_and_other_sources_are_left_to_the_cached_loader(flat_parquet, tmp_path) -> None:
    nested = str(tmp_path / "nested.parquet")
    pq.write_table(pa.table({"text": ["a"], "messages": [[{"role": "user", "content": "hi"}]]}), nested)
    assert find_in_memory_input(nested) is None
    saved = str(tmp_path / "saved")
    Dataset.from_dict({"text": ["a"]}).save_to_disk(saved)
    assert find_in_memory_input(saved) is None
    assert find_in_memory_input("org/dataset") is None
    assert find_in_memory_input(str(tmp_path / "missing.parquet")) is None
    assert find_in_memory_input(f"file://{flat_parquet}") is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
