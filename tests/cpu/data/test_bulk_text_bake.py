#!/usr/bin/env python
"""A raw-text bake through the bulk encoder and the forked pack saves the artifact the row map, the rejected-row
filter and the map-based pack saved, and keeps their refusal of a split that lost every row."""

import filecmp
import json
import os

import pytest
from datasets import Dataset, load_from_disk

from halo.data.pipeline import coordinated_map
from halo.data.pipeline.coordinated_map import scratch_dataset_maps
from halo.data.pipeline.forked_tables import supports_forked_tables
from halo.data.preprocessed import preparation, tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources.paths import METADATA_FILE
from tests.common.whole_text_bpe import CORPUS, EDGE_TEXTS, build_whole_text_bpe, build_word_level_tokenizer

pytestmark = pytest.mark.skipif(not supports_forked_tables(), reason="the platform cannot fork")

_TOKENIZERS = {
    "piecewise": lambda: build_whole_text_bpe(merges_across_spaces=False),
    "piecewise_with_blockers": lambda: build_whole_text_bpe(merges_across_spaces=True),
    "word_level": build_word_level_tokenizer,
}


def _corpus() -> Dataset:
    texts = (CORPUS[:6] + EDGE_TEXTS + CORPUS[6:12]) * 10
    return Dataset.from_dict({"id": list(range(len(texts))), "text": texts})


def _row_by_row(monkeypatch) -> None:
    """The bake before the bulk encoder and the forked pack: a ``datasets`` map for each stage."""
    monkeypatch.setattr(tokenization, "supports_bulk_text_encoding", lambda *args: False)
    monkeypatch.setattr(coordinated_map, "supports_forked_tables", lambda: False)


def _bake(tmp_path, name: str, tokenizer, config: PreprocessingConfig) -> tuple[dict, dict]:
    output_dir = str(tmp_path / name)
    with scratch_dataset_maps(str(tmp_path / f"{name}-scratch")):
        preprocess_dataset(_corpus(), tokenizer, config, output_dir)
    with open(os.path.join(output_dir, METADATA_FILE)) as stamp:
        return load_from_disk(output_dir)["train"], {**json.load(stamp), "created_at": None}


@pytest.mark.parametrize("name", _TOKENIZERS)
@pytest.mark.parametrize(
    "knobs",
    [
        {"pack_sequences": True, "max_length": 64},
        {"pack_sequences": True, "max_length": 64, "packing_strategy": "wrapped", "append_eos": False},
        {"pack_sequences": False, "max_length": 12},
    ],
    ids=["packed", "wrapped_no_eos", "truncated"],
)
@pytest.mark.parametrize("fused_batches_per_worker", [0, 4], ids=["one_pass", "pack_apart"])
def test_the_artifact_is_the_row_maps(tmp_path, monkeypatch, name, knobs, fused_batches_per_worker) -> None:
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(tokenization, "_FUSED_BATCHES_PER_WORKER", fused_batches_per_worker)
    tokenizer = _TOKENIZERS[name]()
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", num_proc=3, **knobs)
    bulk, bulk_stamp = _bake(tmp_path, "bulk", tokenizer, config)
    _row_by_row(monkeypatch)
    mapped, mapped_stamp = _bake(tmp_path, "mapped", tokenizer, config)
    assert len(mapped) > 5, "the corpus must leave rows to compare"
    assert bulk.features == mapped.features, f"{bulk.features} != {mapped.features}"
    assert bulk.data.schema.types == mapped.data.schema.types, "stored at another width"
    assert bulk.to_list() == mapped.to_list()
    assert bulk.format == mapped.format
    assert bulk.info == mapped.info
    assert bulk_stamp == mapped_stamp
    data_files = [tmp_path / name / "train" / "data-00000-of-00001.arrow" for name in ("bulk", "mapped")]
    assert filecmp.cmp(*data_files, shallow=False), "the file linked in is not the one a save writes"


def test_a_packed_bake_with_an_eos_packs_in_the_encoding_workers(tmp_path, monkeypatch) -> None:
    """One pass where every kept row is known up front and the batches keep the workers busy; the pack of its own
    wherever a row may come out empty or the batches are too few."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    packs = []
    monkeypatch.setattr(preparation, "coordinated_pack", lambda rows, **kwargs: packs.append(kwargs) or rows)
    tokenizer = build_word_level_tokenizer()
    for append_eos, batches_per_worker, packed_apart in ((True, 0, 0), (False, 0, 1), (True, 4, 1)):
        monkeypatch.setattr(tokenization, "_FUSED_BATCHES_PER_WORKER", batches_per_worker)
        config = PreprocessingConfig(
            model_name_or_path="fake/model",
            mode="text",
            num_proc=2,
            max_length=64,
            pack_sequences=True,
            append_eos=append_eos,
        )
        packs.clear()
        with scratch_dataset_maps(str(tmp_path / f"scratch-{append_eos}-{batches_per_worker}")):
            preprocess_dataset(_corpus(), tokenizer, config)
        assert len(packs) == packed_apart, f"append_eos={append_eos}, {batches_per_worker} batches per worker"


def test_the_bulk_encoder_runs_only_inside_a_scratch_block(tmp_path, monkeypatch) -> None:
    """Outside one the rows would be files a later run could key on, so the cached row map runs."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    calls = []
    monkeypatch.setattr(tokenization, "encode_text_rows", lambda *args, **kwargs: calls.append(kwargs))
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=1)
    tokenized = tokenize_dataset(_corpus(), build_word_level_tokenizer(), config)
    assert not calls
    assert len(tokenized) and any(name.startswith("cache-") for name in os.listdir(tmp_path / "cache"))


@pytest.mark.parametrize("num_proc", [1, 2])
def test_text_bake_uses_the_dataset_transform(tmp_path, num_proc) -> None:
    def rewrite(batch):
        if "text" in batch:
            return {**batch, "text": ["fox" for _ in batch["text"]]}
        return batch

    tokenizer = build_word_level_tokenizer()
    rows = Dataset.from_dict({"text": ["dog", "dog"]}).with_transform(rewrite)
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=num_proc)
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        encoded = tokenize_dataset(rows, tokenizer, config)
    expected = tokenizer("fox", add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    assert encoded.with_format(None)["input_ids"][:] == [expected, expected]


def test_a_split_of_rejected_rows_is_refused(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=2)
    empty_texts = Dataset.from_dict({"text": ["", None, ""]})
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        with pytest.raises(ValueError, match=r"Every example in the 'train' split was dropped .*\(3 → 0\)"):
            tokenize_dataset(empty_texts, build_word_level_tokenizer(), config)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
