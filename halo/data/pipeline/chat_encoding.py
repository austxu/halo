"""Chat rows to token ids in bulk: forked workers render each conversation as the row map does, encode a run's renders
together, close an open last turn and leave out the rows the map's rejected-row filter drops. The load rank publishes
each split as one Arrow file under the cache dir, which the other ranks and a later run read back."""

import functools
import logging
import os
import shutil
import uuid
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
from datasets import Dataset, DatasetDict
from datasets.table import MemoryMappedTable
from transformers import PreTrainedTokenizerBase

from halo.data.chat_render import (
    has_open_final_assistant_turn,
    probe_tokenizer_specials,
    render_conversation,
    resolve_final_turn_closer,
)
from halo.data.conversation import resolve_json_value, resolve_row_tools
from halo.data.pipeline.coordinated_map import ensure_cache_dir, run_load_rank_first
from halo.data.pipeline.forked_tables import build_tables_in_forks
from halo.data.pipeline.map_cache_key import map_cache_file_name, stamp_cache_key
from halo.data.pipeline.map_column_types import has_json_columns
from halo.data.pipeline.rejected_rows import dataset_total_size, is_valid_example, report_rejected_rows
from halo.data.pipeline.text_encoding import (
    RUNS_PER_WORKER,
    build_bulk_encoder,
    build_token_table,
    supports_bulk_encoding,
)
from halo.runtime.consensus import rank_consensus
from halo.runtime.filesystem import is_fs_load_rank
from halo.runtime.ranks import get_local_world_size

logger = logging.getLogger(__name__)

# What a tokenizer call returns for a text row, in the order the row map stores them.
_ROW_COLUMNS = ["input_ids", "attention_mask"]
# Rows of a split compared against the row map before any worker starts; each costs one call of the row map.
_PROBE_ROWS = 32


def supports_bulk_chat_encoding(
    tokenizer: PreTrainedTokenizerBase, dataset: DatasetDict, remove_columns: list[str]
) -> bool:
    """Whether forked workers can give the rows of the chat row map: a tokenizer
    :func:`~halo.data.pipeline.text_encoding.supports_bulk_encoding` holds for, whose call adds no special token to a
    render and returns ids and a mask alone, and splits that hold rows, read them as plain Python and lose every
    column to ``remove_columns``."""
    if not supports_bulk_encoding(tokenizer):
        return False
    specials = probe_tokenizer_specials(tokenizer)
    if specials.adds_leading_bos or specials.trailing_special_ids:
        return False
    if list(tokenizer("sample", add_special_tokens=False)) != _ROW_COLUMNS or has_json_columns(dataset):
        return False
    return all(
        len(rows) and rows.format["type"] is None and set(rows.column_names) <= set(remove_columns)
        for rows in dataset.values()
    )


def close_and_keep_rows(
    ids: np.ndarray, lengths: np.ndarray, closers: np.ndarray, max_length: int
) -> tuple[np.ndarray, np.ndarray]:
    """Each row ended with its closer (a negative one closes nothing), then the empty rows and the ones over
    ``max_length`` dropped: the ids end to end and the kept rows' counts."""
    closed = closers >= 0
    ids = np.insert(ids, np.cumsum(lengths)[closed], closers[closed])
    lengths = lengths + closed
    kept = (lengths > 0) & (lengths <= max_length)
    if not kept.all():
        ids = ids[np.repeat(kept, lengths)]
    return ids, lengths[kept]


def _encode_run(
    run: int,
    *,
    rows: Dataset,
    bounds: np.ndarray,
    tokenizer: PreTrainedTokenizerBase,
    encoder,
    eos_token_ids: frozenset[int],
    max_length: int,
    render_kwargs: dict[str, Any],
) -> pa.Table:
    """Rows ``bounds[run]`` to ``bounds[run + 1]`` as the training rows the chat row map keeps."""
    # A worker is one of the row's processes: the Rust encoder stays on its thread.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    start, end = int(bounds[run]), int(bounds[run + 1])
    columns = rows[start:end]
    texts, turns = [], []
    for at in range(end - start):
        row = {name: column[at] for name, column in columns.items()}
        conversation = resolve_json_value(row[render_kwargs["conversation_field"]])
        texts.append(render_conversation(tokenizer, conversation, row, **render_kwargs))
        turns.append((conversation, resolve_row_tools(row, render_kwargs["tools_field"]) is not None))
    ids, lengths = encoder.encode(texts)
    closers = np.full(len(turns), -1, dtype=ids.dtype)
    row_end = 0
    for at, (conversation, with_tools) in enumerate(turns):
        row_start, row_end = row_end, row_end + int(lengths[at])
        if has_open_final_assistant_turn(ids[row_start:row_end].tolist(), conversation, tokenizer, eos_token_ids):
            closers[at] = resolve_final_turn_closer(tokenizer, conversation[-1], eos_token_ids, with_tools=with_tools)
    return build_token_table(*close_and_keep_rows(ids, lengths, closers, max_length))


def _matches_row_map(process_row: Callable, rows: Dataset, encode_run: Callable[..., pa.Table]) -> bool:
    """Whether :data:`_PROBE_ROWS` rows spread evenly from the first to the last encode to what ``process_row`` and
    the rejected-row filter leave of them. A row between them that only the row map encodes otherwise goes unseen."""
    probe = rows.select(np.unique(np.linspace(0, len(rows) - 1, _PROBE_ROWS).astype(np.int64)))
    mapped = [process_row(row) for row in probe]
    if any(list(row) != _ROW_COLUMNS for row in mapped):
        return False
    kept = [row for row in mapped if is_valid_example(row)]
    expected = {name: [list(row[name]) for row in kept] for name in _ROW_COLUMNS}
    return encode_run(0, rows=probe, bounds=np.array([0, len(probe)])).to_pydict() == expected


def _publish_rows(encode_run: Callable[..., pa.Table], rows: Dataset, num_proc: int, target: str) -> Dataset:
    """The encoded rows of ``rows`` memory-mapped from ``target``, built first where no rank or earlier run left the
    file. It is renamed into place, so no rank maps rows another is still writing."""
    if not os.path.exists(target):
        if not is_fs_load_rank():
            # A follower builds only on a key of its own, when the node's followers all build at once.
            num_proc = max(1, num_proc // get_local_world_size())
        runs = min(len(rows), num_proc * RUNS_PER_WORKER)
        bounds = np.linspace(0, len(rows), runs + 1).astype(np.int64)
        staging = f"{target}.tmp-{uuid.uuid4().hex}"
        os.makedirs(staging)
        try:
            stem = os.path.join(staging, "rows")
            built = build_tables_in_forks(
                functools.partial(encode_run, rows=rows, bounds=bounds), runs, num_proc, stem
            )
            if not len(built):
                with pa.OSFile(f"{stem}.arrow", "wb") as sink:
                    pa.ipc.new_stream(sink, built.data.schema).close()
            os.replace(f"{stem}.arrow", target)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    encoded = Dataset(MemoryMappedTable.from_file(target))
    # A map's output keeps its input's info and split, with the features of what it wrote.
    info = rows.info.copy()
    info.features = encoded.features
    name = os.path.basename(target)
    encoded = Dataset(encoded.data, info=info, split=rows.split, fingerprint=name.removesuffix(".arrow")[-16:])
    # HF's fingerprint and cache files differ between the writer and a reader, so the rows carry a rank-stable key.
    stamp_cache_key(encoded, name)
    return encoded


def encode_chat_splits(
    dataset: DatasetDict,
    tokenizer: PreTrainedTokenizerBase,
    process_row: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    remove_columns: list[str],
    max_length: int,
    eos_token_ids: frozenset[int],
    render_kwargs: dict[str, Any],
    desc: str,
    cache_key_extras: dict,
    num_proc: int,
) -> DatasetDict | None:
    """COLLECTIVE: every split of ``dataset`` as the ``input_ids`` and ``attention_mask`` rows ``process_row`` (the
    chat row map under ``render_kwargs``, its columns removed by ``remove_columns``) and its rejected-row filter leave,
    in row order. None, on every rank and before anything is written, unless on each rank
    :func:`supports_bulk_chat_encoding` holds and a spread of each split's rows encodes to what ``process_row`` makes
    of them."""
    matches = supports_bulk_chat_encoding(tokenizer, dataset, remove_columns)
    if matches:
        encode_run = functools.partial(
            _encode_run,
            tokenizer=tokenizer,
            encoder=build_bulk_encoder(tokenizer),
            eos_token_ids=eos_token_ids,
            max_length=max_length,
            render_kwargs=render_kwargs,
        )
        matches = all(_matches_row_map(process_row, rows, encode_run) for rows in dataset.values())
    # One verdict for every rank: a rank mapping row by row beside ranks encoding in bulk would leave their joins.
    if not rank_consensus(matches).all_ok:
        return None
    cache_dir = ensure_cache_dir()
    name = map_cache_file_name("chat_rows", process_row, dataset, desc, {}, cache_key_extras=cache_key_extras)
    encoded = DatasetDict()
    for split, rows in dataset.items():
        target = os.path.join(cache_dir, name.replace(".arrow", f"_{split}.arrow"))
        encoded[split] = run_load_rank_first(
            functools.partial(_publish_rows, encode_run, rows, num_proc, target),
            f"chat rows in bulk ({desc}, {split})",
        )
    report_rejected_rows(
        dataset_total_size(dataset), dataset_total_size(encoded), "processing (checked via input_ids)"
    )
    return encoded
