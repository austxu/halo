"""Raw-text rows to token ids in bulk: runs of rows go through a fast tokenizer's Rust batch encoder, or piecewise
through its BPE model, in forked workers that close the rows (truncation, EOS, rejected rows) as arrays and write
Arrow. The rows are the ones the per-row text map and its rejected-row filter leave."""

import functools
import itertools
import logging
import mmap
import multiprocessing
import os
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordLevel, WordPiece
from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

from halo.data.pipeline.bpe_pieces import TOKEN_ID_DTYPE, PieceEncoder, PieceSplit, find_piece_split
from halo.data.pipeline.forked_tables import build_tables_in_forks, supports_forked_tables

logger = logging.getLogger(__name__)

# Runs per worker: enough that the workers finish within a small share of the whole of each other, whatever the rows'
# lengths.
_RUNS_PER_WORKER = 16
# Rows compared against the tokenizer's own call before any worker starts.
_PROBE_ROWS = 8
# What the tokenizer's call runs before the Rust encoder; a class replacing either may change the ids.
_CALL_PATH = ("__call__", "_encode_plus")
# The models a map worker's pickled copy of the tokenizer holds exactly. A Unigram model's scores change in their last
# bit on that trip and break ties another way, so only the row map gives its rows.
_EXACTLY_PICKLED_MODELS = (BPE, WordLevel, WordPiece)


class BatchEncoder:
    """The tokenizer's Rust batch encoder, without the offsets and the Python lists a tokenizer call builds."""

    def __init__(self, backend: Tokenizer) -> None:
        self._backend = backend

    def encode(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """The ids of every text end to end, and each text's count."""
        encodings = self._backend.encode_batch_fast(texts, add_special_tokens=False)
        lengths = np.fromiter(map(len, encodings), dtype=np.int64, count=len(encodings))
        ids = itertools.chain.from_iterable(encoding.ids for encoding in encodings)
        return np.fromiter(ids, dtype=TOKEN_ID_DTYPE, count=int(lengths.sum())), lengths


def supports_bulk_text_encoding(tokenizer: PreTrainedTokenizerBase, dataset: Dataset, text_field: str) -> bool:
    """Whether :func:`encode_text_rows` reproduces the per-row map: a fast tokenizer whose class leaves the call path
    to the Rust encoder alone and whose model a map worker's copy holds exactly, a string column, and a platform that
    forks."""
    kind = type(tokenizer)
    if not issubclass(kind, PreTrainedTokenizerFast) or not supports_forked_tables():
        return False
    if any(getattr(kind, name) is not getattr(PreTrainedTokenizerFast, name) for name in _CALL_PATH):
        return False
    if not isinstance(tokenizer.backend_tokenizer.model, _EXACTLY_PICKLED_MODELS):
        return False
    if text_field not in dataset.column_names:
        return False
    column = dataset.features.arrow_schema.field(text_field).type
    return pa.types.is_string(column) or pa.types.is_large_string(column)


def close_rows(
    ids: np.ndarray, lengths: np.ndarray, cap: int | None, eos_id: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """Each row cut to ``cap`` ids and ended with ``eos_id`` (None skips either), then the empty rows dropped: the
    ids end to end and the kept rows' counts."""
    kept = lengths if cap is None else np.minimum(lengths, cap)
    if cap is not None and int(kept.sum()) != ids.size:
        starts = np.cumsum(lengths) - lengths
        ids = ids[np.arange(ids.size) - np.repeat(starts, lengths) < np.repeat(kept, lengths)]
    if eos_id is not None:
        ends = np.cumsum(kept + 1)
        closed = np.empty(int(ends[-1]) if ends.size else 0, dtype=ids.dtype)
        body = np.ones(closed.size, dtype=bool)
        body[ends - 1] = False
        closed[body] = ids
        closed[ends - 1] = eos_id
        ids, kept = closed, kept + 1
    return ids, kept[kept > 0]


def _token_table(ids: np.ndarray, lengths: np.ndarray) -> pa.Table:
    """The columns at the widths ``datasets`` gives them in a map's output: 32-bit ids, an 8-bit mask."""
    offsets = pa.array(np.concatenate(([0], np.cumsum(lengths))), type=pa.int32())
    return pa.table(
        {
            "input_ids": pa.ListArray.from_arrays(offsets, pa.array(ids)),
            "attention_mask": pa.ListArray.from_arrays(offsets, pa.array(np.ones(ids.size, dtype=np.int8))),
        }
    )


def _encode_run(
    run: int,
    *,
    texts: pa.ChunkedArray,
    bounds: np.ndarray,
    encoder,
    cap: int | None,
    eos_id: int | None,
    batches: "_PackedBatches | None",
) -> pa.Table | None:
    """Rows ``bounds[run]`` to ``bounds[run + 1]`` as closed token rows; a null or empty text is a rejected row. With
    ``batches`` the rows go to their batch, and the run that completes one returns it finished."""
    # A worker is one of the row's processes: the Rust encoder stays on its thread.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    start, end = int(bounds[run]), int(bounds[run + 1])
    kept = [text for text in texts.slice(start, end - start).to_pylist() if text]
    ids, lengths = encoder.encode(kept) if kept else (np.empty(0, dtype=TOKEN_ID_DTYPE), np.empty(0, dtype=np.int64))
    ids, lengths = close_rows(ids, lengths, cap, eos_id)
    return _token_table(ids, lengths) if batches is None else batches.add(run, ids, lengths)


class _PackedBatches:
    """Batches of token rows that several runs fill, each run from whichever worker took it: a run leaves its rows
    in memory the workers share, and the run that fills a batch last hands the whole batch to ``finish_batch``. Built
    before the workers fork, with ``slots`` ids and row counts of room; a run past that room keeps a file instead."""

    def __init__(
        self, first_runs: np.ndarray, slots: int, path_stem: str, finish_batch: Callable[[pa.Table], pa.Table]
    ) -> None:
        context = multiprocessing.get_context("fork")
        self._first_runs = first_runs
        self._path_stem = path_stem
        self._finish_batch = finish_batch
        self._waiting = context.Array("q", np.diff(first_runs).tolist())
        # Anonymous, so the forked workers map the same pages and only the ones written exist.
        self._shared = mmap.mmap(-1, max(1, slots) * TOKEN_ID_DTYPE.itemsize)
        self._slots = slots
        self._taken = context.Value("q", 0)
        # Per run: where its rows start in the shared memory (-1 in a file), its ids and its rows.
        self._spans = context.Array("q", 3 * int(first_runs[-1]), lock=False)

    def add(self, run: int, ids: np.ndarray, lengths: np.ndarray) -> pa.Table | None:
        """The finished batch of ``run`` when its rows were the last the batch waited for, else None."""
        size = ids.size + lengths.size
        with self._taken.get_lock():
            start = self._taken.value if self._taken.value + size <= self._slots else -1
            self._taken.value += size if start >= 0 else 0
        if start >= 0:
            shared = np.frombuffer(
                self._shared, dtype=TOKEN_ID_DTYPE, count=size, offset=start * TOKEN_ID_DTYPE.itemsize
            )
            shared[: ids.size], shared[ids.size :] = ids, lengths
        else:
            np.save(self._path(run), np.concatenate((ids, lengths.astype(ids.dtype))))
        self._spans[3 * run : 3 * run + 3] = [start, ids.size, lengths.size]
        batch = int(np.searchsorted(self._first_runs, run, side="right")) - 1
        with self._waiting.get_lock():
            self._waiting[batch] -= 1
            if self._waiting[batch]:
                return None
        parts = [self._take(part) for part in range(int(self._first_runs[batch]), int(self._first_runs[batch + 1]))]
        ids, lengths = (np.concatenate(column) for column in zip(*parts, strict=True))
        return self._finish_batch(_token_table(ids, lengths))

    def _take(self, run: int) -> tuple[np.ndarray, np.ndarray]:
        start, ids, rows = self._spans[3 * run : 3 * run + 3]
        if start >= 0:
            kept = np.frombuffer(
                self._shared, dtype=TOKEN_ID_DTYPE, count=ids + rows, offset=start * TOKEN_ID_DTYPE.itemsize
            )
        else:
            kept = np.load(self._path(run))
            os.remove(self._path(run))
        return kept[:ids], kept[ids:]

    def _path(self, run: int) -> str:
        return f"{self._path_stem}-{run}.npy"


def _balanced_bounds(sizes: np.ndarray, runs: int) -> np.ndarray:
    """Row boundaries of at most ``runs`` contiguous runs holding about equal bytes of text."""
    ends = np.cumsum(sizes, dtype=np.int64)
    targets = ends[-1] * np.arange(1, runs) / runs
    cuts = np.searchsorted(ends, targets, side="left") + 1
    return np.unique(np.concatenate(([0], np.minimum(cuts, sizes.size), [sizes.size])))


def _batch_bounds(sizes: np.ndarray, batch_rows: int) -> np.ndarray:
    """Row boundaries of the runs holding ``batch_rows`` non-empty texts each, the last one the rest."""
    kept = np.cumsum(sizes > 0)
    full = np.flatnonzero((sizes > 0) & (kept % batch_rows == 0) & (kept < kept[-1])) + 1
    return np.concatenate(([0], full, [sizes.size]))


def _build_encoder(backend: Tokenizer, split: PieceSplit | None) -> "BatchEncoder | PieceEncoder":
    return BatchEncoder(backend) if split is None else PieceEncoder(backend, split)


def _find_checked_split(tokenizer: PreTrainedTokenizerBase, texts: pa.ChunkedArray) -> tuple[PieceSplit | None] | None:
    """The tokenizer's :func:`find_piece_split` in a tuple, or None when the encoder it selects gives the first rows
    other ids than the tokenizer's own call, the row map's."""
    backend = tokenizer.backend_tokenizer
    split = find_piece_split(backend)
    logger.info(f"Text rows take the {'piecewise BPE' if split is not None else 'batch'} encoder")
    probe = [text for text in texts.slice(0, _PROBE_ROWS).to_pylist() if text]
    if not probe:
        return (split,)
    expected = [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in probe]
    ids, lengths = _build_encoder(backend, split).encode(probe)
    matches = lengths.tolist() == list(map(len, expected)) and ids.tolist() == list(itertools.chain(*expected))
    return (split,) if matches else None


def _start_runs(
    checked_split: tuple[PieceSplit | None], *, backend: Tokenizer, **run: Any
) -> Callable[[int], pa.Table]:
    """A worker's :func:`_encode_run`, on the encoder the parent found while the worker forked."""
    return functools.partial(_encode_run, encoder=_build_encoder(backend, *checked_split), **run)


def encode_text_rows(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerFast,
    *,
    text_field: str,
    max_length: int,
    append_eos: bool,
    truncate: bool,
    num_proc: int,
    path_stem: str,
    batch_rows: int | None = None,
    finish_batch: Callable[[pa.Table], pa.Table] | None = None,
) -> Dataset | None:
    """``input_ids`` and ``attention_mask`` of every row of ``dataset`` with a non-empty text, in row order, built by
    ``num_proc`` workers into Arrow files under ``path_stem``: what the per-row text map and its rejected-row filter
    produce. None when the encoder disagrees with the tokenizer's call on the first rows, before any row is encoded.
    Call it where :func:`supports_bulk_text_encoding` holds.

    With ``batch_rows`` the workers hand ``finish_batch`` those rows in batches of exactly that many, the last one the
    rest, and write what it returns: the batches a ``datasets`` map of that batch size over the rows would see. That
    needs an EOS on every row and at least one non-empty text, so the batches are known before any text is encoded."""
    if dataset._indices is not None:
        dataset = dataset.flatten_indices()
    texts = dataset.data.column(text_field)
    # The call the row map makes: it leaves the backend's truncation, padding and special-token splitting as the
    # encoder must find them.
    tokenizer("", add_special_tokens=False, truncation=False)
    eos_id = tokenizer.eos_token_id if append_eos else None
    cap = None if not truncate else max_length if eos_id is None else max_length - 1
    sizes = pc.fill_null(pc.binary_length(texts), 0).to_numpy()
    bounds, batches = _balanced_bounds(sizes, num_proc * _RUNS_PER_WORKER), None
    if batch_rows is None:
        pass
    elif eos_id is None or not sizes.any():
        raise ValueError("Batches of encoded rows need an EOS on every row and a non-empty text to hold.")
    else:
        # Runs as fine as an unbatched call's, cut at the batches' bounds as well, so the workers end together however
        # few the batches are.
        batch_bounds = _batch_bounds(sizes, batch_rows)
        bounds = np.union1d(batch_bounds, bounds)
        # A token spans a byte or more of nearly any text, and every row adds an EOS and a count.
        slots = int(sizes.sum()) + 2 * sizes.size
        batches = _PackedBatches(np.searchsorted(bounds, batch_bounds), slots, path_stem, finish_batch)
    logger.info(f"Encoding {len(texts)} texts in {len(bounds) - 1} runs on {num_proc} workers")
    start_runs = functools.partial(
        _start_runs,
        backend=tokenizer.backend_tokenizer,
        texts=texts,
        bounds=bounds,
        cap=cap,
        eos_id=eos_id,
        batches=batches,
    )
    costs = np.add.reduceat(sizes, bounds[:-1]).tolist()
    find_split = functools.partial(_find_checked_split, tokenizer, texts)
    encoded = build_tables_in_forks(start_runs, len(bounds) - 1, num_proc, path_stem, costs, prepare=find_split)
    if encoded is None:
        return None
    if finish_batch is not None:
        return encoded
    # A map's output keeps its input's info and split, with the features of what it wrote.
    info = dataset.info.copy()
    info.features = encoded.features
    return Dataset(encoded.data, info=info, split=dataset.split)
