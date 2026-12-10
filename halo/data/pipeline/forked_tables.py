"""Arrow tables built by forked workers and saved in order: the workers share one counter over the runs, each appends
the table of every run it takes to its own Arrow file, and the parent copies the runs in order into one file while the
workers build the next ones. That file holds the batches ``Dataset.save_to_disk`` writes, so a save of the rows is a
link to it."""

import contextlib
import gc
import multiprocessing
import os
import shutil
import traceback
from collections.abc import Callable, Iterator
from multiprocessing.connection import Connection, wait
from multiprocessing.sharedctypes import Synchronized

import pyarrow as pa
from datasets import Dataset, Features
from datasets import config as datasets_config
from datasets.arrow_writer import ArrowWriter
from datasets.table import InMemoryTable, MemoryMappedTable
from datasets.utils.py_utils import convert_file_size_to_int

# Files this process wrote in saved form, each with its row count.
_saved_rows: dict[str, int] = {}


def has_plain_rows(dataset: Dataset) -> bool:
    """Whether the underlying Arrow table exposes the same columns and values as a Python row lookup."""
    fmt = dataset.format
    return fmt["type"] is None and set(fmt["columns"]) == set(dataset.column_names)


def supports_forked_tables() -> bool:
    """Whether workers can inherit the parent's memory: a run's inputs reach them unpickled."""
    return "fork" in multiprocessing.get_all_start_methods()


def _write_runs(
    build_table: Callable[[int], pa.Table],
    runs: int,
    next_run: Synchronized,
    path: str,
    report: Connection,
) -> None:
    """A worker: sends ``(run, rows)`` once a run's table is in its file, and last a traceback or None."""
    failure = None
    try:
        with pa.OSFile(path, "wb") as sink:
            writer = None
            while True:
                with next_run.get_lock():
                    run = next_run.value
                    next_run.value += 1
                if run >= runs:
                    break
                table = build_table(run).combine_chunks()
                writer = writer or pa.ipc.new_stream(sink, table.schema)
                if table.num_rows:
                    writer.write_batch(table.to_batches()[0])
                report.send((run, table.num_rows))
            if writer is not None:
                writer.close()
    except BaseException:
        failure = traceback.format_exc()
    report.send(failure)


class _SavedRows:
    """One Arrow file of the tables added in order, in the batches ``Dataset.save_to_disk`` writes."""

    def __init__(self, path: str) -> None:
        self._path = path
        self._writer: ArrowWriter | None = None
        self._pending: list[pa.Table] = []

    def add(self, table: pa.Table) -> None:
        if self._writer is None:
            features = Features.from_arrow_schema(table.schema)
            self._writer = ArrowWriter(features=features, path=self._path, embed_local_files=True)
        self._pending.append(table)
        if sum(map(len, self._pending)) >= datasets_config.DEFAULT_MAX_BATCH_SIZE:
            self._write_batches(whole_only=True)

    def close(self) -> int:
        """The rows written; none leaves no file."""
        if self._writer is None:
            return 0
        self._write_batches(whole_only=False)
        rows, _ = self._writer.finalize()
        self._writer.close()
        _saved_rows[self._path] = rows
        return rows

    def _write_batches(self, whole_only: bool) -> None:
        rows = pa.concat_tables(self._pending)
        batch = datasets_config.DEFAULT_MAX_BATCH_SIZE
        end = len(rows) // batch * batch if whole_only else len(rows)
        for start in range(0, end, batch):
            self._writer.write_table(rows.slice(start, batch))
        self._pending = [rows.slice(end)]


def _save_in_run_order(paths: list[str], receivers: list[Connection], runs: int, saved: _SavedRows) -> pa.Schema:
    """Copies every run's rows into ``saved`` in run order as the workers report them; returns the tables' schema."""
    listening = {receive: worker for worker, receive in enumerate(receivers)}
    readers: dict[int, pa.RecordBatchStreamReader] = {}
    reported: dict[int, tuple[int, int]] = {}
    next_saved = 0
    while listening:
        for receive in wait(list(listening)):
            try:
                report = receive.recv()
            except EOFError:
                report = f"worker {listening[receive]} exited before it reported"
            if isinstance(report, tuple):
                reported[report[0]] = (listening[receive], report[1])
            elif report is None:
                del listening[receive]
            else:
                raise RuntimeError(f"A forked table worker failed:\n{report}")
        while next_saved in reported:
            worker, rows = reported.pop(next_saved)
            if rows:
                # A worker's file holds its schema once it holds a batch, or is closed.
                if worker not in readers:
                    readers[worker] = pa.ipc.open_stream(pa.OSFile(paths[worker]))
                saved.add(pa.Table.from_batches([readers[worker].read_next_batch()]))
            next_saved += 1
    if next_saved < runs:
        raise RuntimeError(f"no worker reported run {next_saved} of {runs}: a worker died while it built it")
    # Every worker has closed its file, and the one that took the last run wrote a schema.
    return pa.ipc.open_stream(pa.OSFile(paths[worker])).schema


def has_saved_rows(rows: Dataset) -> bool:
    """Whether ``rows`` are, whole and in order, a file :func:`build_tables_in_forks` wrote, and ``rows.save_to_disk``
    would write that one file again rather than cut the rows into several."""
    table = rows.data
    if not isinstance(table, MemoryMappedTable) or rows._indices is not None:
        return False
    # Every dataset replays its features into the schema's metadata; anything else changed the columns.
    if _saved_rows.get(table.path) != len(rows) or any(
        name != "replace_schema_metadata" for name, *_ in table.replays
    ):
        return False
    return rows._estimate_nbytes() < convert_file_size_to_int(datasets_config.MAX_SHARD_SIZE)


def link_saved_rows(rows: Dataset, path: str) -> None:
    """Puts the file of ``rows``, which :func:`has_saved_rows` holds for, at ``path``: a link, or a copy across
    filesystems."""
    if os.path.exists(path):
        os.remove(path)
    try:
        os.link(rows.data.path, path)
    except OSError:
        shutil.copyfile(rows.data.path, path)


@contextlib.contextmanager
def live_objects_frozen() -> Iterator[None]:
    """Within the block the objects alive at its start are out of the collector's generations, in this process and in
    the workers it forks, so no collection of theirs walks what they inherit (a loaded vocabulary is over a million
    objects); at its end they are back. The collector holds one frozen set, so where the process had frozen objects
    before the block, they all stay frozen after it."""
    held = gc.get_freeze_count()
    gc.freeze()
    try:
        yield
    finally:
        if not held:
            gc.unfreeze()


def build_tables_in_forks(
    build_table: Callable[[int], pa.Table],
    runs: int,
    num_proc: int,
    path_stem: str,
) -> Dataset:
    """``build_table(run)`` for every run in ``range(runs)``, built by ``num_proc`` forked workers and returned as one
    dataset in run order, memory-mapped from ``<path_stem>.arrow``. Every table shares one schema; a run may hold no
    row. A worker's exception raises here as a ``RuntimeError`` carrying its traceback, once the other workers have
    ended the run each was building."""
    if runs < 1:
        raise ValueError("build_tables_in_forks needs at least one run: an output with no table has no schema")
    context = multiprocessing.get_context("fork")
    next_run = context.Value("q", 0)
    paths = [f"{path_stem}-{worker:05d}.arrow" for worker in range(max(1, min(num_proc, runs)))]
    receivers, senders = zip(*(context.Pipe(duplex=False) for _ in paths), strict=True)
    workers = [
        context.Process(target=_write_runs, args=(build_table, runs, next_run, path, send))
        for path, send in zip(paths, senders, strict=True)
    ]
    saved = _SavedRows(f"{path_stem}.arrow")
    try:
        with live_objects_frozen():
            # One after another from this process: a worker starts on its runs the moment it is forked.
            for worker in workers:
                worker.start()
            for send in senders:
                send.close()
            schema = _save_in_run_order(paths, list(receivers), runs, saved)
    except BaseException:
        # A worker a failure leaves running takes no further run, and ends with the one it is building.
        with next_run.get_lock():
            next_run.value = runs
        for worker in workers:
            if worker.pid is not None:
                worker.join()
        raise
    # Every worker has closed its file and reported, so each only has to exit: none is left for a later reaper.
    for worker in workers:
        worker.join()
    if not saved.close():
        return Dataset(InMemoryTable(schema.empty_table()))
    return Dataset(MemoryMappedTable.from_file(f"{path_stem}.arrow"))
