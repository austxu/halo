"""Arrow tables built by forked workers and read back in order: the workers share one counter into the schedule of
runs, each appends the table of every run it takes to its own Arrow file, and the parent memory-maps the tables in run
order."""

import multiprocessing
import traceback
from collections.abc import Callable, Sequence
from multiprocessing.connection import Connection
from multiprocessing.sharedctypes import Synchronized

import pyarrow as pa
from datasets import Dataset
from datasets.table import MemoryMappedTable, Table, concat_tables


def supports_forked_tables() -> bool:
    """Whether workers can inherit the parent's memory: a run's inputs reach them unpickled."""
    return "fork" in multiprocessing.get_all_start_methods()


def _write_runs(
    build_table: Callable[[int], pa.Table],
    schedule: Sequence[int],
    next_run: Synchronized,
    path: str,
    report: Connection,
) -> None:
    """A worker: sends ``(written, failure)``, the ``(run, rows)`` pairs in file order and a traceback or None."""
    written: list[tuple[int, int]] = []
    failure = None
    try:
        with pa.OSFile(path, "wb") as sink:
            writer = None
            while True:
                with next_run.get_lock():
                    taken = next_run.value
                    next_run.value += 1
                if taken >= len(schedule):
                    break
                run = schedule[taken]
                table = build_table(run).combine_chunks()
                writer = writer or pa.ipc.new_stream(sink, table.schema)
                writer.write_table(table)
                written.append((run, table.num_rows))
            if writer is not None:
                writer.close()
    except BaseException:
        failure = traceback.format_exc()
    report.send((written, failure))


def _ordered_table(paths: list[str], written: list[list[tuple[int, int]]], runs: int) -> Table:
    """The rows of every run in run order, as slices of the workers' memory-mapped files."""
    slices: list[Table | None] = [None] * runs
    files = []
    for path, pairs in zip(paths, written, strict=True):
        if not pairs:
            continue
        files.append(MemoryMappedTable.from_file(path))
        offset = 0
        for run, rows in pairs:
            slices[run] = files[-1].slice(offset, rows)
            offset += rows
    missing = [run for run, piece in enumerate(slices) if piece is None]
    if missing:
        raise RuntimeError(f"no worker reported runs {missing[:10]} of {runs}: a worker died while it built them")
    filled = [piece for piece in slices if piece.num_rows]
    return concat_tables(filled) if filled else files[0].slice(0, 0)


def build_tables_in_forks(
    build_table: Callable[[int], pa.Table],
    runs: int,
    num_proc: int,
    path_stem: str,
    costs: Sequence[float] | None = None,
) -> Dataset:
    """``build_table(run)`` for every run in ``range(runs)``, built by ``num_proc`` forked workers and returned as one
    dataset in run order, memory-mapped from ``<path_stem>-<worker>.arrow``. Every table shares one schema; a run may
    hold no row. With ``costs`` (one per run) the costliest runs are taken first, so the workers end closer together.
    A worker's exception raises here as a ``RuntimeError`` carrying its traceback, once the other workers have ended
    the run each was building."""
    if runs < 1:
        raise ValueError("build_tables_in_forks needs at least one run: an output with no table has no schema")
    schedule = range(runs) if costs is None else sorted(range(runs), key=costs.__getitem__, reverse=True)
    context = multiprocessing.get_context("fork")
    next_run = context.Value("q", 0)
    paths = [f"{path_stem}-{worker:05d}.arrow" for worker in range(max(1, min(num_proc, runs)))]
    receivers, senders = zip(*(context.Pipe(duplex=False) for _ in paths), strict=True)
    workers = [
        context.Process(target=_write_runs, args=(build_table, schedule, next_run, path, send))
        for path, send in zip(paths, senders, strict=True)
    ]
    try:
        # One after another from this process: a worker starts on its runs the moment it is forked.
        for worker in workers:
            worker.start()
        for send in senders:
            send.close()
        written = []
        for worker, receive in enumerate(receivers):
            try:
                pairs, failure = receive.recv()
            except EOFError:
                failure = f"worker {worker} exited before it reported"
            if failure is not None:
                raise RuntimeError(f"A forked table worker failed:\n{failure}")
            written.append(pairs)
    except BaseException:
        # A worker a failure leaves running takes no further run, and ends with the one it is building.
        with next_run.get_lock():
            next_run.value = len(schedule)
        for worker in workers:
            if worker.pid is not None:
                worker.join()
        raise
    # Every worker has closed its file and reported; none is waited for, since a large process takes its time to exit.
    return Dataset(_ordered_table(paths, written, runs))
