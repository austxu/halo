"""Arrow tables built by forked workers and read back in order: the workers share one counter into the schedule of
runs, each appends the table of every run it takes to its own Arrow file, and the parent memory-maps the tables in run
order. The workers fork one another, so the last of them starts after a few forks, not one per worker."""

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


def _branch_out(
    build_table: Callable[[int], pa.Table],
    schedule: Sequence[int],
    next_run: Synchronized,
    paths: Sequence[str],
    reports: Sequence[Connection],
    first: int,
    last: int,
) -> None:
    """Worker ``first``, once it has forked a branch for the later half of workers ``first`` to ``last`` until it
    stands alone: sixteen workers are then four forks deep, where a fork of a large parent is the slow step."""
    context = multiprocessing.get_context("fork")
    branches = []
    while last - first > 1:
        middle = (first + last + 1) // 2
        branch = context.Process(
            target=_branch_out, args=(build_table, schedule, next_run, paths, reports, middle, last)
        )
        branch.start()
        branches.append(branch)
        last = middle
    _write_runs(build_table, schedule, next_run, paths[first], reports[first])
    for branch in branches:
        branch.join()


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
    root = context.Process(target=_branch_out, args=(build_table, schedule, next_run, paths, senders, 0, len(paths)))
    try:
        root.start()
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
        root.join()
        raise
    # Every worker has closed its file and reported; none is waited for, since a large process takes its time to exit.
    return Dataset(_ordered_table(paths, written, runs))
