#!/usr/bin/env python
"""``build_tables_in_forks`` (:mod:`halo.data.pipeline.forked_tables`): the rows come back in run order whichever
worker built them, a worker that raises or dies fails the call, and the workers fork before the parent prepares."""

import os
import time

import pyarrow as pa
import pytest

from halo.data.pipeline.forked_tables import build_tables_in_forks, supports_forked_tables

pytestmark = pytest.mark.skipif(not supports_forked_tables(), reason="the platform cannot fork")


def _run_table(run: int) -> pa.Table:
    """``run % 4`` rows, so some runs hold none; each row names its run and its place in it."""
    rows = run % 4
    return pa.table({"run": pa.array([run] * rows, pa.int64()), "place": pa.array(list(range(rows)), pa.int64())})


@pytest.mark.parametrize("num_proc", [1, 3, 16])
def test_rows_come_back_in_run_order(tmp_path, num_proc) -> None:
    built = build_tables_in_forks(_run_table, 41, num_proc, str(tmp_path / "rows"))
    expected = [(run, place) for run in range(41) for place in range(run % 4)]
    assert list(zip(built["run"], built["place"], strict=True)) == expected
    assert len(os.listdir(tmp_path)) == num_proc, "one file per worker"


def _worker_table(run: int) -> pa.Table:
    time.sleep(0.05)
    return pa.table({"worker": [os.getpid()], "forked_by": [os.getppid()]})


def test_the_workers_fork_one_another(tmp_path) -> None:
    """Eight workers are three forks deep: only the first is this process's child, and four of them fork none."""
    built = build_tables_in_forks(_worker_table, 64, 8, str(tmp_path / "rows"))
    forked_by = dict(zip(built["worker"], built["forked_by"], strict=True))
    assert len(forked_by) == 8
    assert list(forked_by.values()).count(os.getpid()) == 1
    assert len(set(forked_by.values()) - {os.getpid()}) == 4


def test_the_costliest_runs_are_taken_first(tmp_path) -> None:
    """One worker writes its runs in the order it took them; the dataset still reads in run order."""
    costs = [3.0, 9.0, 1.0, 7.0, 5.0]
    built = build_tables_in_forks(lambda run: pa.table({"run": [run, run]}), 5, 1, str(tmp_path / "rows"), costs)
    with pa.OSFile(str(tmp_path / "rows-00000.arrow")) as source:
        taken = pa.ipc.open_stream(source).read_all().column("run").to_pylist()
    assert taken == [1, 1, 3, 3, 4, 4, 0, 0, 2, 2]
    assert built["run"] == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_runs_without_rows_keep_the_schema(tmp_path) -> None:
    built = build_tables_in_forks(lambda run: _run_table(0), 5, 2, str(tmp_path / "rows"))
    assert len(built) == 0
    assert built.column_names == ["run", "place"]


late: list[str] = []


def _offset_runs(offset: int):
    return lambda run: pa.table({"run": [run + offset], "late": [len(late)]})


def test_the_workers_fork_while_the_parent_prepares(tmp_path) -> None:
    """Each worker takes the prepared value over its pipe: what the parent set while preparing never reached it."""

    def prepare() -> int:
        late.append("set after the fork")
        return 100

    try:
        built = build_tables_in_forks(_offset_runs, 12, 4, str(tmp_path / "rows"), prepare=prepare)
    finally:
        late.clear()
    assert built["run"] == list(range(100, 112))
    assert set(built["late"]) == {0}


def test_nothing_prepared_builds_nothing(tmp_path) -> None:
    assert build_tables_in_forks(_offset_runs, 12, 4, str(tmp_path / "rows"), prepare=lambda: None) is None


def test_a_failed_preparation_raises_and_ends_the_workers(tmp_path) -> None:
    def prepare() -> int:
        raise KeyError("nothing to prepare")

    with pytest.raises(KeyError, match="nothing to prepare"):
        build_tables_in_forks(_offset_runs, 12, 4, str(tmp_path / "rows"), prepare=prepare)


def _fail_on_seven(run: int) -> pa.Table:
    if run == 7:
        raise KeyError("run seven is broken")
    return _run_table(run)


def test_a_worker_exception_raises_with_its_traceback(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="run seven is broken"):
        build_tables_in_forks(_fail_on_seven, 20, 4, str(tmp_path / "rows"))


def _die_on_three(run: int) -> pa.Table:
    if run == 3:
        os._exit(9)
    return _run_table(run)


def test_a_dead_worker_raises(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="worker . exited before it reported"):
        build_tables_in_forks(_die_on_three, 20, 4, str(tmp_path / "rows"))


def test_no_run_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="at least one run"):
        build_tables_in_forks(_run_table, 0, 4, str(tmp_path / "rows"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
