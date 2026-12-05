#!/usr/bin/env python
"""``build_tables_in_forks`` (:mod:`halo.data.pipeline.forked_tables`): the rows come back in run order whichever
worker built them, in the file a save of them writes, and a worker that raises or dies fails the call."""

import filecmp
import gc
import os
import time

import pyarrow as pa
import pytest
from datasets import Dataset

from halo.data.pipeline.forked_tables import (
    build_tables_in_forks,
    has_saved_rows,
    link_saved_rows,
    live_objects_frozen,
    supports_forked_tables,
)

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
    assert len(os.listdir(tmp_path)) == num_proc + 1, "one file per worker and the rows in order"


def _worker_table(run: int) -> pa.Table:
    time.sleep(0.05)
    return pa.table({"worker": [os.getpid()], "forked_by": [os.getppid()]})


def test_every_worker_is_forked_by_the_caller(tmp_path) -> None:
    built = build_tables_in_forks(_worker_table, 64, 8, str(tmp_path / "rows"))
    assert len(set(built["worker"])) == 8
    assert set(built["forked_by"]) == {os.getpid()}


def test_one_worker_takes_the_runs_in_order(tmp_path) -> None:
    build_tables_in_forks(lambda run: pa.table({"run": [run, run]}), 5, 1, str(tmp_path / "rows"))
    with pa.OSFile(str(tmp_path / "rows-00000.arrow")) as source:
        taken = pa.ipc.open_stream(source).read_all().column("run").to_pylist()
    assert taken == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def _wide_table(run: int) -> pa.Table:
    """Up to 899 rows, so the 1000-row batches of a save cut across the runs."""
    rows = run * 131 % 900
    return pa.table({"input_ids": pa.array([[run, place] for place in range(rows)], pa.list_(pa.int32()))})


@pytest.mark.parametrize("num_proc", [1, 5])
def test_the_rows_are_the_file_their_save_writes(tmp_path, num_proc) -> None:
    built = build_tables_in_forks(_wide_table, 23, num_proc, str(tmp_path / "rows")).with_format("numpy")
    assert has_saved_rows(built)
    Dataset(pa.concat_tables([_wide_table(run) for run in range(23)])).save_to_disk(str(tmp_path / "saved"))
    linked = str(tmp_path / "linked.arrow")
    link_saved_rows(built, linked)
    assert filecmp.cmp(linked, tmp_path / "saved" / "data-00000-of-00001.arrow", shallow=False)
    assert os.path.samefile(linked, tmp_path / "rows.arrow")


def test_changed_rows_are_no_saved_file(tmp_path, monkeypatch) -> None:
    built = build_tables_in_forks(_wide_table, 23, 2, str(tmp_path / "rows"))
    assert not has_saved_rows(built.select(range(1, len(built))))
    assert not has_saved_rows(built.shuffle(seed=0))
    assert not has_saved_rows(built.rename_column("input_ids", "ids"))
    assert not has_saved_rows(Dataset(pa.concat_tables([_wide_table(run) for run in range(23)])))
    monkeypatch.setattr("datasets.config.MAX_SHARD_SIZE", "64KB")
    assert not has_saved_rows(built), "a save would cut the rows into several files"


def _late_rows(run: int) -> pa.Table:
    time.sleep(0.3 * run)
    return _run_table(run)


def test_a_worker_whose_first_run_is_empty_is_read_once_it_has_rows(tmp_path) -> None:
    """Its file holds no schema until the second run's rows are in it."""
    built = build_tables_in_forks(_late_rows, 3, 1, str(tmp_path / "rows"))
    assert built["run"] == [1, 2, 2]


def test_runs_without_rows_keep_the_schema(tmp_path) -> None:
    built = build_tables_in_forks(lambda run: _run_table(0), 5, 2, str(tmp_path / "rows"))
    assert len(built) == 0
    assert built.column_names == ["run", "place"]


def _child_pids() -> set[str]:
    pids = set()
    for thread in os.listdir("/proc/self/task"):
        with open(f"/proc/self/task/{thread}/children") as children:
            pids.update(children.read().split())
    return pids


def test_no_worker_outlives_the_build(tmp_path) -> None:
    """An exited worker nobody waited for stays a child of the process until something reaps it."""
    before = _child_pids()
    build_tables_in_forks(_run_table, 20, 4, str(tmp_path / "rows"))
    assert _child_pids() <= before


def test_live_objects_are_frozen_for_the_block_alone() -> None:
    gc.unfreeze()
    kept = [[index] for index in range(1000)]
    with live_objects_frozen():
        assert gc.get_freeze_count() >= len(kept)
    assert gc.get_freeze_count() == 0, "the objects stayed out of the collector's reach"
    gc.freeze()
    try:
        held = gc.get_freeze_count()
        more = [[index] for index in range(1000)]
        with live_objects_frozen():
            assert gc.get_freeze_count() >= held + len(more)
        assert gc.get_freeze_count() >= held, "objects another owner froze were released"
    finally:
        gc.unfreeze()


def _frozen_count_table(run: int) -> pa.Table:
    return pa.table({"frozen": [gc.get_freeze_count()]})


def test_workers_hold_what_they_inherit_frozen(tmp_path) -> None:
    """A worker's collections then walk only what it builds, and the calling process gets its objects back."""
    gc.unfreeze()
    built = build_tables_in_forks(_frozen_count_table, 6, 3, str(tmp_path / "rows"))
    assert min(built["frozen"]) > 0
    assert gc.get_freeze_count() == 0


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
