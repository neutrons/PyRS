"""Tests of the comparison logic of ``tests/scripts/compare_reduction.py`` (#1178), on synthetic contents."""

import csv
import subprocess
from pathlib import Path
from typing import Dict

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

import pyrs
from tests.scripts import compare_reduction as tool
from tests.scripts import compare_reduction_worker as worker
from tests.scripts.compare_reduction import Category, Status

MAIN = "reduced diffraction data/main"


def _contents() -> Dict[str, np.ndarray]:
    return {
        "raw data/logs/sub-runs": np.array([1, 2, 3]),
        "raw data/logs/sx": np.array([0.0, 1.0, 2.0]),
        "raw data/logs/run_title": np.array(["a", "a", "a"]),
        "instrument/monochromator setting/wave length": np.array([1.5]),
        "reduced diffraction data/2theta": np.array([[80.0, 81.0], [82.0, 83.0], [84.0, 85.0]]),
        MAIN: np.array([[10.0, np.nan], [20.0, 30.0], [40.0, 50.0]]),
    }


@pytest.mark.parametrize(
    "name, category",
    [
        (MAIN, Category.INTENSITY),
        (MAIN + "_var", Category.VARIANCE),
        ("reduced diffraction data/2theta", Category.TWO_THETA),
        ("raw data/logs/sub-runs", Category.SUB_RUNS),
        ("raw data/logs/sx@units", Category.SAMPLE_LOG),
        ("instrument/monochromator setting/wave length", Category.WAVELENGTH),
        ("mask/detector/_DEFAULT_", Category.OTHER),
    ],
)
def test_categorize(name, category):
    # Act
    result = tool.categorize(name)

    # Assert
    assert result is category


def test_compare_items_equal_contents_all_identical():
    # Arrange: includes a NaN at the same place on both sides
    old, new = _contents(), _contents()

    # Act
    rows = tool.compare_items(old, new)

    # Assert
    assert {row.status for row in rows} == {Status.IDENTICAL}
    assert len([row for row in rows if row.name == MAIN]) == 3


def test_compare_items_locates_pattern_difference():
    # Arrange
    old, new = _contents(), _contents()
    new[MAIN][1] = [20.5, 33.0]

    # Act
    (row,) = [r for r in tool.compare_items(old, new) if r.status is not Status.IDENTICAL]

    # Assert
    assert (row.category, row.sub_run, row.index, row.two_theta) == (Category.INTENSITY, 2, "1", 83.0)
    assert (row.n_different, row.max_abs_diff) == (2, 3.0)
    assert row.max_rel_diff == pytest.approx(3.0 / 33.0)


def test_compare_items_tiny_difference_is_not_tolerated():
    # Arrange
    old, new = _contents(), _contents()
    new["instrument/monochromator setting/wave length"] = np.nextafter([1.5], 2.0)

    # Act
    (row,) = [r for r in tool.compare_items(old, new) if r.status is not Status.IDENTICAL]

    # Assert
    assert row.category is Category.WAVELENGTH
    assert row.max_abs_diff == pytest.approx(2.0**-52)


def test_compare_items_one_sided_nan_is_reported():
    # Arrange
    old, new = _contents(), _contents()
    new[MAIN][0, 1] = 7.0

    # Act
    (row,) = [r for r in tool.compare_items(old, new) if r.status is not Status.IDENTICAL]

    # Assert
    assert (row.status, row.n_different, row.max_abs_diff) == (Status.DIFFERS, 1, None)
    assert "NaN on one side only at 1" in row.note


def test_compare_items_matches_by_sub_run_number():
    # Arrange: next lacks sub-run 2
    old, new = _contents(), _contents()
    for name in new:
        if name != "instrument/monochromator setting/wave length":
            new[name] = new[name][[0, 2]]

    # Act
    rows = tool.compare_items(old, new)

    # Assert
    patterns = {r.sub_run: r.status for r in rows if r.name == MAIN}
    assert patterns == {1: Status.IDENTICAL, 2: Status.ONLY_OLD, 3: Status.IDENTICAL}
    (log,) = [r for r in rows if r.name == "raw data/logs/sx"]
    assert log.status is Status.SUB_RUNS_DIFFER
    (axis,) = [r for r in rows if r.name == "raw data/logs/sub-runs"]
    assert axis.status is Status.SHAPE_MISMATCH


def test_compare_items_log_difference_names_sub_run():
    # Arrange
    old, new = _contents(), _contents()
    new["raw data/logs/sx"][2] = 2.25
    new["raw data/logs/run_title"][1] = "b"

    # Act
    rows = {r.name: r for r in tool.compare_items(old, new) if r.status is not Status.IDENTICAL}

    # Assert
    assert (rows["raw data/logs/sx"].sub_run, rows["raw data/logs/sx"].max_abs_diff) == (3, 0.25)
    title = rows["raw data/logs/run_title"]
    assert (title.sub_run, title.old_value, title.new_value) == (2, "a", "b")


def test_compare_items_reports_one_sided_and_attribute():
    # Arrange
    old, new = _contents(), _contents()
    old["raw data/logs/sx@units"] = np.array("mm")
    new["raw data/logs/sx@units"] = np.array("m")
    new["instrument/reduction/reduction_json"] = np.array("{}")

    # Act
    rows = {r.name: r for r in tool.compare_items(old, new) if r.status is not Status.IDENTICAL}

    # Assert
    assert rows["raw data/logs/sx@units"].status is Status.DIFFERS
    assert rows["instrument/reduction/reduction_json"].status is Status.ONLY_NEW


@pytest.mark.parametrize("axis, message", [(None, "no 'raw data/logs/sub-runs'"), ([1, 1, 2], "repeats sub-run")])
def test_compare_items_bad_sub_run_axis_raises(axis, message):
    # Arrange
    old, new = _contents(), _contents()
    if axis is None:
        del new["raw data/logs/sub-runs"]
    else:
        new["raw data/logs/sub-runs"] = np.array(axis)

    # Act / Assert
    with pytest.raises(ValueError, match=message):
        tool.compare_items(old, new)


def test_largest_differences_keeps_top_and_unsized():
    # Arrange
    rows = [
        tool.Row(Category.INTENSITY, "small", Status.DIFFERS, max_abs_diff=1.0),
        tool.Row(Category.INTENSITY, "large", Status.DIFFERS, max_abs_diff=5.0),
        tool.Row(Category.INTENSITY, "missing", Status.ONLY_OLD),
        tool.Row(Category.INTENSITY, "same", Status.IDENTICAL),
    ]

    # Act
    kept = tool.largest_differences(rows, top=2)

    # Assert
    assert [r.name for r in kept] == ["missing", "large"]


def test_read_and_write_round_trip(tmp_path):
    # Arrange
    project = tmp_path / "reduced.h5"
    with h5py.File(project, "w") as handle:
        handle["raw data/logs/sub-runs"] = [1]
        handle["raw data/logs/run_title"] = np.array([b"title"])
        handle["raw data/logs/run_title"].attrs["units"] = "none"

    # Act
    contents = tool.read_project_file(project)
    tool.write_csv(tmp_path / "out.csv", tool.compare_items(contents, contents))

    # Assert
    assert contents["raw data/logs/run_title"].tolist() == ["title"]
    assert contents["raw data/logs/run_title@units"] == "none"
    with open(tmp_path / "out.csv", newline="") as handle:
        assert {row["status"] for row in csv.DictReader(handle)} == {"identical"}


@pytest.mark.parametrize(
    "new_axis, missing",
    [([1, 2], "only in old: [3]"), ([7, 8, 9], "only in new: [7, 8, 9]"), ([3, 2, 1], "order differs")],
)
def test_compare_items_axes_differ_never_identical(new_axis, missing):
    # Arrange: the log is as long as the old axis on both sides, so its values alone look equal
    old, new = _contents(), _contents()
    new["raw data/logs/sub-runs"], old["raw data/logs/sub-runs"] = np.array(new_axis), np.array([1, 2, 3])
    old["raw data/logs/constant"] = new["raw data/logs/constant"] = np.array([5.0, 5.0, 5.0])

    # Act
    rows = tool.compare_items(old, new)

    # Assert
    logs = [r for r in rows if r.category is Category.SAMPLE_LOG]
    assert logs and all(r.status is not Status.IDENTICAL and missing in r.note for r in logs)
    assert missing in tool.summarize(rows)


def test_compare_items_no_sub_runs_never_identical():
    # Arrange
    contents = {
        "raw data/logs/sub-runs": np.array([], dtype=int),
        "raw data/logs/sx": np.array([]),
        MAIN: np.empty((0, 2)),
    }

    # Act
    rows = tool.compare_items(contents, contents)

    # Assert
    statuses = {r.name: r.status for r in rows}
    assert statuses["raw data/logs/sx"] is Status.SUB_RUNS_DIFFER
    assert statuses[MAIN] is Status.SUB_RUNS_DIFFER


@pytest.mark.parametrize("kind", ["empty group", "soft link"])
def test_read_project_file_one_sided_entry_reported(tmp_path, kind):
    # Arrange
    for side in ("old", "new"):
        with h5py.File(tmp_path / side, "w") as handle:
            handle["raw data/logs/sub-runs"] = [1]
            if side == "new" and kind == "empty group":
                handle.create_group("extra")
            elif side == "new":
                handle["extra"] = h5py.SoftLink("/raw data")

    # Act
    rows = tool.compare_items(tool.read_project_file(tmp_path / "old"), tool.read_project_file(tmp_path / "new"))

    # Assert
    (row,) = [r for r in rows if r.status is not Status.IDENTICAL]
    assert (row.name.rstrip("/"), row.status) == ("extra", Status.ONLY_NEW)


def test_summarize_shows_nan_beside_finite_difference():
    # Arrange
    old, new = _contents(), _contents()
    new[MAIN][0] = [11.0, 7.0]

    # Act
    text = tool.summarize(tool.compare_items(old, new))

    # Assert
    assert f"NaN on one side only at 1 elements of {MAIN}" in text


def test_hash_source_follows_python_content_and_names(tmp_path: Path) -> None:
    # Arrange
    trees = [tmp_path / name for name in ("one", "copy", "edited", "renamed")]
    for tree in trees:
        (tree / "pyrs" / "sub").mkdir(parents=True)
        (tree / "pyrs" / "sub" / ("b.py" if tree.name == "renamed" else "a.py")).write_text("x = 1\n")
    (tmp_path / "copy" / "pyrs" / "notes.txt").write_text("not code")
    (tmp_path / "copy" / "outside.py").write_text("not in pyrs")
    (tmp_path / "edited" / "pyrs" / "sub" / "a.py").write_text("x = 2\n")

    # Act
    one, copy, edited, renamed = (tool.hash_source(tree) for tree in trees)

    # Assert
    assert one == copy
    assert len({one, edited, renamed}) == 3


def _invoke(tmp_path: Path, *, work_dir: Path):
    run = tmp_path / "HB2B_1.nxs.h5"
    run.touch()
    arguments = ["--run", str(run), "--calibration", str(run), "--work-dir", str(work_dir)]
    return CliRunner().invoke(tool.main, [*arguments, "--old-source", str(tmp_path), "--new-source", str(tmp_path)])


def test_main_failed_reduction_removes_earlier_tables(tmp_path, monkeypatch):
    # Arrange
    tables = [tmp_path / "out" / "HB2B_1" / f"HB2B_1_{kind}.csv" for kind in ("comparison", "largest")]
    tables[0].parent.mkdir(parents=True)
    for table in tables:
        table.write_text("stale")

    def fail(*args, **kwargs):
        raise RuntimeError("reduction failed")

    monkeypatch.setattr(tool, "reduce_side", fail)

    # Act
    result = _invoke(tmp_path, work_dir=tmp_path / "out")

    # Assert
    assert isinstance(result.exception, RuntimeError)
    assert not any(table.exists() for table in tables)


@pytest.mark.parametrize("work_dir", ["link/out", "archive/leaves/out", "alias/out"])
def test_main_work_dir_in_archive_raises(tmp_path, monkeypatch, work_dir):
    # Arrange: the archive is itself a symlink, and holds a symlink leading out of it
    (tmp_path / "store").mkdir()
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "archive").symlink_to(tmp_path / "store")
    (tmp_path / "store" / "leaves").symlink_to(tmp_path / "elsewhere")
    (tmp_path / "link").symlink_to(tmp_path / "archive")
    (tmp_path / "alias").symlink_to(tmp_path / "store")
    monkeypatch.setattr(tool, "ARCHIVE", tmp_path / "archive")

    # Act
    result = _invoke(tmp_path, work_dir=tmp_path / work_dir)

    # Assert
    assert result.exit_code == 2
    assert "read-only" in result.output


def test_reduce_side_worker_writes_no_bytecode(tmp_path, monkeypatch):
    # Arrange
    environments = []

    def record(command, **kwargs):
        environments.append(kwargs["env"])
        (tmp_path / "reduced.h5").touch()
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(tool.subprocess, "run", record)

    # Act
    tool.reduce_side(tmp_path, run_file=tmp_path, calibration=tmp_path, mask=None, vanadium=None, output_dir=tmp_path)

    # Assert
    assert environments[0]["PYTHONDONTWRITEBYTECODE"] == "1"


def test_worker_pyrs_outside_source_pyrs_raises(tmp_path, monkeypatch):
    # Arrange: the imported pyrs is under source_root, but is not source_root/pyrs
    source_root = Path(pyrs.__file__).resolve().parents[2]
    calls = []
    monkeypatch.setattr(worker, "reduce_hidra_workflow", lambda *args, **kwargs: calls.append(args))
    file_name = tmp_path / "file"
    file_name.touch()
    arguments = ["--source-root", str(source_root), "--run", str(file_name), "--calibration", str(file_name)]

    # Act
    result = CliRunner().invoke(worker.main, [*arguments, "--output-dir", str(tmp_path)])

    # Assert
    assert result.exit_code == 1
    assert "not the pyrs of" in result.output
    assert not calls
