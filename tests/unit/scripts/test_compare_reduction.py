"""Tests of the comparison logic of ``tests/scripts/compare_reduction.py`` (#1178), on synthetic contents."""

import csv
from typing import Dict

import h5py
import numpy as np
import pytest

from tests.scripts import compare_reduction as tool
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
    assert log.status is Status.IDENTICAL
    assert "2 common sub-runs" in log.note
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
