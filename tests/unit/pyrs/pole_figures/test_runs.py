"""Reading reduced runs: run numbers, file checks, live and invalid sub-runs, and the logged gauge position."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from pyrs.pole_figures.core import run_file
from pyrs.pole_figures.core.runs import RunData, read_run, run_number
from tests.util.pole_figures_helpers import replace_dataset, write_reduced_run

from pyrs.dataobjects.constants import HidraConstants


# ---------------------------------------------------------------- run numbers and file checks
@pytest.mark.parametrize(("name", "want"), [("x/HB2B_6494.h5", "6494"), ("other_file.h5", "other_file")])
def test_run_number(name: str, want: str) -> None:
    # Arrange
    path = name

    # Act
    run = run_number(path)

    # Assert
    assert run == want


def test_read_run_file_without_reduced_data_raises(tmp_path: Path) -> None:
    # Arrange
    f = tmp_path / "HB2B_1.h5"
    with h5py.File(f, "w") as h:
        h["something"] = [1, 2]

    # Act / Assert
    with pytest.raises(ValueError, match=r"HB2B_1.h5 cannot be read as a reduced HB-2B \(pyRS\) file"):
        read_run(f)


def test_read_run_not_hdf5_raises(tmp_path: Path) -> None:
    # Arrange
    f = tmp_path / "bad.h5"
    f.write_text("not hdf5")

    # Act / Assert
    with pytest.raises(ValueError, match=r"bad.h5 cannot be read as a reduced HB-2B \(pyRS\) file"):
        read_run(f)


UNREADABLE_31 = r"HB2B_31.h5 cannot be read as a reduced HB-2B \(pyRS\) file"


def _group_in_place_of(path: Path, name: str) -> None:
    """Put an HDF5 group where the dataset ``name`` is, or would be (a malformed file)."""
    with h5py.File(path, "a") as h:
        if name in h:
            del h[name]
        h.create_group(name)


@pytest.mark.parametrize(("name", "kind", "match"), [
    ("instrument/monochromator setting/wave length", "empty", "HB2B_31.h5: .*holds no value"),
    ("instrument/monochromator setting/wave length", "group", UNREADABLE_31),
    ("raw data/logs/chi", "group", UNREADABLE_31),
    ("raw data/logs/chi", "text", "HB2B_31.h5: log chi does not hold numbers"),
    ("raw data/logs/vx", "group", UNREADABLE_31),
    ("raw data/logs/run_title", "group", UNREADABLE_31),
    ("reduced diffraction data/main", "group", UNREADABLE_31),
])  # fmt: skip
def test_read_run_malformed_dataset_raises(tmp_path: Path, name: str, kind: str, match: str) -> None:
    """A truncated or hand-edited file raises ValueError naming the file, never IndexError or TypeError."""
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_31.h5", position=(1.0, 2.0, 3.0))
    if kind == "group":
        _group_in_place_of(path, name)
    else:
        replace_dataset(path, name, np.array([], float) if kind == "empty" else np.array([b"a"] * 6))

    # Act / Assert
    with pytest.raises(ValueError, match=match):
        read_run(path)


def test_read_run_nan_wavelength_raises(tmp_path: Path) -> None:
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_4.h5")
    replace_dataset(path, "instrument/monochromator setting/wave length", np.array([np.nan]))

    # Act / Assert
    with pytest.raises(ValueError, match="not a valid HB-2B wavelength"):
        read_run(path)


def test_read_run_without_two_theta_raises(tmp_path: Path) -> None:
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_5.h5")
    with h5py.File(path, "a") as h:
        del h["reduced diffraction data/2theta"]

    # Act / Assert
    with pytest.raises(ValueError, match=r"HB2B_5.h5 cannot be read as a reduced HB-2B \(pyRS\) file"):
        read_run(path)


@pytest.mark.parametrize(
    ("name", "values"),
    [("raw data/logs/chi", np.zeros(5)), ("raw data/logs/sub-run duration", np.full(7, 30.0)),
     ("raw data/logs/vy", np.zeros(4))],
)  # fmt: skip
def test_read_run_log_length_differs_raises(tmp_path: Path, name: str, values: np.ndarray) -> None:
    """Six sub-runs: any log with another length is refused, as PyRS's SampleLogs refuses it, naming the file."""
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_7.h5", position=(10.0, 5.0, 1.0))
    replace_dataset(path, name, values)

    # Act / Assert
    with pytest.raises(ValueError, match=r"HB2B_7.h5 cannot be read as a reduced HB-2B \(pyRS\) file"):
        read_run(path)


def test_read_run_spectra_length_differs_raises(tmp_path: Path) -> None:
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_7.h5")
    replace_dataset(path, "reduced diffraction data/main", np.ones((5, 200)))

    # Act / Assert
    with pytest.raises(ValueError, match="HB2B_7.h5: the logs and spectra must have one value per sub-run"):
        read_run(path)


def test_read_run_unsorted_subruns_raises(tmp_path: Path) -> None:
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_7.h5")
    replace_dataset(path, "raw data/logs/sub-runs", np.array([1.0, 3.0, 2.0, 4.0, 5.0, 6.0]))

    # Act / Assert
    with pytest.raises(ValueError, match=r"HB2B_7.h5 cannot be read as a reduced HB-2B \(pyRS\) file"):
        read_run(path)


def test_read_run_spectra_width_differs_raises(tmp_path: Path) -> None:
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_8.h5")
    replace_dataset(path, "reduced diffraction data/2theta", np.linspace(80.0, 100.0, 150)[None])

    # Act / Assert
    with pytest.raises(ValueError, match="HB2B_8.h5: the reduced spectra must be"):
        read_run(path)


def test_read_run_no_subruns_raises(tmp_path: Path) -> None:
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_9.h5")
    with h5py.File(path, "a") as h:
        for name in list(h["raw data/logs"]):
            values = h["raw data/logs"][name][()]
            del h["raw data/logs"][name]
            h["raw data/logs"][name] = values[:0]
    replace_dataset(path, "reduced diffraction data/main", np.ones((0, 200)))

    # Act / Assert
    with pytest.raises(ValueError, match="HB2B_9.h5 has no sub-runs"):
        read_run(path)


@pytest.mark.parametrize(
    ("stored", "want"),
    [(np.array([b"Pole figure (222)"] * 6), "Pole figure (222)"),
     (np.array(["text title"] * 6, dtype=h5py.string_dtype()), "text title")],
)  # fmt: skip
def test_read_run_title_is_decoded(tmp_path: Path, stored: np.ndarray, want: str) -> None:
    """Bytes are UTF-8. Variable-length strings are read as they are."""
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_10.h5")
    with h5py.File(path, "a") as h:
        h["raw data/logs/run_title"] = stored

    # Act
    title = read_run(path).title

    # Assert
    assert title == want


def test_read_run_text_log_not_utf8_raises(tmp_path: Path) -> None:
    """A text log that is not UTF-8 is refused, as PyRS refuses it."""
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_10.h5")
    with h5py.File(path, "a") as h:
        h["raw data/logs/run_title"] = np.array([b"bad \xff byte"] * 6)

    # Act / Assert
    with pytest.raises(ValueError, match=r"HB2B_10.h5 cannot be read as a reduced HB-2B \(pyRS\) file"):
        read_run(path)


def test_hdf5_paths_match_pyrs_hidra_constants() -> None:
    """The file paths and log names are HidraConstants' strings."""
    # Arrange
    hc = HidraConstants

    # Act
    expected = (f"{hc.RAW_DATA}/{hc.SAMPLE_LOGS}", f"{hc.REDUCED_DATA}/{hc.REDUCED_MAIN}",
                f"{hc.REDUCED_DATA}/{hc.TWO_THETA}", f"{hc.INSTRUMENT}/{hc.MONO}/{hc.WAVELENGTH}",
                hc.SUB_RUN_DURATION, hc.SUB_RUNS, tuple(hc.SAMPLE_COORDINATE_NAMES), hc.CHI, hc.PHI, hc.OMEGA,
                hc.ARM_TWO_THETA, hc.INCIDENT_SLIT_X_GAP, hc.INCIDENT_SLIT_Y_GAP)  # fmt: skip

    # Assert
    assert (run_file.LOGS_PATH, run_file.REDUCED_MAIN_PATH, run_file.REDUCED_2THETA_PATH, run_file.WAVELENGTH_PATH,
            run_file.DURATION_LOG, run_file.SUB_RUNS_LOG, tuple(run_file.POSITION_KEYS), run_file.CHI_LOG,
            run_file.PHI_LOG, run_file.OMEGA_LOG, run_file.ARM_TWO_THETA_LOG, run_file.SLIT_X_LOG,
            run_file.SLIT_Y_LOG) == expected  # fmt: skip


def test_read_run_notes_omega_motion(tmp_path: Path) -> None:
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_6.h5")
    replace_dataset(path, "raw data/logs/omega", np.array([45.0, 45.0, 45.0, 45.0, 45.0, 45.5]))

    # Act
    notes = read_run(path).notes

    # Assert
    assert any("omega moved by 0.500" in n for n in notes)


def test_read_run_arm_note_claims_no_median(tmp_path: Path) -> None:
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_6.h5")
    replace_dataset(path, "raw data/logs/2theta", np.array([90.0, 90.0, 90.0, 90.0, 90.0, 90.5]))

    # Act
    notes = read_run(path).notes

    # Assert
    assert notes == ["the arm 2theta moved by 0.500 deg during the run"]


# ---------------------------------------------------------------- 2theta axis per sub-run
def _per_subrun_axes(path: Path, *, shift: float, row: int = -1) -> np.ndarray:
    """Write one 2theta row per sub-run (helper bins are 20/199 deg) with one row shifted by shift."""
    with h5py.File(path, "r") as h:
        n = h["raw data/logs/chi"].size
        x = np.tile(h["reduced diffraction data/2theta"][0], (n, 1))
    x[row] += shift
    replace_dataset(path, "reduced diffraction data/2theta", x)
    return x


@pytest.mark.parametrize("shift", [0.0, 0.005, 0.01])
def test_read_run_rows_within_tolerance_read(tmp_path: Path, shift: float) -> None:
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_7.h5")
    x = _per_subrun_axes(path, shift=shift)

    # Act
    run = read_run(path)

    # Assert
    np.testing.assert_array_equal(run.x, x[0])


def test_read_run_rows_beyond_tolerance_raise(tmp_path: Path) -> None:
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_7.h5")
    _per_subrun_axes(path, shift=0.05)

    # Act / Assert
    with pytest.raises(ValueError, match=r"HB2B_7.h5: the 2theta axes .* differ by up to 0.0500 deg"):
        read_run(path)


def test_read_run_skipped_subrun_row_not_checked(tmp_path: Path) -> None:
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_8.h5", short_tail=True)
    _per_subrun_axes(path, shift=1.0)

    # Act
    run = read_run(path)

    # Assert
    assert run.short_skipped == 1


def test_read_run_two_theta_row_count_raises(tmp_path: Path) -> None:
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_9.h5")
    with h5py.File(path, "r") as h:
        x = np.tile(h["reduced diffraction data/2theta"][0], (3, 1))
    replace_dataset(path, "reduced diffraction data/2theta", x)

    # Act / Assert
    with pytest.raises(ValueError, match=r"2theta must have one row or one per sub-run \(6\), got 3"):
        read_run(path)


# ---------------------------------------------------------------- live and invalid sub-runs
@pytest.fixture
def run_with_odd_durations(tmp_path: Path) -> RunData:
    """A long real count (1200 s), a NaN duration and the placeholder of a last, still counting sub-run."""
    path = write_reduced_run(tmp_path / "HB2B_3.h5", n=6)
    replace_dataset(path, "raw data/logs/sub-run duration", np.array([30.0, 1200.0, 30.0, np.nan, 30.0, 99999.0]))
    return read_run(path)


def test_read_run_skips_last_live_subrun(run_with_odd_durations: RunData) -> None:
    # Arrange
    run = run_with_odd_durations

    # Act
    skipped, live = run.live_skipped, run.live

    # Assert
    assert (skipped, live) == (1, True)


def test_read_run_keeps_long_count(run_with_odd_durations: RunData) -> None:
    # Arrange
    run = run_with_odd_durations

    # Act
    count_s = run.count_s

    # Assert
    assert 1200.0 in count_s


def test_read_run_skips_invalid_subrun(run_with_odd_durations: RunData) -> None:
    # Arrange
    run = run_with_odd_durations

    # Act
    text = run.describe()

    # Assert
    assert run.invalid_skipped == 1
    assert "non-finite" in text


# ---------------------------------------------------------------- logged gauge position
def test_logged_position_is_read(tmp_path: Path) -> None:
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_1.h5", position=(29.4, 19.75, 1.65))

    # Act
    run = read_run(path)

    # Assert
    assert run.logged_position is not None
    assert np.allclose(run.logged_position, [29.4, 19.75, 1.65])


def test_steady_position_has_no_spread(tmp_path: Path) -> None:
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_1.h5", position=(29.4, 19.75, 1.65))

    # Act
    run = read_run(path)

    # Assert
    assert run.position_spread == 0.0


def test_nan_position_means_not_logged(tmp_path: Path) -> None:
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_2.h5", position=None)

    # Act
    run = read_run(path)

    # Assert
    assert run.logged_position is None
    assert run.position_spread == 0.0


def test_position_spread_of_moving_run(tmp_path: Path) -> None:
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_3.h5", position=(10.0, 5.0, 1.0), moving=0.5)

    # Act
    run = read_run(path)

    # Assert
    assert run.logged_position is not None
    assert abs(run.position_spread - 0.5) < 1e-9


@pytest.fixture
def run_with_skipped_tail(tmp_path: Path) -> RunData:
    return read_run(write_reduced_run(tmp_path / "HB2B_4.h5", position=(10.0, 5.0, 1.0), short_tail=True))


def test_skipped_tail_subrun_is_left_out(run_with_skipped_tail: RunData) -> None:
    # Arrange
    run = run_with_skipped_tail

    # Act
    skipped = run.short_skipped

    # Assert
    assert skipped == 1


def test_skipped_tail_subrun_does_not_count_as_motion(run_with_skipped_tail: RunData) -> None:
    # Arrange
    run = run_with_skipped_tail

    # Act
    spread, position = run.position_spread, run.logged_position

    # Assert
    assert spread == 0.0
    assert position is not None and np.allclose(position, [10.0, 5.0, 1.0])


def test_missing_vz_log_says_why(tmp_path: Path) -> None:
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_5.h5", position=(10.0, 5.0, 1.0), keys=("vx", "vy"))

    # Act
    run = read_run(path)

    # Assert
    assert run.logged_position is None
    assert run.position_note == "vz not logged"


@pytest.fixture
def run_with_nan_subruns(tmp_path: Path) -> RunData:
    return read_run(write_reduced_run(tmp_path / "HB2B_6.h5", position=(10.0, 5.0, 1.0), nan_subruns=2))


def test_nan_subruns_keep_the_position(run_with_nan_subruns: RunData) -> None:
    # Arrange
    run = run_with_nan_subruns

    # Act
    position = run.logged_position

    # Assert
    assert position is not None and np.allclose(position, [10.0, 5.0, 1.0])


def test_nan_subruns_say_why(run_with_nan_subruns: RunData) -> None:
    # Arrange
    run = run_with_nan_subruns

    # Act
    note = run.position_note

    # Assert
    assert note == "2 of 6 sub-runs have no full vx, vy, vz"


@pytest.mark.parametrize("position", [(10.0, 5.0, 1.0), None], ids=["fully_logged", "not_logged"])
def test_position_note_empty_when_complete(tmp_path: Path, position: tuple[float, float, float] | None) -> None:
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_7.h5", position=position)

    # Act
    note = read_run(path).position_note

    # Assert
    assert note == ""


# ---------------------------------------------------------------- bins not finite in a sub-run
def test_read_run_notes_dropped_bins(tmp_path: Path) -> None:
    # Arrange
    path = write_reduced_run(tmp_path / "HB2B_10.h5")
    with h5py.File(path, "r") as h:
        y = h["reduced diffraction data/main"][()]
    y[2, [5, 6, 7]] = np.nan
    replace_dataset(path, "reduced diffraction data/main", y)

    # Act
    run = read_run(path)

    # Assert
    assert run.notes == ["3 of 200 2theta bins left out of every sub-run: not finite in at least one sub-run used"]
    assert run.x.size == 197
