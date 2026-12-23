"""
End-to-end tests of ``tests/scripts/compare_reduction.py`` (#1178): the real command, worker processes, git
export, h5 files and CSVs, with each side's ``pyrs`` replaced by a tiny fake one whose reduction is known.
"""

import csv
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Dict, List

import pytest
from click.testing import CliRunner, Result

from tests.scripts import compare_reduction as tool

pytestmark = pytest.mark.integration

MAIN = "reduced diffraction data/main"
OUTPUTS = ("comparison.csv", "largest.csv", "inputs.json")

REDUCE = """
from pathlib import Path

import h5py
import numpy as np


def reduce_hidra_workflow(nexus, output_dir, progressbar, *, calibration, mask, vanadium_file, project_file_name):
    with h5py.File(Path(output_dir) / project_file_name, "w") as handle:
        handle["raw data/logs/sub-runs"] = [1, 2]
        handle["raw data/logs/sx"] = [0.0, 1.0]
        handle["reduced diffraction data/2theta"] = np.array([[80.0, 81.0], [82.0, 83.0]])
        handle["reduced diffraction data/main"] = np.array([[10.0, 20.0], [30.0, {last}]])
"""


def _fake_tree(root: Path, body: str) -> Path:
    """A source tree whose ``pyrs`` holds only what the worker imports."""
    package = root / "pyrs" / "interface" / "manual_reduction"
    package.mkdir(parents=True)
    for folder in (root / "pyrs", root / "pyrs" / "interface", package):
        (folder / "__init__.py").write_text("")
    (package / "pyrs_api.py").write_text(body)
    return root


@pytest.fixture
def inputs(tmp_path) -> Dict[str, Path]:
    """The run, calibration, mask and vanadium files; the fake reductions do not read them."""
    files = {
        name: tmp_path / file_name
        for name, file_name in (
            ("run", "HB2B_1.nxs.h5"),
            ("calibration", "calibration.json"),
            ("mask", "mask.xml"),
            ("vanadium", "vanadium.h5"),
        )
    }
    for name, path in files.items():
        path.write_text(name)
    return files


def _invoke(files: Dict[str, Path], work_dir: Path, sides: List[str]) -> Result:
    arguments = ["--run", str(files["run"]), "--calibration", str(files["calibration"]), "--work-dir", str(work_dir)]
    for option in ("mask", "vanadium"):
        if option in files:
            arguments += [f"--{option}", str(files[option])]
    return CliRunner().invoke(tool.main, [*arguments, *sides])


def _trees(old: Path, new: Path) -> List[str]:
    return ["--old-source", str(old), "--new-source", str(new)]


def _expected_file(path: Path) -> Dict[str, str]:
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _read_csv(file_name: Path) -> List[Dict[str, str]]:
    with open(file_name, newline="") as handle:
        return list(csv.DictReader(handle))


def test_main_known_difference_reported(tmp_path, inputs):
    # Arrange
    old = _fake_tree(tmp_path / "old_tree", REDUCE.format(last=40.0))
    new = _fake_tree(tmp_path / "new_tree", REDUCE.format(last=40.5))
    run_dir = tmp_path / "work" / "HB2B_1"

    # Act
    result = _invoke(inputs, tmp_path / "work", _trees(old, new))

    # Assert
    assert result.exit_code == 0, result.output
    assert f"largest |difference| 0.5 (40.0 -> 40.5) at {MAIN}, sub-run 2, index 1, 2theta 83.0" in result.output
    table = _read_csv(run_dir / "HB2B_1_comparison.csv")
    assert {(row["name"], row["sub_run"]) for row in table if row["status"] == "identical"} >= {(MAIN, "1")}
    (largest,) = _read_csv(run_dir / "HB2B_1_largest.csv")
    assert [row for row in table if row["status"] != "identical"] == [largest]
    assert (largest["category"], largest["name"], largest["status"]) == ("intensity", MAIN, "differs")
    assert (largest["sub_run"], largest["index"], largest["two_theta"]) == ("2", "1", "83.0")
    assert (largest["n_different"], largest["max_abs_diff"]) == ("1", "0.5")
    assert json.loads((run_dir / "HB2B_1_inputs.json").read_text()) == {
        "run": str(inputs["run"].resolve()),
        "calibration": _expected_file(inputs["calibration"]),
        "mask": _expected_file(inputs["mask"]),
        "vanadium": _expected_file(inputs["vanadium"]),
        "old": {"source_tree": str(old.resolve())},
        "new": {"source_tree": str(new.resolve())},
    }


def test_main_git_refs_records_commits(tmp_path, inputs, monkeypatch):
    # Arrange: a repository of its own, so that the export does not depend on this checkout's refs
    repository = _fake_tree(tmp_path / "repository", REDUCE.format(last=40.0))
    git = ["git", "-C", str(repository), "-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    git += ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    commits = []
    subprocess.run([*git, "init", "--quiet"], check=True)
    for branch, last in (("two", 40.0), ("next", 40.5)):
        (repository / "pyrs/interface/manual_reduction/pyrs_api.py").write_text(REDUCE.format(last=last))
        subprocess.run([*git, "add", "."], check=True)
        subprocess.run([*git, "commit", "--quiet", "-m", branch], check=True)
        subprocess.run([*git, "branch", f"side-{branch}"], check=True)
        head = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
        commits.append(head.stdout.strip())
    monkeypatch.setattr(tool, "REPOSITORY", repository)
    del inputs["mask"], inputs["vanadium"]

    # Act
    result = _invoke(inputs, tmp_path / "work", ["--old-ref", "side-two", "--new-ref", "side-next"])

    # Assert
    assert result.exit_code == 0, result.output
    record = json.loads((tmp_path / "work" / "HB2B_1" / "HB2B_1_inputs.json").read_text())
    assert record["old"] == {"ref": "side-two", "commit": commits[0]}
    assert record["new"] == {"ref": "side-next", "commit": commits[1]}
    assert record["mask"] is None and record["vanadium"] is None
    (largest,) = _read_csv(tmp_path / "work" / "HB2B_1" / "HB2B_1_largest.csv")
    assert largest["max_abs_diff"] == "0.5"


@pytest.mark.parametrize(
    "body",
    [
        "def reduce_hidra_workflow(*args, **kwargs):\n    raise RuntimeError('fake failure')\n",
        "def reduce_hidra_workflow(*args, **kwargs):\n    pass\n",
    ],
    ids=["raises", "writes_nothing"],
)
def test_main_failed_reduction_stale_output_raises(tmp_path, inputs, body):
    # Arrange: an earlier run left every output, including the failing side's reduced file
    old = _fake_tree(tmp_path / "old_tree", REDUCE.format(last=40.0))
    new = _fake_tree(tmp_path / "new_tree", body)
    run_dir = tmp_path / "work" / "HB2B_1"
    stale = [run_dir / "new" / "reduced.h5", *(run_dir / f"HB2B_1_{name}" for name in OUTPUTS)]
    stale[0].parent.mkdir(parents=True)
    for path in stale:
        path.write_text("stale")

    # Act
    result = _invoke(inputs, tmp_path / "work", _trees(old, new))

    # Assert
    assert isinstance(result.exception, RuntimeError), result.output
    assert f"reduction with {new.resolve()} failed" in str(result.exception)
    assert not any(path.exists() for path in stale)


def test_main_worker_imports_other_pyrs_raises(tmp_path, inputs, capfd):
    # Arrange: the old tree has no pyrs, so its worker imports the installed one
    old = tmp_path / "empty_tree"
    old.mkdir()
    new = _fake_tree(tmp_path / "new_tree", REDUCE.format(last=40.0))

    # Act
    result = _invoke(inputs, tmp_path / "work", _trees(old, new))

    # Assert
    assert isinstance(result.exception, RuntimeError), result.output
    assert f"not the pyrs of {old.resolve()}" in capfd.readouterr().err
    assert not (tmp_path / "work" / "HB2B_1" / "old" / "reduced.h5").exists()
    assert not list((tmp_path / "work").rglob("*.csv"))


def test_main_work_dir_under_hfir_raises(tmp_path, inputs, monkeypatch):
    # Arrange
    old = _fake_tree(tmp_path / "old_tree", REDUCE.format(last=40.0))
    work_dir = Path("/HFIR/HB2B/pyrs-test-1178-never-created")

    def reached(*args, **kwargs):
        raise AssertionError("the guard let a reduction start under /HFIR")

    monkeypatch.setattr(tool, "reduce_side", reached)  # a broken guard must not write into the archive

    # Act
    result = _invoke(inputs, work_dir, _trees(old, old))

    # Assert
    assert result.exit_code == 2, result.output
    assert "/HFIR is read-only" in result.output
    assert not work_dir.exists()
