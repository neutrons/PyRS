"""Unit tests for pyrs.projectfile.atomic_save: a project file is only ever seen complete (#1163 review)"""

import os

import numpy as np
import pytest

from pyrs.projectfile import HidraProjectFile, HidraProjectFileMode, save_project_file  # type: ignore


def _write_sub_runs(project):
    project.append_experiment_log("sub-runs", np.array([1, 2]))


def _write_information(project):
    project.write_information({"note": "updated"})


@pytest.fixture
def existing(tmp_path):
    path = tmp_path / "run.h5"
    save_project_file(path, _write_sub_runs, update_from=None)
    return path


def _content(path):
    with HidraProjectFile(path, HidraProjectFileMode.READONLY) as project:
        return list(project.read_sub_runs()), project._project_h5.attrs.get("note")


def test_update_in_place_keeps_the_rest(existing):
    # Act
    save_project_file(existing, _write_information, update_from=existing)

    # Assert
    assert _content(existing) == ([1, 2], "updated")


def test_update_into_a_copy_leaves_the_source(existing, tmp_path):
    # Arrange
    source = existing.read_bytes()

    # Act
    save_project_file(tmp_path / "copy.h5", _write_information, update_from=existing)

    # Assert
    assert _content(tmp_path / "copy.h5") == ([1, 2], "updated")
    assert existing.read_bytes() == source


@pytest.mark.parametrize("update", [False, True], ids=["new", "update"])
def test_failed_save_keeps_the_file(existing, update):
    # Arrange
    content = existing.read_bytes()

    def fails(project):
        _write_information(project)
        raise KeyboardInterrupt

    # Act
    with pytest.raises(KeyboardInterrupt):
        save_project_file(existing, fails, update_from=existing if update else None)

    # Assert
    assert existing.read_bytes() == content and os.listdir(existing.parent) == ["run.h5"]


def test_failed_close_keeps_the_write_error(tmp_path, monkeypatch):
    # Arrange
    close = HidraProjectFile.close

    def close_fails(self):
        was_open = self._project_h5 is not None
        close(self)
        if was_open:
            raise OSError("close failed")

    def fails(project):
        raise ValueError("write failed")

    monkeypatch.setattr(HidraProjectFile, "close", close_fails)

    # Act / Assert
    with pytest.raises(ValueError, match="write failed"):
        save_project_file(tmp_path / "run.h5", fails, update_from=None)


def test_save_from_a_leftover_partial_file_keeps_it(existing, tmp_path):
    """A file a killed save left is saved under its real name: the source is not the save's own temporary file"""
    # Arrange
    leftover = tmp_path / "other.partial.h5"
    existing.rename(leftover)

    # Act
    save_project_file(tmp_path / "other.h5", _write_information, update_from=leftover)

    # Assert
    assert _content(leftover) == ([1, 2], None)
    assert _content(tmp_path / "other.h5") == ([1, 2], "updated")
