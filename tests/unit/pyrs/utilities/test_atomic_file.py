"""Unit tests for pyrs.utilities.atomic_file: a file is only ever seen complete (#1163 review)"""

import os

import pytest

from pyrs.utilities import atomic_file
from pyrs.utilities.atomic_file import keep_permissions, partial_name, replace_file, write_and_replace


def _write(text):
    def write(temporary):
        with open(temporary, "w") as handle:
            handle.write(text)

    return write


def test_write_replaces_the_target(tmp_path):
    # Arrange
    target = tmp_path / "run.h5"
    target.write_text("old")

    # Act
    write_and_replace(str(target), temporary=partial_name(str(target)), write=_write("new"))

    # Assert
    assert target.read_text() == "new" and os.listdir(tmp_path) == ["run.h5"]


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_failed_write_keeps_the_target(tmp_path, error):
    # Arrange
    target = tmp_path / "run.h5"
    target.write_text("old")

    def fails(temporary):
        _write("half")(temporary)
        raise error("failed")

    # Act
    with pytest.raises(error):
        write_and_replace(str(target), temporary=partial_name(str(target)), write=fails)

    # Assert
    assert target.read_text() == "old" and os.listdir(tmp_path) == ["run.h5"]


def test_target_is_complete_on_disk_before_the_rename(tmp_path, monkeypatch):
    """Without the flush, a power loss could leave the new name on an empty file"""
    # Arrange
    target, events = tmp_path / "run.h5", []
    replace = os.replace
    monkeypatch.setattr(atomic_file, "_flush_to_disk", lambda path: events.append(os.path.basename(path)))
    monkeypatch.setattr(os, "replace", lambda *names: events.append("rename") or replace(*names))

    # Act
    write_and_replace(str(target), temporary=partial_name(str(target)), write=_write("new"))

    # Assert
    assert events == ["run.partial.h5", "rename", tmp_path.name]


def test_failed_cleanup_keeps_the_write_error(tmp_path, monkeypatch):
    # Arrange
    def fails(temporary):
        _write("half")(temporary)
        raise ValueError("write failed")

    def cannot_remove(path):
        raise OSError("remove failed")

    monkeypatch.setattr(os, "remove", cannot_remove)

    # Act / Assert
    with pytest.raises(ValueError, match="write failed"):
        write_and_replace(str(tmp_path / "run.h5"), temporary=str(tmp_path / "run.partial.h5"), write=fails)


def test_temporary_in_another_folder_raises(tmp_path):
    """A rename is atomic only within one file system"""
    # Act / Assert
    with pytest.raises(ValueError, match="must be in the folder of"):
        write_and_replace(str(tmp_path / "run.h5"), temporary=str(tmp_path / "other" / "run.h5"), write=_write(""))


def test_keep_permissions_of_the_target(tmp_path):
    # Arrange
    target, temporary = tmp_path / "run.h5", tmp_path / "run.partial.h5"
    target.touch()
    target.chmod(0o664)
    temporary.touch()
    temporary.chmod(0o600)

    # Act
    keep_permissions(str(temporary), str(target))

    # Assert
    assert temporary.stat().st_mode & 0o777 == 0o664


def test_replace_file_through_a_symbolic_link(tmp_path):
    """The file a link points to is replaced, and the link stays a link"""
    # Arrange
    target, link = tmp_path / "run.h5", tmp_path / "latest.h5"
    target.write_text("old")
    link.symlink_to(target)

    # Act
    replace_file(link, _write("new"))

    # Assert
    assert link.is_symlink() and target.read_text() == "new"


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write everything")
def test_replace_file_refuses_a_read_only_file(tmp_path):
    """A rename needs no permission on the file itself, so a protected file is refused explicitly"""
    # Arrange
    target = tmp_path / "run.h5"
    target.write_text("protected")
    target.chmod(0o444)

    # Act / Assert
    with pytest.raises(RuntimeError, match="exists but is not writable"):
        replace_file(target, _write("new"))
    assert target.read_text() == "protected"


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write everything")
def test_replace_file_in_a_read_only_folder_raises(tmp_path):
    # Arrange
    target = tmp_path / "run.h5"
    target.write_text("old")
    tmp_path.chmod(0o555)

    # Act / Assert
    try:
        with pytest.raises(RuntimeError, match="its folder .* is not writable"):
            replace_file(target, _write("new"))
    finally:
        tmp_path.chmod(0o755)


def test_replace_file_during_another_save(tmp_path):
    """Two saves of one file do not touch each other's temporary file: the one that finishes last is kept"""
    # Arrange
    target = tmp_path / "run.h5"

    def write_while_another_save_runs(temporary):
        _write("first")(temporary)
        replace_file(target, _write("second"))

    # Act
    replace_file(target, write_while_another_save_runs)

    # Assert
    assert target.read_text() == "first" and os.listdir(tmp_path) == ["run.h5"]


def test_replace_file_keeps_the_permissions(tmp_path):
    """A group-writable file stays so for the rest of the group, whoever saves it"""
    # Arrange
    target = tmp_path / "run.h5"
    target.touch()
    target.chmod(0o664)

    def write_private(temporary):
        _write("new")(temporary)
        os.chmod(temporary, 0o600)

    # Act
    replace_file(target, write_private)

    # Assert
    assert target.read_text() == "new" and target.stat().st_mode & 0o777 == 0o664
