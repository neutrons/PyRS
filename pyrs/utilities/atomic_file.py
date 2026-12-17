"""
Write a file so that a reader only ever sees it complete: write a temporary file beside it, then rename it into place.

A failed or interrupted write leaves the file that was there exactly as it was (#1163 review, ekapadi D3).

Example:
    >>> import os, tempfile
    >>> target = os.path.join(tempfile.mkdtemp(), "run.txt")
    >>> def write(temporary):
    ...     with open(temporary, "w") as handle:
    ...         _ = handle.write("complete")
    >>> replace_file(target, write)
    >>> open(target).read()
    'complete'
"""

import os
import uuid
from typing import Callable, Union

from mantid.kernel import Logger

from pyrs.utilities import checkdatatypes

__all__ = ["keep_permissions", "partial_name", "replace_file", "write_and_replace"]


def partial_name(target: str) -> str:
    """The fixed temporary name of a save to `target`, in the same folder: ``run.h5`` -> ``run.partial.h5``.

    For a caller that refuses to save while a file of that name exists; :func:`replace_file` needs no such check.
    """
    stem, extension = os.path.splitext(target)
    return f"{stem}.partial{extension}"


def keep_permissions(temporary: str, target: str) -> None:
    """Give `temporary` the permissions of an existing `target` and, where the user is allowed to, its group."""
    if not os.path.exists(target):
        return
    existing = os.stat(target)
    try:
        os.chown(temporary, -1, existing.st_gid)
    except PermissionError:  # not a member of that group: the file keeps the user's group
        pass
    os.chmod(temporary, existing.st_mode & 0o777)


def replace_file(file_name: Union[str, os.PathLike], write: Callable[[str], None]) -> None:
    """Write a file with `write` and put it at `file_name` in one step, keeping an existing file's permissions.

    Args:
        file_name: The file to create or replace. If it is a symbolic link, the file it points to is replaced.
        write: Writes and closes the file whose path it is given: a new name for every save, as ``run.partial-1a2b3c4d.h5``,
            so a save never writes to or removes the file it copies from or another save's file. A save killed
            part-way leaves that file behind.

    Raises:
        RuntimeError: If `file_name` exists and may not be written (the rename alone would replace it), or its folder
            may not be: the new file is written there first.
        BaseException: Whatever `write` raises; `file_name` is then unchanged.
    """
    target = os.path.realpath(file_name)
    checkdatatypes.check_file_name(target, False, True, is_dir=False, description="File to save")
    folder = os.path.dirname(target)
    if not os.access(folder, os.W_OK | os.X_OK):
        raise RuntimeError(f"cannot save {target}: its folder {folder} is not writable, and a save writes there first")

    def write_with_permissions(temporary: str) -> None:
        write(temporary)
        keep_permissions(temporary, target)

    stem, extension = os.path.splitext(target)
    temporary = f"{stem}.partial-{uuid.uuid4().hex[:8]}{extension}"
    write_and_replace(target, temporary=temporary, write=write_with_permissions)


def write_and_replace(target: str, *, temporary: str, write: Callable[[str], None]) -> None:
    """Write `temporary` with `write`, then rename it over `target` in one step.

    Args:
        target: The file to create or replace.
        temporary: The file to write first, in the folder of `target` (a rename is atomic only within a file system).
        write: Writes, closes and sets the permissions of the file whose path it is given.

    Raises:
        ValueError: If `temporary` is not in the folder of `target`.
        BaseException: Whatever `write` raises, an interrupt included; `target` is then unchanged and `temporary`
            removed.
    """
    folder = os.path.dirname(os.path.abspath(target))
    if os.path.dirname(os.path.abspath(temporary)) != folder:
        raise ValueError(f"the temporary file must be in the folder of {target!r}, got {temporary!r}")
    try:
        write(temporary)
        _flush_to_disk(temporary)  # before the rename, or a power loss could leave the new name on an empty file
        os.replace(temporary, target)
    except BaseException as write_err:
        try:
            if os.path.exists(temporary):
                os.remove(temporary)
        except OSError as remove_err:  # the write's own error is the one to raise
            Logger("atomic_file").error(
                f"{temporary}: left behind by a failed save ({write_err!r}), it could not be removed ({remove_err!r})"
            )
        raise
    try:
        _flush_to_disk(folder)
    except OSError as flush_err:  # some network file systems cannot flush a folder; the file itself is complete
        Logger("atomic_file").debug(f"{folder}: the folder could not be flushed to disk: {flush_err!r}")


def _flush_to_disk(path: str) -> None:
    """``fsync`` a file or folder."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
