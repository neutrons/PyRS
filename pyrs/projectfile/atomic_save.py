"""
Save a project file so that it is only ever seen complete: the one way PyRS writes a ``.h5`` project file.

The file is written beside its target and renamed into place once everything is in it and it is closed
(:mod:`pyrs.utilities.atomic_file`), so a save that fails or is interrupted leaves an existing file as it was.

Example:
    >>> save_project_file("run.h5", lambda project: project.write_peak_parameters(peaks),
    ...                   update_from="run.h5")  # doctest: +SKIP
"""

from os import PathLike
from shutil import copyfile
from typing import Callable, Optional, Union

from mantid.kernel import Logger

from pyrs.utilities.atomic_file import replace_file

from .file_mode import HidraProjectFileMode  # type: ignore
from .file_object import HidraProjectFile

__all__ = ["save_project_file"]


def save_project_file(
    file_name: Union[str, PathLike],
    write: Callable[[HidraProjectFile], None],
    *,
    update_from: Optional[Union[str, PathLike]],
) -> None:
    """Write a project file and put it at `file_name` in one step, replacing an existing one.

    Args:
        file_name: The project file to create or replace.
        write: Writes into the open project file it is given; it need not close it.
        update_from: A project file whose content the new one starts from (it may be `file_name` itself, to update
            it); None starts from an empty project file.

    Raises:
        RuntimeError: If `file_name` may not be written.
        BaseException: Whatever `write` raises, an interrupt included; `file_name` is then unchanged.
    """

    def write_temporary(temporary: str) -> None:
        if update_from is not None:
            copyfile(update_from, temporary)
        mode = HidraProjectFileMode.OVERWRITE if update_from is None else HidraProjectFileMode.READWRITE
        project = HidraProjectFile(temporary, mode)
        try:
            write(project)
        except BaseException:
            try:
                project.close()
            except Exception as close_err:  # the write's own error is the one to raise
                Logger("save_project_file").error(
                    f"{temporary}: the failed save's file could not be closed ({close_err!r})"
                )
            raise
        project.close()

    replace_file(file_name, write_temporary)
