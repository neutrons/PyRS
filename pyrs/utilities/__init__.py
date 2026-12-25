"""
Utilities shared across PyRS.

``load_ui`` needs Qt and the ``file_util`` helpers need Mantid, so both load on first use. Importing a light
submodule (``from pyrs.utilities import checkdatatypes``) then starts neither Qt nor Mantid.
"""

import importlib
import os
from typing import Any

#: the public names of ``file_util``, served from here on first use (a test keeps this list equal to its ``__all__``)
FILE_UTIL_NAMES = (
    "get_ipts_dir",
    "get_default_output_dir",
    "get_input_project_file",
    "get_nexus_file",
    "parse_eta_mask_angle",
)

__all__ = ["load_ui", *FILE_UTIL_NAMES]


def load_ui(ui_filename: str, baseinstance: Any) -> Any:
    """
    Load a Qt Designer file from ``pyrs/interface/designer`` into ``baseinstance``.

    Args:
        ui_filename: The ``.ui`` file. Only its base name is used.
        baseinstance: The widget the file is loaded into.

    Returns:
        ``baseinstance``, with the widgets of the file.
    """
    from qtpy.uic import loadUi

    from pyrs.interface import designer

    filename = os.path.join(os.path.dirname(designer.__file__), os.path.split(ui_filename)[-1])
    return loadUi(filename, baseinstance=baseinstance)


def __getattr__(name: str) -> Any:
    """Serve the ``file_util`` helpers on first use (PEP 562). Other names fall through to the submodules."""
    if name in FILE_UTIL_NAMES:
        return getattr(importlib.import_module(".file_util", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
