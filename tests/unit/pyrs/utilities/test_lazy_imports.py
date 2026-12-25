"""pyrs.utilities loads Qt and Mantid only when load_ui or a file_util helper is used. pyrs.interface loads qtpy first."""

import json
import subprocess
import sys

import pytest

import pyrs.utilities
from pyrs.utilities import file_util

HEAVY = ("qtpy", "PyQt5", "PyQt6", "PySide6", "mantid")


def heavy_modules_after(statement: str) -> list[str]:
    """Run ``statement`` in a fresh interpreter and list the Qt and Mantid packages it loaded."""
    code = f"import json, sys\n{statement}\nprint(json.dumps(sorted({{m.split('.')[0] for m in sys.modules}} & {set(HEAVY)!r})))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120)
    return list(json.loads(out.stdout.strip().splitlines()[-1]))


@pytest.mark.parametrize(
    "statement",
    [
        "from pyrs.utilities import checkdatatypes",
        "import pyrs.utilities.convertdatatypes",
        "import pyrs.dataobjects.constants",
        "import pyrs.core.polefigurecalculator",
    ],
)
def test_light_imports_load_no_qt_or_mantid(statement: str) -> None:
    # Arrange
    code = statement

    # Act
    heavy = heavy_modules_after(code)

    # Assert
    assert heavy == []


def test_interface_package_loads_qtpy_first() -> None:
    """qtpy picks the Qt binding before any window imports matplotlib's Qt backend, which follows that binding."""
    # Arrange
    code = "import pyrs.interface"

    # Act
    heavy = heavy_modules_after(code)

    # Assert
    assert "qtpy" in heavy and "mantid" not in heavy


def test_file_util_names_match_its_all() -> None:
    # Arrange
    served = pyrs.utilities.FILE_UTIL_NAMES

    # Act
    names = tuple(file_util.__all__)

    # Assert
    assert served == names


def test_file_util_helper_served_from_package() -> None:
    # Arrange
    from pyrs.utilities import get_nexus_file

    # Act
    same = get_nexus_file is file_util.get_nexus_file

    # Assert
    assert same


def test_unknown_name_raises_attribute_error() -> None:
    # Arrange
    name = "no_such_helper"

    # Act / Assert
    with pytest.raises(AttributeError, match="has no attribute 'no_such_helper'"):
        getattr(pyrs.utilities, name)
