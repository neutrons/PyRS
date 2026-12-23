"""Every non-GUI module lists its public API in ``__all__``, and the list holds no stale names."""

import ast
import importlib
import inspect
import pkgutil

import pytest

import pyrs.pole_figures as package

MODULES = sorted(
    m.name
    for m in pkgutil.walk_packages(package.__path__, prefix=f"{package.__name__}.")
    if not m.ispkg and ".gui." not in m.name
)


def public_definitions(module: object) -> set[str]:
    """Names a module defines at its top level (functions, classes, assignments) without a leading underscore."""
    tree = ast.parse(inspect.getsource(module))  # type: ignore[arg-type]
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return {n for n in names if not n.startswith("_")}


@pytest.mark.parametrize("name", MODULES)
def test_all_lists_the_public_definitions(name: str) -> None:
    # Arrange
    module = importlib.import_module(name)

    # Act
    listed = set(getattr(module, "__all__", ()))

    # Assert: every public definition is listed, and every listed name exists (it may be imported, as in PyRS)
    assert public_definitions(module) <= listed
    assert [n for n in listed if not hasattr(module, n)] == []
