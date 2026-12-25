"""
PyRS's Qt windows.

qtpy is imported first, so it picks the Qt binding. matplotlib's Qt backend then follows that binding, which matters
where an environment holds more than one (PyQt6 and PySide6). ``pyrs.utilities`` no longer imports qtpy for this.
"""

import qtpy  # noqa: F401
