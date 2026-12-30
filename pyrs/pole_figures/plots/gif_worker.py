"""
Worker-process side of the parallel beam-path GIF frames.

Workflow, driven by ``beam_gif`` through ``core.parallel.run_chunks``:

1. ``init`` runs once in each worker process and builds the GIF figure (a ``beam_frame.FrameRenderer``).
2. ``render`` draws each chunk of frames sent to that process and returns the images.

The start-up arguments arrive as bytes, so a new process unpickles them in ``init``, after it has started. They
include the caller's matplotlib settings (``caller_style``). A new process starts with matplotlib's defaults, so
without them the frames drawn in parallel would differ from those drawn in the caller's process whenever the caller
has changed a setting (a line width or a font size, for example).

Example:
    >>> payload = pickle.dumps((mesh, renderer_kw, order, caller_style()))  # as beam_gif builds it
    >>> init(payload)
    >>> frames = render([(0, order[0]), (1, order[1])])
"""

import pickle
from typing import Any

import matplotlib

from ..core.parallel import lower_priority
from .beam_frame import FrameRenderer

__all__ = [
    "caller_style",
    "init",
    "render",
]

#: Settings that choose how matplotlib runs, not how a figure looks. A worker keeps its own.
_NOT_STYLE = frozenset({"backend", "backend_fallback", "interactive"})

_STATE: dict[str, Any] = {}


def caller_style() -> dict[str, Any]:
    """The calling process's matplotlib settings that change how a figure looks, for ``init``."""
    return {k: v for k, v in matplotlib.rcParams.copy().items() if k not in _NOT_STYLE}


def init(payload: bytes) -> None:
    """
    Build this process's figure once, with the caller's matplotlib settings.

    Args:
        payload: Pickled tuple (mesh, ``FrameRenderer`` keyword arguments, frame order, ``caller_style()``). The
            order lists the orientation index of every frame.
    """
    lower_priority()
    mesh, kw, order, style = pickle.loads(payload)
    matplotlib.rcParams.update(style)
    _STATE["renderer"] = FrameRenderer(mesh, **kw)
    _STATE["order"] = order


def render(chunk: list[tuple[int, int]]) -> list[tuple[int, Any]]:
    """
    Draw a chunk of frames with the figure built by ``init``.

    Args:
        chunk: Pairs (frame number k, orientation index).

    Returns:
        Pairs (k, palette GIF image), one per frame of the chunk.
    """
    r, order = _STATE["renderer"], _STATE["order"]
    return [(k, r.frame(k, i, order)) for k, i in chunk]
