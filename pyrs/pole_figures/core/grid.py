"""
The chi/phi grid of a predicted pole figure and the solid-angle weight of each point.

The reference script's grid is chi 0 to below 90 in 10 deg rings, phi 0 to below 360 in 5 deg steps, plus one point
at chi 90. With equal spacing the high-chi rings take coarser phi steps, so the points stay about as far apart on the
sphere as at chi 0.

Example:
    >>> Grid().describe()
    '10 x 5 deg'
    >>> len(Grid().points()[0])
    649
"""

from dataclasses import KW_ONLY, dataclass

import numpy as np

from .types import BoolArray, FloatArray

__all__ = [
    "DEFAULT_GRID",
    "Grid",
    "PHI_DIVISORS",
    "RING_TOL_DEG",
    "solid_angle_weights",
    "weighted_fraction",
]

#: whole-degree phi steps that divide 360, for the equal-spacing grid (motor positions stay round numbers)
PHI_DIVISORS = tuple(d for d in range(1, 361) if 360 % d == 0)
#: a chi within this of a ring (deg) is on that ring, for the solid-angle weights
RING_TOL_DEG = 1e-6


@dataclass(frozen=True)
class Grid:
    """
    chi/phi grid: chi 0 to below 90 in ``chi_step``, phi 0 to below 360 in ``phi_step``, plus one point at chi 90.

    ``equal_spacing`` (off by default, the reference grid): a chi ring is a circle on the sphere whose size goes as
    cos(chi), so the same phi step crowds the points as chi grows. With equal spacing each ring takes the whole-degree
    divisor of 360 nearest to ``phi_step / cos(chi)`` in log ratio (never finer than ``phi_step``), which keeps the
    spacing on the sphere close to the chi 0 spacing. 10 x 5 deg: 454 points instead of 649.

    Attributes:
        chi_step: Step between chi rings (deg, default: 10).
        phi_step: Step along each ring, and on every ring unless equal_spacing (deg, default: 5).
        equal_spacing: Coarser phi steps on the high-chi rings (default: False).

    Raises:
        ValueError: If ``chi_step`` is not above 0 and at most 90 deg, or ``phi_step`` not above 0 and at most 360 deg.

    Example:
        >>> Grid(equal_spacing=True).ring_phi_step(60.0)
        10.0
    """

    chi_step: float = 10.0
    phi_step: float = 5.0
    _: KW_ONLY
    equal_spacing: bool = False

    def __post_init__(self) -> None:
        """Refuse a step that is not finite, not positive, or wider than its range: ValueError."""
        for name, step, top in (("chi_step", self.chi_step, 90.0), ("phi_step", self.phi_step, 360.0)):
            if not (np.isfinite(step) and 0 < step <= top):
                raise ValueError(f"Grid {name} must be above 0 and at most {top:g} deg, got {step!r}")

    def rings(self) -> FloatArray:
        """
        The chi of each ring below 90.

        Returns:
            Ring chi values (deg), from 0 in ``chi_step``.
        """
        return np.arange(0, 90, self.chi_step).astype(float)

    def ring_phi_step(self, chi: float) -> float:
        """
        The phi step on the ring at ``chi``.

        Args:
            chi: Ring chi (deg).

        Returns:
            The phi step (deg): ``phi_step``, or with equal spacing a coarser whole-degree divisor of 360.
        """
        ideal = self.phi_step / max(float(np.cos(np.radians(chi))), 1e-9)
        if not self.equal_spacing or ideal <= self.phi_step * (1 + 1e-9):
            return float(self.phi_step)
        coarser = [d for d in PHI_DIVISORS if d >= self.phi_step]
        if not coarser:
            return float(self.phi_step)
        return float(min(coarser, key=lambda d: abs(np.log(d / ideal))))

    def points(self) -> tuple[FloatArray, FloatArray]:
        """
        Cradle chi and phi of every grid point, in order (ring by ring, phi increasing, chi 90 last).

        Returns:
            Chi and phi (deg).
        """
        chi_parts, phi_parts = [], []
        for c in self.rings():
            phis = np.arange(0, 360, self.ring_phi_step(float(c)))
            chi_parts.append(np.full(len(phis), c))
            phi_parts.append(phis)
        chi = np.r_[np.concatenate(chi_parts), 90.0]
        phi = np.r_[np.concatenate(phi_parts), 0.0]
        return chi.astype(float), phi.astype(float)

    def weights(self, chi: FloatArray) -> FloatArray:
        """
        Solid-angle weight of each grid point (see :func:`solid_angle_weights`).

        Args:
            chi: Chi of each grid point (deg).

        Returns:
            Weights in units of a chi_step x phi_step cell.
        """
        c = np.asarray(chi, float)
        steps = np.array([self.ring_phi_step(float(x)) if x < 90 - 1e-6 else self.phi_step for x in c])
        return solid_angle_weights(c, rings=self.rings(), ring_steps=steps, chi_step=self.chi_step,
                                   phi_step=self.phi_step)  # fmt: skip

    def sphere_fraction(self, chi: FloatArray, mask: BoolArray) -> float:
        """
        Solid-angle-weighted fraction of the grid points where ``mask`` is True.

        Args:
            chi: Chi of each grid point (deg).
            mask: True for each point counted (for example the ignored points), in the order of ``chi``.

        Returns:
            The fraction, from 0 to 1.
        """
        return weighted_fraction(self.weights(chi), mask)

    def describe(self) -> str:
        """
        Short text for captions.

        Returns:
            E.g. '10 x 5 deg', or with equal spacing the range of phi steps from chi 0 to the last ring.
        """
        if not self.equal_spacing:
            return f"{self.chi_step:g} x {self.phi_step:g} deg"
        last = float(self.rings().max())
        return (f"{self.chi_step:g} deg chi, equal spacing (phi {self.phi_step:g} deg at chi 0 to "
                f"{self.ring_phi_step(last):g} deg at chi {last:g})")  # fmt: skip


#: the reference script's grid, 10 x 5 deg (Grid is frozen, so one shared default is safe)
DEFAULT_GRID = Grid()


def solid_angle_weights(chi: FloatArray, *, rings: FloatArray, ring_steps: FloatArray, chi_step: float,
                        phi_step: float) -> FloatArray:  # fmt: skip
    """
    Solid-angle weight of each grid point: its share of its ring's band on the hemisphere.

    A ring's band runs between the midpoints to its neighbor rings, clipped to 0 and 90 deg, so the chi 0 ring holds a
    half band. Its area is 2 pi (sin chi_hi - sin chi_lo), shared by the ring's points. The points at chi 90 share the
    cap above the last ring's band. The weights sum to the hemisphere, 2 pi, for any chi_step.

    Args:
        chi: Chi of each point (deg), each on a ring or at 90.
        rings: Chi of each ring below 90 (deg).
        ring_steps: The phi step of each point's ring (deg). A ring stepped by ``s`` holds ``len(arange(0, 360, s))``
            points.
        chi_step: Ring step (deg), for the unit of the weights.
        phi_step: Phi step (deg), for the unit of the weights.

    Returns:
        Weights in units of a chi_step x phi_step cell (radians squared).

    Raises:
        ValueError: If a chi is not on a ring or at 90.

    Example:
        >>> chi = np.r_[np.repeat([0.0, 45.0], 4), 90.0]
        >>> w = solid_angle_weights(chi, rings=np.array([0.0, 45.0]), ring_steps=np.full(9, 90.0), chi_step=45,
        ...                         phi_step=90)
        >>> round(float(w.sum() * np.radians(45) * np.radians(90)), 6) == round(2 * np.pi, 6)
        True
    """
    c = np.asarray(chi, float)
    centers = np.r_[np.sort(np.asarray(rings, float)), 90.0]
    edges = np.radians(np.clip(np.r_[0.0, (centers[:-1] + centers[1:]) / 2, 90.0], 0.0, 90.0))
    band = 2 * np.pi * np.diff(np.sin(edges))
    k = np.abs(c[:, None] - centers[None, :]).argmin(axis=1)
    off = np.abs(c - centers[k]) > RING_TOL_DEG
    if off.any():
        raise ValueError(f"solid-angle weights need grid chi values, got {c[off][0]:g} deg (rings {centers.tolist()})")
    n_ring = np.array([len(np.arange(0.0, 360.0, s)) for s in np.asarray(ring_steps, float)], float)
    pole = k == len(centers) - 1
    n_ring[pole] = pole.sum()
    return np.asarray(band[k] / n_ring / (np.radians(chi_step) * np.radians(phi_step)), float)


def weighted_fraction(weights: FloatArray, mask: BoolArray) -> float:
    """
    Weighted fraction of the points where ``mask`` is True.

    Args:
        weights: Weight of each point, for example from :func:`solid_angle_weights`.
        mask: True for each point counted.

    Returns:
        sum(weights where mask) / sum(weights).

    Example:
        >>> weighted_fraction(np.array([1.0, 3.0]), np.array([True, False]))
        0.25
    """
    w = np.asarray(weights, float)
    return float((w * np.asarray(mask, bool)).sum() / w.sum())
