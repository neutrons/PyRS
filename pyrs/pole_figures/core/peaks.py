"""
Peak intensity per sub-run: window integration or a pseudo-Voigt fit, ported from the reference script.

``peak_list``, ``find_peak``, ``integrate`` and ``fit_peak`` keep its numerics.

Intensity = net counts in a fixed 2theta window (+- 1.5 FWHM of the summed peak) above a straight background from
both sides, or (option) the area of a pseudo-Voigt plus linear background fit. Rates are per second of count time.
All 2theta values and widths are in degrees.

Typical workflow:

1. List the reflections on the detector with :func:`peak_list`.
2. Find each central peak's center and FWHM on the spectrum summed over sub-runs with :func:`find_peak`.
3. Measure each sub-run with :func:`integrate` (or :func:`fit_peak`) and flag doubtful peaks with
   :func:`peak_quality`. :func:`measure_peaks` does all three for every central peak of a run.

Example:
    >>> peaks = peak_list(x, arm=90.0, candidates=[("111", 70.1), ("200", 82.3)])  # doctest: +SKIP
    >>> center, fwhm = find_peak(x, y.sum(axis=0), peaks[0].two_theta)  # doctest: +SKIP
    >>> net, sigma = integrate(x, y[0], center=center, half_width=WINDOW_FWHM * fwhm)  # doctest: +SKIP
"""

import typing
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import curve_fit

from .runs import RunData
from .types import FloatArray, read_only

from pyrs.core.peak_profile_utility import pseudo_voigt

__all__ = [
    "BACKGROUND_GAP_DEG",
    "BACKGROUND_OUTER_DEG",
    "CENTRAL_HALF_WIDTH_DEG",
    "CENTROID_HALF_WIDTH_DEG",
    "EDGE_MARGIN_DEG",
    "FIND_BACKGROUND_OUTER_DEG",
    "FIT_CENTER_SHIFT_DEG",
    "FIT_FWHM_RANGE",
    "FIT_MARGIN_DEG",
    "FIT_MAX_EVALUATIONS",
    "FIT_MIXING_START",
    "GAP_STEP_FACTOR",
    "MIN_FWHM_BINS",
    "Method",
    "PeakCandidate",
    "PeakIntensity",
    "SEARCH_HALF_WIDTH_DEG",
    "WEAK_PEAK_SIGMA",
    "WINDOW_FWHM",
    "check_window_bins",
    "find_peak",
    "find_peaks",
    "fit_peak",
    "integrate",
    "measure_peaks",
    "peak_list",
    "peak_quality",
    "pseudo_voigt",
]

# Approved empirical parameters (PyRS docs/ground_truths.md, "Path-length-corrected pole figures"), all in deg unless
# stated. They are the reference script's values.
CENTRAL_HALF_WIDTH_DEG = 5.0  # only peaks this close to the arm 2theta are used (edge pixels see another volume)
WINDOW_FWHM = 1.5  # integration half-window in FWHM of the summed peak
EDGE_MARGIN_DEG = 0.5  # a reflection is on the detector when at least this far inside its 2theta range
SEARCH_HALF_WIDTH_DEG = 1.0  # find_peak starts from the highest bin within this of the expected 2theta
CENTROID_HALF_WIDTH_DEG = 1.2  # find_peak: centroid and FWHM within this of the start, background from here out
FIND_BACKGROUND_OUTER_DEG = 3.0  # find_peak: outer edge of the background band
BACKGROUND_GAP_DEG = 0.3  # integrate and fit_peak: the background band starts this far outside the window
BACKGROUND_OUTER_DEG = 2.5  # integrate: the background band ends this far outside the window
FIT_MARGIN_DEG = 2.5  # fit_peak: the fit range extends this far outside the window
FIT_CENTER_SHIFT_DEG = 1.0  # fit_peak: the fitted center stays within this of the summed peak's center
FIT_FWHM_RANGE = (0.3, 3.0)  # fit_peak: the fitted FWHM stays within these multiples of the summed peak's FWHM
FIT_MIXING_START = 0.5  # fit_peak: starting pseudo-Voigt mixing, the Gaussian fraction (bounded to 0 to 1)
FIT_MAX_EVALUATIONS = 20_000  # fit_peak: curve_fit's limit on function calls; a fit that hits it is a failed fit
# Flags only (the values are still used)
WEAK_PEAK_SIGMA = 5.0  # a summed peak below this net/sigma is flagged as weak (it is still used)
MIN_FWHM_BINS = 2  # a summed-peak FWHM narrower than this many bins is flagged
#: a step between kept 2theta bins above this many median steps means bins are missing there
GAP_STEP_FACTOR = 1.5
Method = Literal["window", "fit"]


@dataclass(frozen=True)
class PeakCandidate:
    """
    A reflection on the detector.

    Attributes:
        hkl: hkl label, e.g. "111".
        two_theta: Expected 2theta at the run's wavelength (deg).
        central: Within ``central_hw`` of the arm 2theta, so it is used for a pole figure.
    """

    hkl: str
    two_theta: float
    central: bool


def peak_list(x: FloatArray, *, arm: float, candidates: Iterable[tuple[str, float]],
              central_hw: float = CENTRAL_HALF_WIDTH_DEG) -> list[PeakCandidate]:  # fmt: skip
    """
    Reflections whose expected 2theta is on the detector, flagged central or not.

    On the detector means at least ``EDGE_MARGIN_DEG`` (0.5 deg) inside the spectrum's 2theta range.

    Args:
        x: 2theta of the spectrum bins (deg).
        arm: Detector arm 2theta (deg).
        candidates: (hkl label, expected 2theta) pairs at the run's wavelength. Non-finite 2theta are skipped.
        central_hw: A reflection within this of the arm is central (deg, default: 5).

    Returns:
        The reflections on the detector, in the order given.
    """
    out = []
    for hkl, tt in candidates:
        if np.isfinite(tt) and x.min() + EDGE_MARGIN_DEG < tt < x.max() - EDGE_MARGIN_DEG:
            out.append(PeakCandidate(hkl, float(tt), abs(tt - arm) <= central_hw))
    return out


def find_peak(x: FloatArray, ysum: FloatArray, guess: float) -> tuple[float, float]:
    """
    Center and FWHM of the summed peak near ``guess``.

    The highest bin within ``SEARCH_HALF_WIDTH_DEG`` (1 deg) of the guess starts the search. A straight background
    fitted from ``CENTROID_HALF_WIDTH_DEG`` to ``FIND_BACKGROUND_OUTER_DEG`` (1.2 to 3 deg) from it is subtracted. The
    center is the centroid of the positive net counts within ``CENTROID_HALF_WIDTH_DEG``, and the FWHM is the span of
    the bins above half the net maximum.

    Args:
        x: 2theta of the bins (deg).
        ysum: Counts summed over sub-runs.
        guess: Expected 2theta (deg).

    Returns:
        The center and the FWHM (deg).

    Raises:
        ValueError: If there are no net counts above the background near the guess.
    """
    near = np.abs(x - guess) < SEARCH_HALF_WIDTH_DEG
    c0 = x[near][np.argmax(ysum[near])]
    bgm = (np.abs(x - c0) > CENTROID_HALF_WIDTH_DEG) & (np.abs(x - c0) < FIND_BACKGROUND_OUTER_DEG)
    net = ysum - np.polyval(np.polyfit(x[bgm], ysum[bgm], 1), x)
    near = np.abs(x - c0) < CENTROID_HALF_WIDTH_DEG
    w = np.clip(net[near], 0, None)
    if not w.sum() > 0:
        raise ValueError(f"no peak above the background near 2theta {guess:.2f} deg")
    c = float((x[near] * w).sum() / w.sum())
    above = x[near][net[near] > net[near].max() / 2]
    return c, float(above.max() - above.min())


def integrate(x: FloatArray, y: FloatArray, *, center: float, half_width: float) -> tuple[float, float]:
    """
    Net counts in a 2theta window above a straight background, and its sigma.

    The background line is fitted to the bins from half_width + ``BACKGROUND_GAP_DEG`` to half_width +
    ``BACKGROUND_OUTER_DEG`` (0.3 and 2.5 deg) on both sides. The sigma holds the Poisson error of the net counts and
    of the background under the window.

    Args:
        x: 2theta of the bins (deg).
        y: Counts per bin.
        center: Window center (deg).
        half_width: Window half-width (deg): bins with ``|x - center| <= half_width`` are summed.

    Returns:
        The net counts and their sigma (counts).

    Raises:
        ValueError: If the background band holds fewer than two bins (a line needs two).
    """
    c, half = center, half_width
    bgm = (np.abs(x - c) > half + BACKGROUND_GAP_DEG) & (np.abs(x - c) < half + BACKGROUND_OUTER_DEG)
    if bgm.sum() < 2:
        raise ValueError(f"the background band around {c:.2f} deg holds {int(bgm.sum())} bins, too few for a line "
                         "(the 2theta range ends too close to the peak)")  # fmt: skip
    s = np.abs(x - c) <= half
    coef = np.polyfit(x[bgm], y[bgm], 1)
    bg = np.polyval(coef, x[s]).sum()
    net = float(y[s].sum() - bg)
    bgv = float(s.sum() ** 2 / bgm.sum() * np.mean(y[bgm]) + bg)
    return net, float(np.sqrt(max(net, 0) + bgv))


def fit_peak(x: FloatArray, y: FloatArray, *, center: float, fwhm: float, half_width: float) -> tuple[float, float]:
    """
    Peak area from a pseudo-Voigt plus linear background fit, with Poisson weights.

    The model is PyRS's: :func:`pseudo_voigt` (PyRS ``PeakShape.PSEUDOVOIGT``) plus a straight line
    (``BackgroundFunction.LINEAR``), here written about the window center. The fit range is
    ``|x - center| < half_width + FIT_MARGIN_DEG`` (2.5 deg). The center is bounded to center +-
    ``FIT_CENTER_SHIFT_DEG`` (1 deg), the FWHM to ``FIT_FWHM_RANGE`` (0.3 to 3) times ``fwhm`` and the mixing (the
    Gaussian fraction) to 0 to 1, starting at ``FIT_MIXING_START`` (0.5). A fit that needs more than
    ``FIT_MAX_EVALUATIONS`` calls, or whose area has no finite error, has failed.

    Args:
        x: 2theta of the bins (deg).
        y: Counts per bin. Non-finite bins are left out.
        center: Center of the summed peak (deg).
        fwhm: FWHM of the summed peak (deg).
        half_width: Integration half-width (deg).

    Returns:
        The area and its sigma in counts (area over the bin width), or (nan, nan) when the fit fails.
    """
    c, fw, half = center, fwhm, half_width
    s = np.abs(x - c) < half + FIT_MARGIN_DEG
    t, v = x[s], y[s]
    ok = np.isfinite(v)
    t, v = t[ok], v[ok]
    bw = float(np.median(np.diff(t)))
    edge = np.abs(t - c) > half + BACKGROUND_GAP_DEG
    b0 = float(np.median(v[edge])) if edge.any() else float(np.min(v))
    a0 = max(float((v[~edge] - b0).sum()) * bw, 1.0)
    fw_lo, fw_hi = FIT_FWHM_RANGE
    p0 = [a0, c, fw, FIT_MIXING_START, b0, 0.0]
    lb = [-np.inf, c - FIT_CENTER_SHIFT_DEG, fw_lo * fw, 0.0, -np.inf, -np.inf]
    ub = [np.inf, c + FIT_CENTER_SHIFT_DEG, fw_hi * fw, 1.0, np.inf, np.inf]
    try:

        def model(tt: FloatArray, a: float, x0: float, f: float, mix: float, b0_: float, b1: float) -> FloatArray:
            return np.asarray(pseudo_voigt(tt, a, f, mix, x0) + b0_ + b1 * (tt - c))

        p, cov = curve_fit(model, t, v, p0=p0, sigma=np.sqrt(np.maximum(v, 1.0)), absolute_sigma=False,
                           bounds=(lb, ub), maxfev=FIT_MAX_EVALUATIONS)  # fmt: skip
    except (RuntimeError, ValueError, np.linalg.LinAlgError):  # the fit did not converge: NaN, so the point is ignored
        return np.nan, np.nan
    err = float(np.sqrt(cov[0, 0]))
    if not np.isfinite(err):  # curve_fit could not estimate the error (a singular fit): a failed fit
        return np.nan, np.nan
    return float(p[0] / bw), err / bw


def peak_quality(x: FloatArray, ysum: FloatArray, *, center: float, fwhm: float, hkl: str,
                 others: Iterable[PeakCandidate] = ()) -> list[str]:  # fmt: skip
    """
    Warnings about the summed peak (the values are still used): weak, too narrow, or overlapping another.

    The pole figure then says why it may be unreliable, instead of looking like any other.

    Args:
        x: 2theta of the bins (deg).
        ysum: Counts summed over sub-runs.
        center: Center of the summed peak (deg).
        fwhm: FWHM of the summed peak (deg).
        hkl: hkl label of the peak.
        others: The other central reflections. One within 1.5 FWHM (or 1.5 bins) of the center overlaps.

    Returns:
        Warning texts, empty when the peak looks fine.
    """
    c, fw = center, fwhm
    notes = []
    net, sig = integrate(x, ysum, center=c, half_width=WINDOW_FWHM * fw)
    if not (sig > 0 and net / sig >= WEAK_PEAK_SIGMA):
        notes.append(f"weak peak: summed net/sigma {net / sig if sig > 0 else 0:.1f} (below {WEAK_PEAK_SIGMA:g})")
    bin_w = float(np.median(np.diff(x))) if len(x) > 1 else 0.0
    if bin_w > 0 and fw < MIN_FWHM_BINS * bin_w:
        notes.append(f"peak FWHM {fw:.3f} deg is under {MIN_FWHM_BINS} bins")
    close = [o.hkl for o in others if abs(o.two_theta - c) < WINDOW_FWHM * max(fw, bin_w)]
    if close:
        notes.append(f"{{{hkl}}} overlaps {', '.join('{' + h + '}' for h in close)} on the detector")
    return notes


def find_peaks(run: RunData, candidates: Iterable[tuple[str, float]], *,
               central_hw: float = CENTRAL_HALF_WIDTH_DEG) -> list[PeakCandidate]:  # fmt: skip
    """
    Reflections on this run's detector (central and edge).

    Args:
        run: The run.
        candidates: (hkl label, expected 2theta) pairs at the run's wavelength.
        central_hw: A reflection within this of the arm is central (deg, default: 5).

    Returns:
        The reflections on the detector (see ``peaks.peak_list``).
    """
    return peak_list(run.x, arm=run.arm_two_theta, candidates=candidates, central_hw=central_hw)


@dataclass(frozen=True, kw_only=True)
class PeakIntensity:
    """
    A central peak of one run.

    Attributes:
        hkl: hkl label.
        two_theta: Center of the summed peak (deg).
        fwhm: FWHM of the summed peak (deg).
        rate: Raw net rate per sub-run (counts/s). NaN where the fit failed.
        sigma: Sigma of the rate (counts/s).
        notes: Warnings about the peak (see ``peaks.peak_quality``) or the fit. Kept as a tuple.
    """

    hkl: str
    two_theta: float
    fwhm: float
    rate: FloatArray
    sigma: FloatArray
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Keep read-only copies of the arrays and the notes as a tuple."""
        object.__setattr__(self, "rate", read_only(np.asarray(self.rate, float)))
        object.__setattr__(self, "sigma", read_only(np.asarray(self.sigma, float)))
        object.__setattr__(self, "notes", tuple(self.notes))


def check_window_bins(x: FloatArray, *, center: float, half_width: float, hkl: str) -> None:
    """
    Refuse a peak window that has lost 2theta bins: dropped as not finite, or past the end of the 2theta range.

    The window sum would then miss part of the peak without notice.

    Args:
        x: 2theta of the kept bins (deg), increasing.
        center: Window center (deg).
        half_width: Window half-width (deg).
        hkl: hkl label, for the message.

    Raises:
        ValueError: If a step between kept bins inside the window is above ``GAP_STEP_FACTOR`` median steps, or the
            window runs past the first or last bin.

    Example:
        >>> x = np.r_[np.arange(80.0, 89.0, 0.1), np.arange(89.5, 100.0, 0.1)]
        >>> check_window_bins(x, center=89.2, half_width=0.6, hkl="200")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        ValueError: {200}: the peak window 88.60 to 89.80 deg has lost 2theta bins ...
    """
    lo, hi = center - half_width, center + half_width
    steps = np.diff(x)
    gap = (steps > GAP_STEP_FACTOR * float(np.median(steps))) & (x[:-1] < hi) & (x[1:] > lo)
    if gap.any() or lo < x[0] or hi > x[-1]:
        raise ValueError(f"{{{hkl}}}: the peak window {lo:.2f} to {hi:.2f} deg has lost 2theta bins (not finite in "
                         "a sub-run, or past the end of the 2theta range)")  # fmt: skip


def measure_peaks(run: RunData, candidates: Iterable[tuple[str, float]], *, central_hw: float = CENTRAL_HALF_WIDTH_DEG,
                  method: Method = "window") -> list[PeakIntensity]:  # fmt: skip
    """
    Net rate and sigma per sub-run for each central peak.

    Args:
        run: The run.
        candidates: (hkl label, expected 2theta) pairs at the run's wavelength.
        central_hw: Peaks within this of the arm are used (deg, default: 5).
        method: "window" integration (default) or pseudo-Voigt "fit".

    Returns:
        One entry per central peak.

    Raises:
        ValueError: If method is unknown, a central peak has no counts above the background, or its window has lost
            2theta bins (:func:`check_window_bins`).
    """
    if method not in typing.get_args(Method):
        raise ValueError(f"method must be one of {', '.join(typing.get_args(Method))}, got {method!r}")
    x, y, t = run.x, run.y, run.count_s
    ysum = y.sum(axis=0)
    out = []
    central = [pk for pk in find_peaks(run, candidates, central_hw=central_hw) if pk.central]
    for pk in central:
        c, fw = find_peak(x, ysum, pk.two_theta)
        half = WINDOW_FWHM * fw
        check_window_bins(x, center=c, half_width=half, hkl=pk.hkl)
        if method == "fit":
            net = np.array([fit_peak(x, y[i], center=c, fwhm=fw, half_width=half) for i in range(len(t))])
        else:
            net = np.array([integrate(x, y[i], center=c, half_width=half) for i in range(len(t))])
        notes = peak_quality(x, ysum, center=c, fwhm=fw, hkl=pk.hkl, others=[q for q in central if q is not pk])
        failed = int((~np.isfinite(net[:, 0])).sum())
        if failed:
            notes.append(f"the fit failed in {failed} of {len(t)} sub-runs (those points are ignored)")
        out.append(
            PeakIntensity(
                hkl=pk.hkl, two_theta=c, fwhm=fw, rate=net[:, 0] / t, sigma=net[:, 1] / t, notes=tuple(notes)
            )
        )
    return out
