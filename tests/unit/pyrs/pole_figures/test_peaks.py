"""Peak intensities: the window sum, the Gaussian fit and the peak-quality notes on synthetic spectra."""

from dataclasses import replace

import numpy as np
import pytest

import pyrs.pole_figures.core.peaks as peaks
from pyrs.pole_figures.core.peaks import (
    PeakCandidate,
    PeakIntensity,
    check_window_bins,
    fit_peak,
    integrate,
    measure_peaks,
    peak_quality,
    pseudo_voigt,
)
from pyrs.pole_figures.core.runs import RunData
from tests.util.pole_figures_helpers import synthetic_run_data

X = np.linspace(80, 100, 401)  # 0.05 deg bins
SIGMA = 0.5
FWHM = 2.3548 * SIGMA
AREA_COUNTS = 50.0 / 0.05  # area 50 in deg x counts over 0.05 deg bins


def gauss(x: np.ndarray, area: float = 50.0, sigma: float = SIGMA, bg: float = 5.0, slope: float = 0.0) -> np.ndarray:
    return area / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - 90) / sigma) ** 2) + bg + slope * (x - 90)


@pytest.fixture
def flat_box_peak() -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(80, 90, 501)
    y = 10 + 0 * x
    y[np.abs(x - 85) <= 0.5] += 100.0
    return x, y


def test_integrate_flat_background_net(flat_box_peak: tuple[np.ndarray, np.ndarray]) -> None:
    # Arrange
    x, y = flat_box_peak

    # Act
    net, _ = integrate(x, y, center=85.0, half_width=0.5)

    # Assert
    assert net == pytest.approx(100.0 * np.sum(np.abs(x - 85) <= 0.5), rel=1e-9)


def test_integrate_flat_background_sigma(flat_box_peak: tuple[np.ndarray, np.ndarray]) -> None:
    # Arrange: Poisson sigma of the window sum (net + background) plus the background line's error under the
    # window, which for a flat background of b counts per bin is n_window^2 / n_band * b
    x, y = flat_box_peak
    n_win = int(np.sum(np.abs(x - 85.0) <= 0.5))
    n_band = int(np.sum((np.abs(x - 85.0) > 0.5 + peaks.BACKGROUND_GAP_DEG)
                        & (np.abs(x - 85.0) < 0.5 + peaks.BACKGROUND_OUTER_DEG)))  # fmt: skip

    # Act
    _, sig = integrate(x, y, center=85.0, half_width=0.5)

    # Assert
    assert sig == pytest.approx(np.sqrt(110.0 * n_win + n_win**2 / n_band * 10.0), rel=1e-9)


def test_integrate_sigma_matches_poisson_scatter() -> None:
    # Arrange: 400 Poisson draws of one peak; a correct sigma equals the scatter of the net counts
    rng = np.random.default_rng(7)
    draws = rng.poisson(gauss(X) * 4.0, (400, X.size)).astype(float)

    # Act
    out = np.array([integrate(X, y, center=90.0, half_width=1.5 * FWHM) for y in draws])

    # Assert: the scatter of 400 draws is known to about 4%, so 15% is a clear miss
    assert np.median(out[:, 1]) == pytest.approx(out[:, 0].std(ddof=1), rel=0.15)


@pytest.mark.parametrize("mixing", [0.0, 0.25])
def test_fit_peak_sigma_matches_poisson_scatter(mixing: float) -> None:
    # Arrange: 300 Poisson draws of a mostly Lorentzian peak, as HB-2B's are (fitted mixing 0.06 to 0.27, many
    # sub-runs at 0); a correct sigma equals the scatter of the fitted areas
    rng = np.random.default_rng(11)
    draws = rng.poisson(pseudo_voigt(X, 200.0, 0.6, mixing, 90.0) + 20.0, (300, X.size)).astype(float)

    # Act
    out = np.array([fit_peak(X, y, center=90.0, fwhm=0.6, half_width=0.9) for y in draws])

    # Assert: the scatter of 300 draws is known to about 4%, so 15% is a clear miss
    assert np.median(out[:, 1]) == pytest.approx(out[:, 0].std(ddof=1), rel=0.15)


@pytest.mark.parametrize("mixing", [0.0, 0.3, 1.0])
def test_pseudo_voigt_area_is_intensity(mixing: float) -> None:
    # Arrange
    x = np.linspace(0.0, 200.0, 400_001)

    # Act
    area = np.trapezoid(pseudo_voigt(x, 50.0, 0.5, mixing, 100.0), x)

    # Assert: the Lorentzian tails beyond +-100 FWHM/2 hold about 0.3% of its area
    assert area == pytest.approx(50.0, rel=0.004 * (1 - mixing) + 1e-9)


def test_pseudo_voigt_mixing_is_gaussian_fraction() -> None:
    # Arrange: at the center a unit-area Gaussian is 0.939 / FWHM high and a Lorentzian 0.637 / FWHM
    fwhm = 2.0

    # Act
    heights = [float(pseudo_voigt(np.array([0.0]), 1.0, fwhm, m, 0.0)[0]) for m in (1.0, 0.0)]

    # Assert
    assert heights == [pytest.approx(2 * np.sqrt(np.log(2) / np.pi) / fwhm), pytest.approx(2 / (np.pi * fwhm))]


def test_integrate_without_background_bins_raises() -> None:
    # Arrange: the 2theta range ends inside the background gap
    x = np.linspace(89.0, 91.0, 41)

    # Act / Assert
    with pytest.raises(ValueError, match="background band around 90.00 deg holds 0 bins"):
        integrate(x, np.full(41, 10.0), center=90.0, half_width=0.9)


def test_integrate_sloped_background_gives_area() -> None:
    # Arrange
    y = gauss(X, slope=0.8)  # a sloped background is removed too

    # Act
    win, _ = integrate(X, y, center=90.0, half_width=1.5 * FWHM)

    # Assert
    assert win == pytest.approx(AREA_COUNTS, rel=0.01)  # the window cuts the far tails


def test_fit_peak_sloped_background_gives_area() -> None:
    # Arrange
    y = gauss(X, slope=0.8)

    # Act
    fit, _ = fit_peak(X, y, center=90.0, fwhm=FWHM, half_width=1.5 * FWHM)

    # Assert
    assert fit == pytest.approx(AREA_COUNTS, rel=1e-3)


def test_fit_peak_sigma_not_negative() -> None:
    # Arrange
    y = gauss(X, slope=0.8)

    # Act
    _, sigma = fit_peak(X, y, center=90.0, fwhm=FWHM, half_width=1.5 * FWHM)

    # Assert
    assert sigma >= 0


def test_peak_quality_flags_weak_peak() -> None:
    # Arrange
    noise = np.random.default_rng(1).poisson(100.0, X.size).astype(float)

    # Act
    notes = peak_quality(X, noise, center=90.0, fwhm=0.5, hkl="111")

    # Assert
    assert any(n.startswith("weak peak") for n in notes)


def test_peak_quality_strong_peak_has_no_notes() -> None:
    # Arrange
    strong = gauss(X, area=500.0)

    # Act
    notes = peak_quality(X, strong, center=90.0, fwhm=1.18, hkl="111")

    # Assert
    assert notes == []


def test_peak_quality_flags_overlap() -> None:
    # Arrange
    strong = gauss(X, area=500.0)
    others = [PeakCandidate("200", 90.5, True)]

    # Act
    notes = peak_quality(X, strong, center=90.0, fwhm=1.18, hkl="111", others=others)

    # Assert
    assert any("overlaps {200}" in n for n in notes)


def test_peak_quality_flags_narrow_peak() -> None:
    # Arrange
    strong = gauss(X, area=500.0)

    # Act
    notes = peak_quality(X, strong, center=90.0, fwhm=0.05, hkl="111")

    # Assert
    assert any("under 2 bins" in n for n in notes)


# ---------------------------------------------------------------- peaks of a run
@pytest.fixture
def synthetic_run() -> RunData:
    return synthetic_run_data()


@pytest.fixture
def flaky_fit_peak(synthetic_run: RunData, monkeypatch: pytest.MonkeyPatch) -> PeakIntensity:
    """measure_peaks with a fit that does not converge in the second sub-run."""
    calls = iter(range(100))

    def flaky_fit(*args: object, **kwargs: object) -> tuple[float, float]:
        return (np.nan, np.nan) if next(calls) == 1 else (100.0, 10.0)

    monkeypatch.setattr(peaks, "fit_peak", flaky_fit)
    return measure_peaks(synthetic_run, [("110", 90.0)], method="fit")[0]


def test_measure_peaks_failed_fit_gives_nan_rate(flaky_fit_peak: PeakIntensity) -> None:
    # Arrange
    pk = flaky_fit_peak

    # Act
    rate = pk.rate

    # Assert
    assert np.isnan(rate[1])
    assert np.isfinite(rate[[0, 2, 3, 4, 5]]).all()


def test_measure_peaks_failed_fit_is_noted(flaky_fit_peak: PeakIntensity) -> None:
    # Arrange
    pk = flaky_fit_peak

    # Act
    notes = pk.notes

    # Assert
    assert notes == ("the fit failed in 1 of 6 sub-runs (those points are ignored)",)


def test_measure_peaks_unknown_method_raises(synthetic_run: RunData) -> None:
    # Arrange
    run = synthetic_run

    # Act / Assert
    with pytest.raises(ValueError, match="method must be one of window, fit, got 'area'"):
        measure_peaks(run, [("110", 90.0)], method="area")  # type: ignore[arg-type]


# ---------------------------------------------------------------- peak windows that lost bins
def test_measure_peaks_window_with_lost_bins_raises() -> None:
    # Arrange: drop 5 bins at the peak top (2theta 90), as read_run does for bins NaN in a sub-run
    run = synthetic_run_data()
    keep = np.abs(run.x - 90.0) > 0.25
    run = replace(run, x=run.x[keep], y=run.y[:, keep])

    # Act / Assert
    with pytest.raises(ValueError, match=r"\{200\}: the peak window .* has lost 2theta bins"):
        measure_peaks(run, [("200", 90.0)])


def test_check_window_bins_complete_window_passes() -> None:
    # Arrange
    x = np.linspace(80.0, 100.0, 201)

    # Act / Assert: no error
    check_window_bins(x, center=90.0, half_width=1.0, hkl="200")
