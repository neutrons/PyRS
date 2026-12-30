"""Gauge volume Monte Carlo, the intensity factor in an analytic box, and beam sizes."""

import numpy as np
import pytest

from pyrs.pole_figures.core.gauge import (
    IntensityFactor,
    beam_value,
    gauge_points,
    intensity_factor,
    path_at_gauge,
)
from pyrs.pole_figures.core.geometry import Mount, MountConventions
from pyrs.pole_figures.core.stl_mesh import SampleMesh
from tests.util.pole_figures_helpers import SLAB_CENTER_MM, box_triangles, slab_mesh

CONV = MountConventions(incident_from="+vy")


# ---------------------------------------------------------------- gauge volume
def test_gauge_points_volume_at_90_deg() -> None:
    """At 2theta 90 the incident beam and the band are perpendicular: volume = wi * wd * hi."""
    # Arrange
    m = Mount(MountConventions(), omega=45, tth=90)

    # Act
    _, vol = gauge_points(m, incident_width=4, incident_height=4, diffracted_width=3, n_points=1000)

    # Assert
    assert vol == pytest.approx(48.0)


def test_gauge_points_shape() -> None:
    # Arrange
    m = Mount(MountConventions(), omega=45, tth=90)

    # Act
    pts, _ = gauge_points(m, incident_width=4, incident_height=4, diffracted_width=3, n_points=1000)

    # Assert
    assert pts.shape == (1000, 3)


def test_gauge_points_height_along_ex() -> None:
    # Arrange
    m = Mount(MountConventions(), omega=45, tth=90)

    # Act
    pts, _ = gauge_points(m, incident_width=4, incident_height=4, diffracted_width=3, n_points=1000)

    # Assert
    assert np.all(np.abs(pts[:, 0]) <= 2.0)


def test_gauge_volume_grows_as_one_over_sin_2theta() -> None:
    # Arrange
    m = Mount(MountConventions(), omega=28.5, tth=57.0)

    # Act
    _, vol = gauge_points(m, incident_width=4, incident_height=4, diffracted_width=3, n_points=10)

    # Assert
    assert vol == pytest.approx(48.0 / np.sin(np.radians(57.0)))


# ---------------------------------------------------------------- intensity factor
@pytest.fixture(scope="module")
def deep_gauge() -> tuple[float, IntensityFactor]:
    """A gauge deep inside a large block, long in vy so both beams leave through the +vz face at 45 deg."""
    box = SampleMesh(box_triangles([-50.0, -200, -50], [50.0, 200, 50]))
    m = Mount(MountConventions(), omega=45, tth=90)
    pts, vol = gauge_points(m, incident_width=1, incident_height=1, diffracted_width=1, n_points=2000)
    return vol, intensity_factor(m, chi=0, phi=0, points=pts, volume=vol, mesh=box, center=[0, 0, 0], mu=0.0)


def test_intensity_factor_whole_gauge_inside(deep_gauge: tuple[float, IntensityFactor]) -> None:
    # Arrange
    vol, r = deep_gauge

    # Act
    inside = r.volume_in_sample

    # Assert
    assert inside == pytest.approx(vol)


def test_intensity_factor_without_attenuation_is_volume(deep_gauge: tuple[float, IntensityFactor]) -> None:
    # Arrange
    vol, r = deep_gauge

    # Act
    F = r.F

    # Assert
    assert F == pytest.approx(vol)


def test_intensity_factor_mean_path_through_top_face(deep_gauge: tuple[float, IntensityFactor]) -> None:
    """In and out through the +vz face at 45 deg: 50 / sin 45 each way (linear in the point, so the mean is exact)."""
    # Arrange
    _, r = deep_gauge

    # Act
    path = r.mean_path

    # Assert
    assert path == pytest.approx(2 * 50 * np.sqrt(2), rel=2e-3)


# ---------------------------------------------------------------- attenuation (mu > 0) in the same block
MU = 0.05  # 1/mm: exp(-mu x 141 mm) = 8.5e-4, so the attenuation dominates F


Attenuated = tuple[np.ndarray, float, IntensityFactor]  # gauge points, gauge volume, F at chi 0, phi 0


@pytest.fixture(scope="module")
def deep_gauge_attenuated() -> Attenuated:
    """The deep gauge with attenuation. At chi 0, phi 0 the cradle and sample frames agree (identity mount)."""
    box = SampleMesh(box_triangles([-50.0, -200, -50], [50.0, 200, 50]))
    m = Mount(MountConventions(), omega=45, tth=90)
    pts, vol = gauge_points(m, incident_width=1, incident_height=1, diffracted_width=1, n_points=2000)
    return pts, vol, intensity_factor(m, chi=0, phi=0, points=pts, volume=vol, mesh=box, center=[0, 0, 0], mu=MU)


def test_intensity_factor_attenuation_per_point(deep_gauge_attenuated: Attenuated) -> None:
    """Each point at height z goes in and out through the +vz face at 45 deg: path 2 sqrt(2) (50 - z)."""
    # Arrange
    pts, vol, r = deep_gauge_attenuated
    path = 2 * np.sqrt(2) * (50.0 - pts[:, 2])

    # Act
    expected = vol * np.mean(np.exp(-MU * path))

    # Assert
    assert r.F == pytest.approx(expected, rel=1e-12)


def test_intensity_factor_attenuation_closed_form(deep_gauge_attenuated: Attenuated) -> None:
    """
    F / vol = exp(-100 sqrt(2) mu) (sinh(mu) / mu)^2 over the gauge.

    The gauge is uniform in s1, s2 (incident and diffracted widths, 1 mm each) with z = (s1 + s2) / sqrt(2), so
    mean(exp(2 sqrt(2) mu z)) = (sinh(mu) / mu)^2. The tolerance is 4 standard errors of the 2000-point mean (the
    weight varies by about 4 % rms over the gauge, so one standard error is about 0.1 %).
    """
    # Arrange
    _, vol, r = deep_gauge_attenuated

    # Act
    closed_form = np.exp(-100 * np.sqrt(2) * MU) * (np.sinh(MU) / MU) ** 2

    # Assert
    assert r.F / vol == pytest.approx(closed_form, rel=4e-3)


# ---------------------------------------------------------------- beam sizes
def test_beam_value_number() -> None:
    # Arrange
    spec = 3.0

    # Act
    size = beam_value(spec, {})

    # Assert
    assert size == 3.0


def test_beam_value_log_median() -> None:
    # Arrange
    logs = {"gap": [4.0, 4.0, 5.0]}

    # Act
    size = beam_value("log:gap", logs)

    # Assert
    assert size == 4.0


@pytest.mark.parametrize(("spec", "message"), [("wide", "must be a number"), ("log:ISR:X:Gap", "names a log")])
def test_beam_value_bad_spec_raises(spec: str, message: str) -> None:
    # Arrange
    logs = {"gap": [4.0]}

    # Act / Assert
    with pytest.raises(ValueError, match=message):
        beam_value(spec, logs)


def test_path_at_gauge_symmetric_reflection() -> None:
    # Arrange: the slab at chi 0, phi 0 with omega = theta, gauge at mid thickness
    mount = Mount(CONV, omega=56.0, tth=112.0)

    # Act
    L_in, L_out = path_at_gauge(slab_mesh(), SLAB_CENTER_MM, mount=mount, chi=0.0, phi=0.0)

    # Assert: half the thickness / sin(theta) each way
    assert L_in == pytest.approx(SLAB_CENTER_MM[2] / np.sin(np.radians(56)))
    assert L_out == pytest.approx(L_in)


def test_path_at_gauge_center_outside_is_nan() -> None:
    # Arrange
    mount = Mount(CONV, omega=56.0, tth=112.0)

    # Act
    L_in, L_out = path_at_gauge(slab_mesh(), (-5.0, -5.0, -5.0), mount=mount, chi=0.0, phi=0.0)

    # Assert
    assert np.isnan(L_in) and np.isnan(L_out)
