"""The chi/phi grid: points, equal spacing and solid-angle weights."""

import numpy as np
import pytest

from pyrs.pole_figures.core.grid import Grid, solid_angle_weights


def test_grid_points_pf_grid() -> None:
    # Arrange
    grid = Grid(10, 5)

    # Act
    chi, phi = grid.points()

    # Assert
    assert len(chi) == 649
    assert (chi[-1], phi[-1]) == (90, 0)


@pytest.mark.parametrize(("chi_step", "phi_step"), [
    (0.0, 5.0), (-10.0, 5.0), (90.5, 5.0), (np.nan, 5.0), (10.0, 0.0), (10.0, -5.0), (10.0, 361.0), (10.0, np.inf),
])  # fmt: skip
def test_grid_bad_step_raises(chi_step: float, phi_step: float) -> None:
    # Arrange
    steps = (chi_step, phi_step)

    # Act / Assert
    with pytest.raises(ValueError, match="must be above 0 and at most"):
        Grid(*steps)


@pytest.mark.parametrize(("chi_step", "phi_step", "n_points"), [(90.0, 360.0, 2), (0.5, 1.0, 64801)])
def test_grid_steps_at_limits_accepted(chi_step: float, phi_step: float, n_points: int) -> None:
    # Arrange
    grid = Grid(chi_step, phi_step)

    # Act
    chi, _ = grid.points()

    # Assert
    assert len(chi) == n_points


@pytest.mark.parametrize(("chi_step", "phi_step", "equal"), [
    (10, 5, False), (5, 5, False), (20, 20, False), (25, 5, False), (30, 10, False), (10, 7, False), (90, 90, False),
    (10, 5, True),
])  # fmt: skip
def test_grid_weights_sum_to_hemisphere(chi_step: float, phi_step: float, equal: bool) -> None:
    # Arrange
    grid = Grid(chi_step, phi_step, equal_spacing=equal)
    chi, _ = grid.points()

    # Act
    total = grid.weights(chi).sum() * np.radians(chi_step) * np.radians(phi_step)

    # Assert
    assert total == pytest.approx(2 * np.pi, rel=1e-12)


def test_solid_angle_weights_band_areas() -> None:
    # Arrange: rings at 0 and 60 deg, 4 points each, and the chi 90 point
    chi = np.r_[np.repeat([0.0, 60.0], 4), 90.0]
    unit = np.radians(60) * np.radians(90)

    # Act
    w = solid_angle_weights(chi, rings=np.array([0.0, 60.0]), ring_steps=np.full(9, 90.0), chi_step=60, phi_step=90)

    # Assert: bands 0-30, 30-75 and 75-90 deg
    s = np.sin(np.radians([0.0, 30.0, 75.0, 90.0]))
    want = 2 * np.pi * np.r_[np.repeat(np.diff(s)[:2] / 4, 4), np.diff(s)[2]] / unit
    np.testing.assert_allclose(w, want, rtol=1e-12)


def test_solid_angle_weights_off_grid_chi_raises() -> None:
    # Arrange
    chi = np.array([0.0, 12.5])

    # Act / Assert
    with pytest.raises(ValueError, match="need grid chi values, got 12.5 deg"):
        solid_angle_weights(chi, rings=np.array([0.0, 10.0]), ring_steps=np.full(2, 5.0), chi_step=10, phi_step=5)


def test_grid_describe_default() -> None:
    # Arrange
    grid = Grid(10, 5)

    # Act
    text = grid.describe()

    # Assert
    assert text == "10 x 5 deg"


def test_equal_spacing_points() -> None:
    # Arrange
    eq = Grid(10, 5, equal_spacing=True)

    # Act
    chi, phi = eq.points()

    # Assert
    assert len(chi) == 454
    assert (chi[-1], phi[-1]) == (90, 0)


def test_equal_spacing_ring_steps() -> None:
    # Arrange
    eq = Grid(10, 5, equal_spacing=True)

    # Act
    steps = [eq.ring_phi_step(c) for c in eq.rings()]

    # Assert
    assert steps == [5, 5, 5, 6, 6, 8, 10, 15, 30]


def test_equal_spacing_steps_divide_360() -> None:
    # Arrange
    eq = Grid(10, 5, equal_spacing=True)

    # Act
    steps = [eq.ring_phi_step(c) for c in eq.rings()]

    # Assert
    assert all(360 % s == 0 and s >= 5 for s in steps)


def test_equal_spacing_keeps_arc_spacing() -> None:
    """The spacing on the sphere stays near the chi 0 spacing on every ring."""
    # Arrange
    eq = Grid(10, 5, equal_spacing=True)

    # Act
    ratios = [eq.ring_phi_step(c) * np.cos(np.radians(c)) / 5 for c in eq.rings()]

    # Assert
    assert all(0.8 < r < 1.25 for r in ratios)


def test_equal_spacing_weights_equal_pf_total() -> None:
    # Arrange
    pf, eq = Grid(10, 5), Grid(10, 5, equal_spacing=True)
    cell = np.radians(10) * np.radians(5)

    # Act
    total_eq = eq.weights(eq.points()[0]).sum() * cell

    # Assert
    assert total_eq == pytest.approx(pf.weights(pf.points()[0]).sum() * cell, rel=1e-9)


def test_equal_spacing_weights_cover_hemisphere() -> None:
    # Arrange
    eq = Grid(10, 5, equal_spacing=True)
    cell = np.radians(10) * np.radians(5)

    # Act
    total = eq.weights(eq.points()[0]).sum() * cell

    # Assert
    assert total == pytest.approx(2 * np.pi, rel=0.01)


def test_grid_weights_equal_solid_angle_weights() -> None:
    # Arrange
    pf = Grid(10, 5)
    chi = pf.points()[0]

    # Act
    w = pf.weights(chi)

    # Assert
    np.testing.assert_allclose(w, solid_angle_weights(chi, rings=pf.rings(), ring_steps=np.full_like(chi, 5.0),
                                                      chi_step=10, phi_step=5))  # fmt: skip


def test_equal_spacing_describe() -> None:
    # Arrange
    eq = Grid(10, 5, equal_spacing=True)

    # Act
    text = eq.describe()

    # Assert
    assert "equal spacing" in text and "30 deg at chi 80" in text


def test_ring_phi_step_not_dividing_360_kept_at_chi0() -> None:
    # Arrange
    grid = Grid(10, 7, equal_spacing=True)

    # Act
    step = grid.ring_phi_step(0)

    # Assert
    assert step == 7
