"""`calculate_sub_run_time_average` ignores the NaN placeholder some DAS logs start with (#1164)."""

import numpy as np
import pytest
from mantid.kernel import BoolTimeSeriesProperty, FloatTimeSeriesProperty

from pyrs.core.nexus_conversion import calculate_sub_run_time_average

START = np.datetime64("2026-01-01T00:00:00", "ns")


def _log(samples):
    log = FloatTimeSeriesProperty("vx")
    for seconds, value in samples:
        log.addValue(START + np.timedelta64(int(seconds * 1e9), "ns"), value)
    return log


def _window(start_s, stop_s):
    window = BoolTimeSeriesProperty("filter")
    window.addValue(START + np.timedelta64(int(start_s * 1e9), "ns"), True)
    window.addValue(START + np.timedelta64(int(stop_s * 1e9), "ns"), False)
    return window


def test_leading_nan_is_ignored():
    # Arrange: the first reading arrives after the sub-run window has begun
    log = _log([(0, np.nan), (10, 5.0)])

    # Act
    average = calculate_sub_run_time_average(log, _window(9, 20))

    # Assert
    assert average == pytest.approx(5.0)


def test_leading_nan_is_ignored_without_a_window():
    # Arrange
    log = _log([(0, np.nan), (10, 5.0), (20, 7.0)])

    # Act
    average = calculate_sub_run_time_average(log, None)

    # Assert
    assert np.isfinite(average)


def test_leading_infinity_is_ignored():
    # Arrange
    log = _log([(0, np.inf), (10, 5.0)])

    # Act
    average = calculate_sub_run_time_average(log, _window(9, 20))

    # Assert
    assert average == pytest.approx(5.0)


def test_log_with_only_nan_stays_nan():
    # Arrange: a position that was never recorded must not be filled in
    log = _log([(0, np.nan), (10, np.nan)])

    # Act
    average = calculate_sub_run_time_average(log, _window(9, 20))

    # Assert
    assert np.isnan(average)


def test_single_nan_sample_stays_nan():
    # Arrange
    log = _log([(0, np.nan)])

    # Act
    average = calculate_sub_run_time_average(log, _window(0, 20))

    # Assert
    assert np.isnan(average)


def test_finite_log_average_is_unchanged():
    # Arrange: 1.0 from 5 s to 10 s, then 3.0 from 10 s to 20 s
    log = _log([(0, 1.0), (10, 3.0)])

    # Act
    average = calculate_sub_run_time_average(log, _window(5, 20))

    # Assert
    assert average == pytest.approx((5 * 1.0 + 10 * 3.0) / 15)
