"""Unit tests for saving a mask file with pyrs.core.mask_util: written whole or not at all (#1163 review)"""

import os

import numpy as np
import pytest

from pyrs.core.mask_util import load_pyrs_mask, save_mantid_mask

MASK = np.array([1.0, 0.0, 1.0])


def test_save_mask_round_trip(tmp_path):
    # Arrange
    path = str(tmp_path / "mask.h5")

    # Act
    save_mantid_mask(MASK, path, 88.5, note="beam stop")

    # Assert
    vector, two_theta, note = load_pyrs_mask(path)
    np.testing.assert_array_equal(vector, MASK)
    assert (two_theta, note) == (88.5, "beam stop")


def test_failed_save_keeps_the_mask(tmp_path):
    # Arrange
    path = tmp_path / "mask.h5"
    save_mantid_mask(MASK, str(path), 88.5)
    content = path.read_bytes()

    # Act - HDF5 cannot store this note, which is written after the mask itself
    with pytest.raises(ValueError, match="NULL"):
        save_mantid_mask(1.0 - MASK, str(path), 88.5, note="beam\0stop")

    # Assert
    assert path.read_bytes() == content and os.listdir(tmp_path) == ["mask.h5"]
