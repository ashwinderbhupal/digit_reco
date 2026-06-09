"""Tests for the MNIST-style preprocessing pipeline."""

from __future__ import annotations

import numpy as np

from digitrec.data import IMAGE_SIZE
from digitrec.preprocess import (
    center_of_mass_shift,
    preprocess_digit,
    to_model_input,
)


def _draw_block(canvas: np.ndarray, top: int, left: int, size: int, value: int = 255):
    """Paint a solid square block onto ``canvas`` (in place)."""
    canvas[top : top + size, left : left + size] = value
    return canvas


def test_center_of_mass_centers_offset_blob() -> None:
    """An off-centre blob should move so its CoM lands at the image centre."""
    img = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    _draw_block(img, top=2, left=2, size=4)  # top-left corner blob

    shifted = center_of_mass_shift(img)
    total = shifted.sum()
    rows = np.arange(IMAGE_SIZE)
    cols = np.arange(IMAGE_SIZE)
    com_y = (shifted.sum(axis=1) @ rows) / total
    com_x = (shifted.sum(axis=0) @ cols) / total

    center = (IMAGE_SIZE - 1) / 2.0
    assert abs(com_x - center) < 0.6
    assert abs(com_y - center) < 0.6


def test_center_of_mass_handles_empty_image() -> None:
    """An all-zero image is returned unchanged (no division by zero)."""
    img = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    shifted = center_of_mass_shift(img)
    assert np.array_equal(shifted, img)


def test_preprocess_digit_output_contract() -> None:
    """Output is 28x28 float32 in [0, 1] with foreground mass present."""
    raw = np.zeros((100, 80), dtype=np.uint8)
    _draw_block(raw, top=20, left=15, size=40)  # bright digit on black

    out = preprocess_digit(raw, invert=False)
    assert out is not None
    assert out.shape == (IMAGE_SIZE, IMAGE_SIZE)
    assert out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert out.sum() > 0


def test_preprocess_digit_fits_within_20px_box() -> None:
    """The normalised digit must fit inside the central 20x20 region."""
    raw = np.zeros((100, 100), dtype=np.uint8)
    _draw_block(raw, top=10, left=10, size=70)

    out = preprocess_digit(raw, invert=False)
    assert out is not None
    foreground = out > 0.1
    rows = np.where(foreground.any(axis=1))[0]
    cols = np.where(foreground.any(axis=0))[0]
    height = rows.max() - rows.min() + 1
    width = cols.max() - cols.min() + 1
    # Allow a 1px slack from interpolation/anti-aliasing.
    assert height <= 21
    assert width <= 21


def test_preprocess_digit_returns_none_for_blank() -> None:
    """A blank frame yields ``None`` (no contour found)."""
    blank = np.zeros((50, 50), dtype=np.uint8)
    assert preprocess_digit(blank, invert=False) is None


def test_preprocess_inverts_dark_on_light() -> None:
    """Dark-digit-on-light input with invert=True becomes white-on-black."""
    raw = np.full((60, 60), 255, dtype=np.uint8)  # white paper
    raw[20:40, 25:35] = 0  # dark ink stroke

    out = preprocess_digit(raw, invert=True)
    assert out is not None
    # The stroke (now foreground) should be the bright region.
    assert out.max() > 0.5


def test_to_model_input_shapes() -> None:
    """Flatten and conv shapes are produced as documented."""
    img = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    assert to_model_input(img, flatten=True).shape == (1, IMAGE_SIZE * IMAGE_SIZE)
    assert to_model_input(img, flatten=False).shape == (1, 1, IMAGE_SIZE, IMAGE_SIZE)
