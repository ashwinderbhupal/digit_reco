"""Tests for data parsing, splitting, and one-hot encoding.

These tests avoid any network access by either constructing synthetic IDX byte
streams in memory or seeding the on-disk ``mnist.npz`` cache directly.
"""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np

from digitrec import data
from digitrec.data import (
    IMAGE_SIZE,
    NUM_CLASSES,
    Dataset,
    load_mnist,
    one_hot,
)


def test_one_hot_encoding() -> None:
    """one_hot produces a correct (N, C) indicator matrix."""
    labels = np.array([0, 3, 9, 1])
    encoded = one_hot(labels, NUM_CLASSES)
    assert encoded.shape == (4, NUM_CLASSES)
    assert encoded.dtype == np.float32
    np.testing.assert_array_equal(encoded.sum(axis=1), np.ones(4))
    assert encoded[1, 3] == 1.0
    assert encoded[2, 9] == 1.0


def test_idx_image_roundtrip(tmp_path: Path) -> None:
    """A synthetic IDX3 image archive parses back to the original array."""
    images = np.arange(2 * IMAGE_SIZE * IMAGE_SIZE, dtype=np.uint8).reshape(
        2, IMAGE_SIZE, IMAGE_SIZE
    )
    archive = tmp_path / "img.gz"
    header = struct.pack(">IIII", 2051, 2, IMAGE_SIZE, IMAGE_SIZE)
    with gzip.open(archive, "wb") as handle:
        handle.write(header + images.tobytes())

    parsed = data._read_idx_images(archive)
    assert parsed.shape == (2, IMAGE_SIZE * IMAGE_SIZE)
    np.testing.assert_array_equal(parsed, images.reshape(2, -1))


def test_idx_label_roundtrip(tmp_path: Path) -> None:
    """A synthetic IDX1 label archive parses back to the original array."""
    labels = np.array([7, 2, 1, 0, 9], dtype=np.uint8)
    archive = tmp_path / "lbl.gz"
    header = struct.pack(">II", 2049, labels.size)
    with gzip.open(archive, "wb") as handle:
        handle.write(header + labels.tobytes())

    parsed = data._read_idx_labels(archive)
    np.testing.assert_array_equal(parsed, labels)


def _seed_cache(tmp_path: Path, n_train: int = 40, n_test: int = 10) -> Path:
    """Write a synthetic ``mnist.npz`` cache and return its directory."""
    rng = np.random.default_rng(0)
    cache = {
        "train_images": rng.integers(
            0, 256, size=(n_train, IMAGE_SIZE * IMAGE_SIZE), dtype=np.uint8
        ),
        "train_labels": rng.integers(0, NUM_CLASSES, size=n_train, dtype=np.uint8),
        "test_images": rng.integers(
            0, 256, size=(n_test, IMAGE_SIZE * IMAGE_SIZE), dtype=np.uint8
        ),
        "test_labels": rng.integers(0, NUM_CLASSES, size=n_test, dtype=np.uint8),
    }
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    np.savez_compressed(data_dir / "mnist.npz", **cache)
    return data_dir


def test_load_mnist_flat_shapes_and_normalization(tmp_path: Path) -> None:
    """Flattened load yields (N, 784) float32 arrays in [0, 1] with a val split."""
    data_dir = _seed_cache(tmp_path, n_train=40, n_test=10)
    ds = load_mnist(data_dir, flatten=True, val_size=8, normalize=True)

    assert isinstance(ds, Dataset)
    assert ds.x_train.shape == (32, IMAGE_SIZE * IMAGE_SIZE)
    assert ds.x_val.shape == (8, IMAGE_SIZE * IMAGE_SIZE)
    assert ds.x_test.shape == (10, IMAGE_SIZE * IMAGE_SIZE)
    assert ds.x_train.dtype == np.float32
    assert ds.x_train.min() >= 0.0 and ds.x_train.max() <= 1.0
    assert ds.num_features == IMAGE_SIZE * IMAGE_SIZE


def test_load_mnist_conv_shapes(tmp_path: Path) -> None:
    """Non-flattened load yields (N, 1, 28, 28) image tensors."""
    data_dir = _seed_cache(tmp_path)
    ds = load_mnist(data_dir, flatten=False, val_size=8)
    assert ds.x_train.shape[1:] == (1, IMAGE_SIZE, IMAGE_SIZE)
    assert ds.x_test.shape[1:] == (1, IMAGE_SIZE, IMAGE_SIZE)


def test_train_val_disjoint_sizes(tmp_path: Path) -> None:
    """Train and val partition the training pool without overlap in size."""
    data_dir = _seed_cache(tmp_path, n_train=50, n_test=10)
    ds = load_mnist(data_dir, val_size=15)
    assert ds.x_train.shape[0] + ds.x_val.shape[0] == 50
    assert ds.y_train.shape[0] == 35
    assert ds.y_val.shape[0] == 15
