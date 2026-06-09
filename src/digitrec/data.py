"""MNIST data acquisition, parsing, and splitting.

The loader downloads the original IDX-formatted MNIST files from a reliable
public mirror (Google's CVDF dataset bucket), parses them with NumPy only, and
caches the decoded arrays as a single compressed ``.npz`` for fast reloads.
No deep-learning framework is required to obtain the data.
"""

from __future__ import annotations

import gzip
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .logging_utils import get_logger

logger = get_logger(__name__)

# Primary mirror (CVDF) plus a fallback (the bucket torchvision uses).
_MIRRORS = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
)

_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

IMAGE_SIZE = 28
NUM_PIXELS = IMAGE_SIZE * IMAGE_SIZE
NUM_CLASSES = 10

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@dataclass(frozen=True)
class Dataset:
    """A train / validation / test split of MNIST.

    Image arrays are ``float32`` in ``[0, 1]`` with shape ``(N, 784)`` when
    ``flatten`` is requested (the default for the linear models) or
    ``(N, 1, 28, 28)`` otherwise. Labels are ``int64`` of shape ``(N,)``.
    """

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray

    @property
    def num_features(self) -> int:
        """Number of input features per flattened example."""
        return int(np.prod(self.x_train.shape[1:]))

    def summary(self) -> str:
        """Return a one-line human-readable description of the split sizes."""
        return (
            f"train={self.x_train.shape[0]} "
            f"val={self.x_val.shape[0]} "
            f"test={self.x_test.shape[0]} "
            f"features={self.num_features}"
        )


def _download(filename: str, dest: Path) -> None:
    """Download ``filename`` from the first working mirror to ``dest``."""
    last_error: Exception | None = None
    for base in _MIRRORS:
        url = base + filename
        try:
            logger.info("Downloading %s", url)
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
            dest.write_bytes(data)
            return
        except Exception as exc:  # noqa: BLE001 - report and try next mirror
            last_error = exc
            logger.warning("Mirror failed (%s): %s", url, exc)
    raise RuntimeError(f"Could not download {filename}") from last_error


def _read_idx_images(path: Path) -> np.ndarray:
    """Parse a gzipped IDX3 image file into ``uint8`` array ``(N, 784)``."""
    with gzip.open(path, "rb") as handle:
        magic, count, rows, cols = struct.unpack(">IIII", handle.read(16))
        if magic != 2051:
            raise ValueError(f"Bad magic number {magic} in {path}")
        buffer = handle.read(count * rows * cols)
    images = np.frombuffer(buffer, dtype=np.uint8).reshape(count, rows * cols)
    return images


def _read_idx_labels(path: Path) -> np.ndarray:
    """Parse a gzipped IDX1 label file into ``uint8`` array ``(N,)``."""
    with gzip.open(path, "rb") as handle:
        magic, count = struct.unpack(">II", handle.read(8))
        if magic != 2049:
            raise ValueError(f"Bad magic number {magic} in {path}")
        buffer = handle.read(count)
    return np.frombuffer(buffer, dtype=np.uint8)


def _load_raw(data_dir: Path) -> dict[str, np.ndarray]:
    """Return raw MNIST arrays, downloading and caching as needed."""
    data_dir.mkdir(parents=True, exist_ok=True)
    cache = data_dir / "mnist.npz"
    if cache.exists():
        logger.debug("Loading cached MNIST from %s", cache)
        with np.load(cache) as npz:
            return {key: npz[key] for key in npz.files}

    raw: dict[str, np.ndarray] = {}
    for key, filename in _FILES.items():
        archive = data_dir / filename
        if not archive.exists():
            _download(filename, archive)
        if "images" in key:
            raw[key] = _read_idx_images(archive)
        else:
            raw[key] = _read_idx_labels(archive)

    np.savez_compressed(cache, **raw)
    logger.info("Cached decoded MNIST to %s", cache)
    return raw


def load_mnist(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    *,
    flatten: bool = True,
    val_size: int = 5000,
    normalize: bool = True,
    seed: int = 0,
) -> Dataset:
    """Load MNIST and carve a validation split out of the training set.

    Args:
        data_dir: Directory used to cache downloads and the decoded ``.npz``.
        flatten: If ``True`` return images shaped ``(N, 784)``; otherwise
            ``(N, 1, 28, 28)`` for convolutional models.
        val_size: Number of training examples held out for validation.
        normalize: If ``True`` scale pixel intensities to ``[0, 1]`` float32.
        seed: Seed controlling the shuffle used for the validation split.

    Returns:
        A :class:`Dataset` with train / val / test arrays.
    """
    data_dir = Path(data_dir)
    raw = _load_raw(data_dir)

    x_train_full = raw["train_images"].astype(np.float32)
    y_train_full = raw["train_labels"].astype(np.int64)
    x_test = raw["test_images"].astype(np.float32)
    y_test = raw["test_labels"].astype(np.int64)

    if normalize:
        x_train_full = x_train_full / 255.0
        x_test = x_test / 255.0

    rng = np.random.default_rng(seed)
    perm = rng.permutation(x_train_full.shape[0])
    x_train_full = x_train_full[perm]
    y_train_full = y_train_full[perm]

    if not 0 <= val_size < x_train_full.shape[0]:
        raise ValueError(f"val_size={val_size} is out of range")

    x_val = x_train_full[:val_size]
    y_val = y_train_full[:val_size]
    x_train = x_train_full[val_size:]
    y_train = y_train_full[val_size:]

    if not flatten:
        x_train = x_train.reshape(-1, 1, IMAGE_SIZE, IMAGE_SIZE)
        x_val = x_val.reshape(-1, 1, IMAGE_SIZE, IMAGE_SIZE)
        x_test = x_test.reshape(-1, 1, IMAGE_SIZE, IMAGE_SIZE)

    dataset = Dataset(x_train, y_train, x_val, y_val, x_test, y_test)
    logger.info("Loaded MNIST: %s", dataset.summary())
    return dataset


def one_hot(labels: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Convert an integer label vector to a one-hot ``float32`` matrix.

    Args:
        labels: Integer array of shape ``(N,)``.
        num_classes: Number of distinct classes.

    Returns:
        Array of shape ``(N, num_classes)``.
    """
    labels = np.asarray(labels, dtype=np.int64)
    encoded = np.zeros((labels.shape[0], num_classes), dtype=np.float32)
    encoded[np.arange(labels.shape[0]), labels] = 1.0
    return encoded
