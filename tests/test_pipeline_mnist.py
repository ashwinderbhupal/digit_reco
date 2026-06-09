"""End-to-end check that the preprocessing pipeline is label-preserving.

The live-demo preprocessing (``preprocess_digit``) must be roughly idempotent on
input that is *already* MNIST-formatted: feeding a real MNIST test image back
through threshold -> bbox -> 20x20 fit -> centre-of-mass -> normalise should
produce an image the trained model still classifies correctly. If this breaks,
the pipeline is distorting digits and live accuracy will suffer.

These tests need the cached MNIST data and a trained NumPy model; they skip
cleanly (no network, no training) when either is absent so CI stays hermetic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from digitrec.data import DEFAULT_DATA_DIR, IMAGE_SIZE, load_mnist
from digitrec.preprocess import preprocess_digit

_ROOT = Path(__file__).resolve().parents[1]
_NUMPY_MODEL = _ROOT / "models" / "numpy_softmax.npz"
_N_SAMPLES = 60


@pytest.fixture(scope="module")
def predictor():
    """Load the trained NumPy predictor, or skip if it has not been trained."""
    if not _NUMPY_MODEL.exists():
        pytest.skip("trained numpy model not found; run `digitrec train` first")
    from digitrec.predictor import Predictor

    return Predictor.from_path("numpy", _NUMPY_MODEL)


@pytest.fixture(scope="module")
def mnist_samples():
    """Return a few cached MNIST test images and labels (no network access)."""
    if not (DEFAULT_DATA_DIR / "mnist.npz").exists():
        pytest.skip("cached MNIST not found; data download required")
    ds = load_mnist(DEFAULT_DATA_DIR, flatten=False)
    images = ds.x_test[:_N_SAMPLES].reshape(-1, IMAGE_SIZE, IMAGE_SIZE)
    return images, ds.y_test[:_N_SAMPLES]


def test_pipeline_preserves_mnist_predictions(predictor, mnist_samples) -> None:
    """Re-running MNIST digits through the pipeline keeps them recognisable.

    We compare predictions on the raw MNIST image against predictions on the
    same image after a full pass through ``preprocess_digit``. A correct,
    near-idempotent pipeline should agree with the raw model on almost every
    digit and stay close to the model's headline test accuracy.
    """
    images, labels = mnist_samples

    raw_correct = 0
    processed_correct = 0
    agreements = 0
    for img, label in zip(images, labels):
        raw_label, _ = predictor.predict(img.astype(np.float32))

        # MNIST is white-on-black already, so invert=False; the digit is clean
        # so no blur/dilation is needed -- this is the idempotent path.
        processed = preprocess_digit(
            (img * 255).astype(np.uint8), invert=False
        )
        assert processed is not None, "a real digit must yield a foreground"
        assert processed.shape == (IMAGE_SIZE, IMAGE_SIZE)
        proc_label, _ = predictor.predict(processed)

        raw_correct += int(raw_label == label)
        processed_correct += int(proc_label == label)
        agreements += int(raw_label == proc_label)

    n = len(labels)
    # The pipeline should agree with the raw model on the vast majority of digits
    # and barely dent accuracy relative to the raw images.
    assert agreements / n >= 0.85
    assert processed_correct >= raw_correct - 0.1 * n
    assert processed_correct / n >= 0.8
