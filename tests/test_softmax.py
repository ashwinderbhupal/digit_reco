"""Tests for numerical stability and correctness of the softmax + model."""

from __future__ import annotations

import numpy as np

from digitrec.data import one_hot
from digitrec.numpy_model import SoftmaxRegression, softmax


def test_softmax_rows_sum_to_one() -> None:
    """Every row of softmax output is a valid probability distribution."""
    rng = np.random.default_rng(0)
    logits = rng.standard_normal((20, 7))
    probs = softmax(logits)
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(20), atol=1e-12)
    assert np.all(probs >= 0.0)


def test_softmax_stable_with_large_logits() -> None:
    """Large logits must not overflow to NaN/Inf thanks to max-subtraction."""
    logits = np.array([[1000.0, 1001.0, 1002.0], [-1000.0, -1001.0, -999.0]])
    probs = softmax(logits)
    assert np.all(np.isfinite(probs))
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(2), atol=1e-12)
    # The largest logit should carry the largest probability.
    assert np.argmax(probs[0]) == 2
    assert np.argmax(probs[1]) == 2


def test_softmax_shift_invariance() -> None:
    """Adding a per-row constant to logits leaves softmax unchanged."""
    rng = np.random.default_rng(1)
    logits = rng.standard_normal((5, 4))
    shifted = logits + 50.0
    np.testing.assert_allclose(softmax(logits), softmax(shifted), atol=1e-12)


def test_softmax_matches_naive_for_small_logits() -> None:
    """For small logits the stable softmax equals the textbook definition."""
    logits = np.array([[0.1, 0.2, 0.3]])
    naive = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(softmax(logits), naive, atol=1e-12)


def test_single_example_returns_2d() -> None:
    """A 1-D logit vector is promoted to a single-row probability matrix."""
    probs = softmax(np.array([1.0, 2.0, 3.0]))
    assert probs.shape == (1, 3)


def test_loss_decreases_on_tiny_problem() -> None:
    """A few GD steps should reduce the training loss on a separable problem."""
    rng = np.random.default_rng(2)
    x = rng.standard_normal((64, 10))
    y = rng.integers(0, 3, size=64)
    model = SoftmaxRegression(10, 3, l2=0.0, seed=0)
    y_oh = one_hot(y, 3)

    start = model.loss(x, y_oh)
    model.fit(x, y, epochs=25, batch_size=16, learning_rate=0.5, verbose=False)
    end = model.loss(x, y_oh)
    assert end < start


def test_perfect_prediction_gives_near_zero_loss() -> None:
    """Confident correct predictions drive cross-entropy toward zero."""
    model = SoftmaxRegression(2, 2, l2=0.0)
    # Force large, correct logits for a 2-example batch.
    model.W = np.array([[50.0, -50.0], [-50.0, 50.0]])
    x = np.array([[1.0, 0.0], [0.0, 1.0]])
    y_oh = one_hot(np.array([0, 1]), 2)
    assert model.loss(x, y_oh) < 1e-6
