"""Numerical gradient check for the NumPy softmax model.

This is the most important test in the project. It validates that the analytic
backprop gradients returned by :meth:`SoftmaxRegression.loss_and_grads` agree
with finite-difference estimates of the same gradients on a small batch. If the
backprop math is wrong, this test fails -- nothing else can be trusted.

The finite-difference estimate of ``dL/dtheta_i`` uses the symmetric formula::

    (L(theta + eps * e_i) - L(theta - eps * e_i)) / (2 * eps)

which has ``O(eps^2)`` truncation error, far tighter than the one-sided rule.
"""

from __future__ import annotations

import numpy as np
import pytest

from digitrec.data import one_hot
from digitrec.numpy_model import SoftmaxRegression


def _finite_difference(
    func, param: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    """Symmetric finite-difference gradient of ``func`` w.r.t. ``param``.

    ``param`` is mutated in place during probing but restored on exit. ``func``
    must read the current value of ``param`` (it is the model's own array).
    """
    grad = np.zeros_like(param)
    iterator = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
    while not iterator.finished:
        idx = iterator.multi_index
        original = param[idx]

        param[idx] = original + eps
        plus = func()
        param[idx] = original - eps
        minus = func()
        param[idx] = original  # restore

        grad[idx] = (plus - minus) / (2 * eps)
        iterator.iternext()
    return grad


def _relative_error(a: np.ndarray, b: np.ndarray) -> float:
    """Max relative error between two arrays, robust near zero."""
    numerator = np.abs(a - b)
    denominator = np.maximum(1e-8, np.abs(a) + np.abs(b))
    return float(np.max(numerator / denominator))


@pytest.mark.parametrize("l2", [0.0, 0.1])
def test_gradient_check_matches_finite_difference(l2: float) -> None:
    """Analytic dW/db must match symmetric finite differences within tol."""
    rng = np.random.default_rng(42)
    num_features, num_classes, batch = 12, 4, 8

    model = SoftmaxRegression(num_features, num_classes, l2=l2, seed=1)
    # Use non-trivial weights so regularisation gradients are exercised.
    model.W = rng.standard_normal((num_features, num_classes))
    model.b = rng.standard_normal(num_classes)

    x = rng.standard_normal((batch, num_features))
    y = rng.integers(0, num_classes, size=batch)
    y_onehot = one_hot(y, num_classes)

    _, dW, db = model.loss_and_grads(x, y_onehot)

    num_dW = _finite_difference(lambda: model.loss(x, y_onehot), model.W)
    num_db = _finite_difference(lambda: model.loss(x, y_onehot), model.b)

    assert _relative_error(dW, num_dW) < 1e-6, "weight gradient mismatch"
    assert _relative_error(db, num_db) < 1e-6, "bias gradient mismatch"


def test_gradient_check_absolute_closeness() -> None:
    """A stricter absolute check on a tiny, fully deterministic batch."""
    model = SoftmaxRegression(5, 3, l2=0.05, seed=7)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((6, 5))
    y_onehot = one_hot(rng.integers(0, 3, size=6), 3)

    _, dW, db = model.loss_and_grads(x, y_onehot)
    num_dW = _finite_difference(lambda: model.loss(x, y_onehot), model.W)
    num_db = _finite_difference(lambda: model.loss(x, y_onehot), model.b)

    np.testing.assert_allclose(dW, num_dW, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(db, num_db, rtol=1e-5, atol=1e-7)
