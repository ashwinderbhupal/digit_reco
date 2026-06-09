"""Softmax regression (multinomial logistic regression) implemented in NumPy.

This module is the centrepiece of the project. It contains a hand-derived,
fully vectorised implementation of:

* a numerically stable softmax (row-max subtraction before exponentiation),
* the cross-entropy loss with optional L2 weight decay,
* the analytic backprop gradients ``dL/dW`` and ``dL/db``,
* mini-batch gradient descent with configurable learning rate and momentum.

The math
--------
For an example ``x`` (row vector of ``D`` features), weights ``W`` of shape
``(D, C)`` and bias ``b`` of shape ``(C,)`` the model computes logits and class
probabilities::

    z = x @ W + b                      # shape (C,)
    p_k = softmax(z)_k = e^{z_k} / sum_j e^{z_j}

The averaged cross-entropy loss over a batch of ``N`` examples with one-hot
targets ``Y`` plus L2 regularisation on the weights is::

    L = -(1/N) * sum_i sum_k Y_ik log p_ik  +  (lambda / 2) * ||W||_F^2

A clean derivative falls out of the softmax + cross-entropy pairing::

    dL/dz_i = (p_i - Y_i) / N
    dL/dW   = X^T @ (P - Y) / N  +  lambda * W
    dL/db   = sum_i (p_i - Y_i) / N
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .data import NUM_CLASSES, NUM_PIXELS, one_hot
from .logging_utils import get_logger

logger = get_logger(__name__)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Compute a numerically stable row-wise softmax.

    The maximum logit in each row is subtracted before exponentiation. This is
    mathematically identical to the naive softmax (the constant cancels in the
    ratio) but avoids ``exp`` overflow for large logits and underflow-to-zero
    denominators.

    Args:
        logits: Array of shape ``(N, C)`` (or ``(C,)`` for a single example).

    Returns:
        Probabilities of the same shape, each row summing to 1.
    """
    logits = np.atleast_2d(logits)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


class SoftmaxRegression:
    """Multinomial logistic regression trained with mini-batch SGD + momentum.

    Attributes:
        W: Weight matrix of shape ``(num_features, num_classes)``.
        b: Bias vector of shape ``(num_classes,)``.
        l2: L2 regularisation strength (weight decay), applied to ``W`` only.
        history: Per-epoch training/validation metrics collected during
            :meth:`fit`.
    """

    def __init__(
        self,
        num_features: int = NUM_PIXELS,
        num_classes: int = NUM_CLASSES,
        *,
        l2: float = 0.0,
        seed: int = 0,
    ) -> None:
        """Initialise weights with small Gaussian noise and zero biases.

        Args:
            num_features: Input dimensionality (784 for flattened MNIST).
            num_classes: Number of output classes (10 for digits).
            l2: L2 regularisation strength.
            seed: Seed for the weight-initialisation RNG.
        """
        rng = np.random.default_rng(seed)
        self.num_features = num_features
        self.num_classes = num_classes
        self.l2 = float(l2)
        # 0.01-scaled init keeps initial logits small and softmax near-uniform.
        self.W: np.ndarray = (0.01 * rng.standard_normal((num_features, num_classes))).astype(np.float64)
        self.b: np.ndarray = np.zeros(num_classes, dtype=np.float64)
        # Momentum velocity buffers.
        self._vW: np.ndarray = np.zeros_like(self.W)
        self._vb: np.ndarray = np.zeros_like(self.b)
        self.history: dict[str, list[float]] = {}

    # ------------------------------------------------------------------ #
    # Forward pass
    # ------------------------------------------------------------------ #
    def logits(self, x: np.ndarray) -> np.ndarray:
        """Return raw class scores ``x @ W + b`` of shape ``(N, C)``."""
        return np.atleast_2d(x) @ self.W + self.b

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Return class probabilities of shape ``(N, C)`` for inputs ``x``."""
        return softmax(self.logits(x))

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return the most likely class label for each input row."""
        return np.argmax(self.logits(x), axis=1)

    # ------------------------------------------------------------------ #
    # Loss and gradients
    # ------------------------------------------------------------------ #
    def loss(self, x: np.ndarray, y_onehot: np.ndarray) -> float:
        """Compute the regularised mean cross-entropy loss.

        Args:
            x: Input batch of shape ``(N, D)``.
            y_onehot: One-hot targets of shape ``(N, C)``.

        Returns:
            Scalar loss value.
        """
        probs = self.predict_proba(x)
        n = x.shape[0]
        # Clip to avoid log(0); 1e-12 is far below float64 resolution concerns.
        log_likelihood = -np.sum(y_onehot * np.log(probs + 1e-12)) / n
        reg = 0.5 * self.l2 * np.sum(self.W * self.W)
        return float(log_likelihood + reg)

    def loss_and_grads(
        self, x: np.ndarray, y_onehot: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Compute loss and analytic gradients for a batch in one pass.

        Args:
            x: Input batch of shape ``(N, D)``.
            y_onehot: One-hot targets of shape ``(N, C)``.

        Returns:
            Tuple ``(loss, dW, db)`` where ``dW`` has shape ``(D, C)`` and
            ``db`` has shape ``(C,)``.
        """
        x = np.atleast_2d(x)
        n = x.shape[0]
        probs = self.predict_proba(x)

        log_likelihood = -np.sum(y_onehot * np.log(probs + 1e-12)) / n
        reg = 0.5 * self.l2 * np.sum(self.W * self.W)
        loss = float(log_likelihood + reg)

        # dL/dz = (P - Y) / N is the elegant softmax+cross-entropy gradient.
        dz = (probs - y_onehot) / n
        dW = x.T @ dz + self.l2 * self.W
        db = np.sum(dz, axis=0)
        return loss, dW, db

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        epochs: int = 30,
        batch_size: int = 128,
        learning_rate: float = 0.5,
        momentum: float = 0.9,
        lr_decay: float = 1.0,
        seed: int = 0,
        verbose: bool = True,
    ) -> dict[str, list[float]]:
        """Train with mini-batch gradient descent and (heavy-ball) momentum.

        The velocity update is ``v <- momentum * v - lr * grad`` and the
        parameter step is ``theta <- theta + v``.

        Args:
            x: Training inputs of shape ``(N, D)``.
            y: Integer training labels of shape ``(N,)``.
            x_val: Optional validation inputs for per-epoch accuracy logging.
            y_val: Optional validation labels.
            epochs: Number of passes over the training set.
            batch_size: Mini-batch size.
            learning_rate: Initial step size.
            momentum: Momentum coefficient in ``[0, 1)``.
            lr_decay: Multiplicative LR decay applied at the end of each epoch.
            seed: Seed controlling per-epoch shuffling.
            verbose: If ``True`` log per-epoch metrics.

        Returns:
            The :attr:`history` dictionary of recorded metrics.
        """
        y = np.asarray(y, dtype=np.int64)
        y_onehot = one_hot(y, self.num_classes)
        n = x.shape[0]
        rng = np.random.default_rng(seed)
        lr = learning_rate

        history: dict[str, list[float]] = {
            "train_loss": [],
            "train_acc": [],
            "val_acc": [],
            "lr": [],
        }

        for epoch in range(1, epochs + 1):
            perm = rng.permutation(n)
            x_shuf = x[perm]
            y_shuf = y_onehot[perm]

            epoch_loss = 0.0
            num_batches = 0
            for start in range(0, n, batch_size):
                xb = x_shuf[start : start + batch_size]
                yb = y_shuf[start : start + batch_size]
                batch_loss, dW, db = self.loss_and_grads(xb, yb)

                # Heavy-ball momentum update.
                self._vW = momentum * self._vW - lr * dW
                self._vb = momentum * self._vb - lr * db
                self.W += self._vW
                self.b += self._vb

                epoch_loss += batch_loss
                num_batches += 1

            epoch_loss /= max(num_batches, 1)
            train_acc = float(np.mean(self.predict(x) == y))
            history["train_loss"].append(epoch_loss)
            history["train_acc"].append(train_acc)
            history["lr"].append(lr)

            val_acc = float("nan")
            if x_val is not None and y_val is not None:
                val_acc = float(np.mean(self.predict(x_val) == np.asarray(y_val)))
            history["val_acc"].append(val_acc)

            if verbose:
                msg = (
                    f"epoch {epoch:3d}/{epochs} | loss {epoch_loss:.4f} | "
                    f"train_acc {train_acc:.4f}"
                )
                if x_val is not None:
                    msg += f" | val_acc {val_acc:.4f}"
                msg += f" | lr {lr:.4g}"
                logger.info(msg)

            lr *= lr_decay

        self.history = history
        return history

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: Path | str) -> None:
        """Serialise weights and hyperparameters to a ``.npz`` file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            W=self.W,
            b=self.b,
            l2=np.array(self.l2),
            num_features=np.array(self.num_features),
            num_classes=np.array(self.num_classes),
        )
        logger.info("Saved NumPy model to %s", path)

    @classmethod
    def load(cls, path: Path | str) -> "SoftmaxRegression":
        """Load a model previously written by :meth:`save`."""
        path = Path(path)
        with np.load(path) as npz:
            model = cls(
                num_features=int(npz["num_features"]),
                num_classes=int(npz["num_classes"]),
                l2=float(npz["l2"]),
            )
            model.W = npz["W"].astype(np.float64)
            model.b = npz["b"].astype(np.float64)
        model._vW = np.zeros_like(model.W)
        model._vb = np.zeros_like(model.b)
        logger.info("Loaded NumPy model from %s", path)
        return model
