"""A thin inference wrapper unifying the NumPy and PyTorch models.

The demos and CLI should not care which backend produced a prediction. This
module loads whichever model was requested and exposes a single
:meth:`Predictor.predict` method taking a normalised 28x28 image and returning a
``(label, probabilities)`` pair.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .logging_utils import get_logger
from .numpy_model import SoftmaxRegression, softmax
from .preprocess import to_model_input

logger = get_logger(__name__)


class Predictor:
    """Backend-agnostic single-image classifier.

    Args:
        backend: ``"numpy"``, ``"torch-softmax"`` or ``"torch-cnn"``.
        model: The loaded model object (a :class:`SoftmaxRegression` or an
            ``nn.Module``).
    """

    def __init__(self, backend: str, model: object) -> None:
        self.backend = backend
        self.model = model
        self._is_conv = backend == "torch-cnn"

    @classmethod
    def from_path(cls, backend: str, path: Path | str) -> "Predictor":
        """Load a predictor of the given backend from a weights file.

        Args:
            backend: One of ``"numpy"``, ``"torch-softmax"``, ``"torch-cnn"``.
            path: Path to the saved weights (``.npz`` for numpy, ``.pt`` for
                torch).

        Returns:
            A ready-to-use :class:`Predictor`.
        """
        if backend == "numpy":
            return cls(backend, SoftmaxRegression.load(path))

        # Import torch lazily so the numpy-only path needs no torch at runtime.
        from .torch_models import SmallCNN, TorchSoftmax, load_torch_model

        net = SmallCNN() if backend == "torch-cnn" else TorchSoftmax()
        return cls(backend, load_torch_model(net, path))

    def predict(self, image28: np.ndarray) -> tuple[int, np.ndarray]:
        """Predict the digit class of a normalised 28x28 image.

        Args:
            image28: ``(28, 28)`` ``float32`` array in ``[0, 1]``.

        Returns:
            Tuple ``(label, probabilities)`` where ``probabilities`` is a length
            10 array summing to 1.
        """
        batch = to_model_input(image28, flatten=not self._is_conv)
        if self.backend == "numpy":
            assert isinstance(self.model, SoftmaxRegression)
            probs = self.model.predict_proba(batch)[0]
        else:
            import torch

            with torch.no_grad():
                logits = self.model(torch.as_tensor(batch, dtype=torch.float32))
            probs = softmax(logits.numpy())[0]
        return int(np.argmax(probs)), probs
