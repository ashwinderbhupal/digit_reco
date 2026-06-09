"""PyTorch baselines used to benchmark the from-scratch NumPy model.

Two models are provided:

* :class:`TorchSoftmax` -- a single ``nn.Linear`` layer trained with
  cross-entropy. This is the framework equivalent of the NumPy model and should
  reach comparable accuracy, validating the hand-rolled implementation.
* :class:`SmallCNN` -- a compact convolutional network that demonstrates how
  much accuracy a non-linear model buys on the same data.

A small training helper, :func:`train_torch_model`, runs mini-batch SGD/Adam and
returns the trained model. ``predict`` helpers expose an integer-label interface
matching the NumPy model so :mod:`digitrec.evaluation` can treat all models
uniformly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import IMAGE_SIZE, NUM_CLASSES, NUM_PIXELS
from .logging_utils import get_logger

logger = get_logger(__name__)


class TorchSoftmax(nn.Module):
    """Linear softmax classifier: the PyTorch twin of the NumPy model."""

    def __init__(
        self, num_features: int = NUM_PIXELS, num_classes: int = NUM_CLASSES
    ) -> None:
        """Create a single fully-connected layer mapping features to classes."""
        super().__init__()
        self.linear = nn.Linear(num_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape ``(N, num_classes)``."""
        return self.linear(torch.flatten(x, start_dim=1))


class SmallCNN(nn.Module):
    """A compact 2-conv-layer CNN for a stronger accuracy baseline."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        """Build the convolutional feature extractor and classifier head."""
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 28 -> 14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14 -> 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits for a batch of ``(N, 1, 28, 28)`` images."""
        return self.classifier(self.features(x))


def _as_image_tensor(x: np.ndarray, conv: bool) -> torch.Tensor:
    """Convert a NumPy batch to a float tensor shaped for the target model."""
    tensor = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    if conv:
        if tensor.ndim == 2:  # (N, 784) -> (N, 1, 28, 28)
            tensor = tensor.view(-1, 1, IMAGE_SIZE, IMAGE_SIZE)
    else:
        tensor = torch.flatten(tensor, start_dim=1)
    return tensor


def train_torch_model(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    x_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    epochs: int = 10,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    optimizer: str = "adam",
    device: str | None = None,
    seed: int = 0,
) -> nn.Module:
    """Train a PyTorch model with cross-entropy loss.

    Args:
        model: The module to train (modified in place and returned).
        x_train: Training inputs ``(N, 784)`` or ``(N, 1, 28, 28)``.
        y_train: Integer labels ``(N,)``.
        x_val: Optional validation inputs.
        y_val: Optional validation labels.
        epochs: Number of epochs.
        batch_size: Mini-batch size.
        learning_rate: Optimiser learning rate.
        weight_decay: L2 weight decay.
        optimizer: ``"adam"`` or ``"sgd"``.
        device: Torch device string; auto-selected if ``None``.
        seed: RNG seed for reproducible shuffling/initialisation.

    Returns:
        The trained model (on CPU).
    """
    torch.manual_seed(seed)
    device_t = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = model.to(device_t)
    is_conv = isinstance(model, SmallCNN)

    x_tensor = _as_image_tensor(x_train, is_conv)
    y_tensor = torch.as_tensor(np.asarray(y_train), dtype=torch.long)
    loader = DataLoader(
        TensorDataset(x_tensor, y_tensor),
        batch_size=batch_size,
        shuffle=True,
    )

    criterion = nn.CrossEntropyLoss()
    if optimizer == "adam":
        opt = torch.optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
    else:
        opt = torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=0.9,
            weight_decay=weight_decay,
        )

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device_t), yb.to(device_t)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
            running += loss.item() * xb.size(0)
        running /= len(loader.dataset)

        msg = f"epoch {epoch:3d}/{epochs} | loss {running:.4f}"
        if x_val is not None and y_val is not None:
            val_acc = torch_accuracy(model, x_val, y_val, device=str(device_t))
            msg += f" | val_acc {val_acc:.4f}"
        logger.info(msg)

    return model.to("cpu")


@torch.no_grad()
def torch_predict(
    model: nn.Module, x: np.ndarray, *, device: str | None = None, batch_size: int = 1024
) -> np.ndarray:
    """Return integer predictions for ``x`` as a NumPy array.

    Args:
        model: A trained model.
        x: Inputs as a NumPy batch.
        device: Torch device string; auto-selected if ``None``.
        batch_size: Inference batch size.

    Returns:
        Integer label array of shape ``(N,)``.
    """
    device_t = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = model.to(device_t).eval()
    is_conv = isinstance(model, SmallCNN)
    tensor = _as_image_tensor(x, is_conv)

    preds: list[np.ndarray] = []
    for start in range(0, tensor.shape[0], batch_size):
        chunk = tensor[start : start + batch_size].to(device_t)
        logits = model(chunk)
        preds.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds) if preds else np.empty((0,), dtype=np.int64)


def torch_accuracy(
    model: nn.Module, x: np.ndarray, y: np.ndarray, *, device: str | None = None
) -> float:
    """Compute classification accuracy of ``model`` on ``(x, y)``."""
    preds = torch_predict(model, x, device=device)
    return float(np.mean(preds == np.asarray(y)))


def save_torch_model(model: nn.Module, path: Path | str) -> None:
    """Save a model's ``state_dict`` to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    logger.info("Saved Torch model to %s", path)


def load_torch_model(model: nn.Module, path: Path | str) -> nn.Module:
    """Load a ``state_dict`` from ``path`` into ``model`` and return it."""
    state = torch.load(Path(path), map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    logger.info("Loaded Torch model from %s", path)
    return model
