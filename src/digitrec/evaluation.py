"""Shared evaluation utilities: accuracy, confusion matrix, precision/recall.

The metrics here are framework-agnostic. They operate on integer label arrays
so that the NumPy model and the PyTorch models can be compared on an identical
footing. Confusion matrix and per-class precision/recall are computed from
scratch with NumPy (no sklearn dependency at runtime).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .data import NUM_CLASSES
from .logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class ClassificationReport:
    """Container for a single model's evaluation results.

    Attributes:
        name: Human-readable model name.
        accuracy: Overall fraction of correct predictions.
        confusion: Confusion matrix of shape ``(C, C)`` as nested lists, where
            ``confusion[t][p]`` counts true-class ``t`` predicted as ``p``.
        precision: Per-class precision.
        recall: Per-class recall.
        f1: Per-class F1 score.
        support: Per-class number of true examples.
    """

    name: str
    accuracy: float
    confusion: list[list[int]]
    precision: list[float]
    recall: list[float]
    f1: list[float]
    support: list[int]
    macro_f1: float = field(default=0.0)

    def to_dict(self) -> dict:
        """Return a JSON-serialisable dictionary representation."""
        return asdict(self)


def confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = NUM_CLASSES
) -> np.ndarray:
    """Compute a confusion matrix with rows=true, cols=predicted.

    Args:
        y_true: Integer ground-truth labels of shape ``(N,)``.
        y_pred: Integer predicted labels of shape ``(N,)``.
        num_classes: Number of classes.

    Returns:
        Integer matrix of shape ``(num_classes, num_classes)``.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    # np.add.at performs an unbuffered scatter-add, counting each (t, p) pair.
    np.add.at(matrix, (y_true, y_pred), 1)
    return matrix


def precision_recall_f1(
    confusion: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Derive per-class precision, recall, F1, and support from a confusion matrix.

    Args:
        confusion: Confusion matrix of shape ``(C, C)`` (true x predicted).

    Returns:
        Tuple ``(precision, recall, f1, support)``, each of shape ``(C,)``.
    """
    true_positive = np.diag(confusion).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)  # column sums
    actual = confusion.sum(axis=1).astype(np.float64)  # row sums

    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, true_positive / predicted, 0.0)
        recall = np.where(actual > 0, true_positive / actual, 0.0)
        denom = precision + recall
        f1 = np.where(denom > 0, 2 * precision * recall / denom, 0.0)

    return precision, recall, f1, actual.astype(np.int64)


def evaluate_predictions(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> ClassificationReport:
    """Build a :class:`ClassificationReport` from labels and predictions.

    Args:
        name: Model name for the report.
        y_true: Integer ground-truth labels.
        y_pred: Integer predicted labels.
        num_classes: Number of classes.

    Returns:
        A populated :class:`ClassificationReport`.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    accuracy = float(np.mean(y_true == y_pred))
    matrix = confusion_matrix(y_true, y_pred, num_classes)
    precision, recall, f1, support = precision_recall_f1(matrix)

    report = ClassificationReport(
        name=name,
        accuracy=accuracy,
        confusion=matrix.tolist(),
        precision=precision.tolist(),
        recall=recall.tolist(),
        f1=f1.tolist(),
        support=support.tolist(),
        macro_f1=float(np.mean(f1)),
    )
    logger.info("%s: accuracy=%.4f macro_f1=%.4f", name, accuracy, report.macro_f1)
    return report


def format_report(report: ClassificationReport) -> str:
    """Render a report as a human-readable multi-line string."""
    lines = [
        f"Model: {report.name}",
        f"Accuracy: {report.accuracy:.4f}   Macro-F1: {report.macro_f1:.4f}",
        "",
        f"{'class':>5} {'precision':>10} {'recall':>10} {'f1':>10} {'support':>8}",
    ]
    for cls in range(len(report.precision)):
        lines.append(
            f"{cls:>5} {report.precision[cls]:>10.4f} "
            f"{report.recall[cls]:>10.4f} {report.f1[cls]:>10.4f} "
            f"{report.support[cls]:>8d}"
        )
    lines.append("")
    lines.append("Confusion matrix (rows=true, cols=predicted):")
    header = "      " + " ".join(f"{c:>5}" for c in range(len(report.confusion)))
    lines.append(header)
    for true_cls, row in enumerate(report.confusion):
        lines.append(f"{true_cls:>5} " + " ".join(f"{v:>5}" for v in row))
    return "\n".join(lines)


def save_reports(
    reports: list[ClassificationReport], path: Path | str
) -> None:
    """Write a list of reports to disk as JSON and a pretty-printed ``.txt``.

    Args:
        reports: Reports to serialise.
        path: Destination ``.json`` path; a sibling ``.txt`` is also written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {report.name: report.to_dict() for report in reports}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    txt_path = path.with_suffix(".txt")
    blocks = [format_report(report) for report in reports]
    txt_path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    logger.info("Saved evaluation results to %s and %s", path, txt_path)
