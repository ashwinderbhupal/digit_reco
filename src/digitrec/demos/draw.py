"""Mouse-driven drawing canvas demo.

Opens a black OpenCV window. The user draws a digit with the left mouse button;
pressing the predict key runs the active model through the MNIST-style
preprocessing pipeline and overlays the prediction and confidence.

Controls
--------
* Left mouse drag : draw
* ``p`` or Space  : predict the current drawing
* ``c``           : clear the canvas
* ``q`` / Esc     : quit
"""

from __future__ import annotations

import cv2
import numpy as np

from ..logging_utils import get_logger
from ..predictor import Predictor
from ..preprocess import preprocess_digit

logger = get_logger(__name__)

_CANVAS = 512  # on-screen drawing resolution (downsampled before inference)
_BRUSH = 18
_WINDOW = "digitrec - draw (p=predict, c=clear, q=quit)"


class _DrawState:
    """Mutable pen state shared with the OpenCV mouse callback."""

    def __init__(self) -> None:
        self.canvas = np.zeros((_CANVAS, _CANVAS), dtype=np.uint8)
        self.drawing = False
        self.last: tuple[int, int] | None = None


def _make_mouse_callback(state: _DrawState):
    """Return an OpenCV mouse callback bound to ``state``."""

    def callback(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            state.drawing = True
            state.last = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and state.drawing:
            if state.last is not None:
                cv2.line(state.canvas, state.last, (x, y), 255, _BRUSH, cv2.LINE_AA)
            state.last = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            state.drawing = False
            state.last = None

    return callback


def _render(canvas: np.ndarray, label: int | None, confidence: float) -> np.ndarray:
    """Compose the BGR display frame with the prediction banner."""
    frame = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    banner = (
        f"Prediction: {label}  ({confidence * 100:.1f}%)"
        if label is not None
        else "Draw a digit, then press 'p'"
    )
    cv2.rectangle(frame, (0, 0), (_CANVAS, 40), (40, 40, 40), -1)
    cv2.putText(
        frame, banner, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
    )
    return frame


def run(predictor: Predictor) -> None:
    """Launch the interactive drawing-canvas loop.

    Args:
        predictor: A loaded :class:`~digitrec.predictor.Predictor`.
    """
    state = _DrawState()
    cv2.namedWindow(_WINDOW)
    cv2.setMouseCallback(_WINDOW, _make_mouse_callback(state))
    logger.info("Drawing demo started using backend=%s", predictor.backend)

    label: int | None = None
    confidence = 0.0
    while True:
        cv2.imshow(_WINDOW, _render(state.canvas, label, confidence))
        key = cv2.waitKey(20) & 0xFF

        if key in (ord("q"), 27):  # q or Esc
            break
        if key == ord("c"):
            state.canvas[:] = 0
            label, confidence = None, 0.0
        elif key in (ord("p"), ord(" ")):
            # The canvas is already white-on-black like MNIST, so invert=False.
            processed = preprocess_digit(state.canvas, invert=False)
            if processed is None:
                logger.info("Canvas is empty; nothing to predict")
                continue
            label, probs = predictor.predict(processed)
            confidence = float(probs[label])
            logger.info("Predicted %d (%.1f%%)", label, confidence * 100)

    cv2.destroyAllWindows()
