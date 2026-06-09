"""Live webcam digit-recognition demo.

Captures frames from a webcam, isolates the digit inside a centred region of
interest (ROI), runs the MNIST-style preprocessing pipeline, and overlays the
live prediction. Hold a digit written in dark ink on light paper inside the
on-screen box.

Controls
--------
* ``q`` / Esc : quit
* ``f``       : freeze / unfreeze the prediction (useful for screenshots)
"""

from __future__ import annotations

import cv2
import numpy as np

from ..logging_utils import get_logger
from ..predictor import Predictor
from ..preprocess import preprocess_digit

logger = get_logger(__name__)

_WINDOW = "digitrec - webcam (q=quit, f=freeze)"


def _roi_box(frame_shape: tuple[int, ...], fraction: float = 0.5) -> tuple[int, int, int, int]:
    """Return a centred square ROI ``(x0, y0, x1, y1)`` for a frame."""
    h, w = frame_shape[:2]
    side = int(min(h, w) * fraction)
    x0 = (w - side) // 2
    y0 = (h - side) // 2
    return x0, y0, x0 + side, y0 + side


def run(predictor: Predictor, camera_index: int = 0) -> None:
    """Launch the webcam prediction loop.

    Args:
        predictor: A loaded :class:`~digitrec.predictor.Predictor`.
        camera_index: OpenCV camera device index.
    """
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        logger.error("Could not open webcam at index %d", camera_index)
        return

    logger.info("Webcam demo started using backend=%s", predictor.backend)
    frozen = False
    label: int | None = None
    confidence = 0.0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                logger.error("Failed to read frame from webcam")
                break
            frame = cv2.flip(frame, 1)  # mirror for natural interaction
            x0, y0, x1, y1 = _roi_box(frame.shape, fraction=0.5)
            roi = frame[y0:y1, x0:x1]

            if not frozen:
                # Webcam digits are dark ink on light paper -> invert=True.
                processed = preprocess_digit(roi, invert=True)
                if processed is not None:
                    label, probs = predictor.predict(processed)
                    confidence = float(probs[label])
                    # Show the 28x28 model input in the corner for intuition.
                    thumb = cv2.resize(
                        (processed * 255).astype(np.uint8),
                        (112, 112),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    frame[10:122, 10:122] = cv2.cvtColor(thumb, cv2.COLOR_GRAY2BGR)

            cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
            banner = (
                f"Prediction: {label}  ({confidence * 100:.1f}%)"
                if label is not None
                else "Show a digit in the box"
            )
            if frozen:
                banner += "  [FROZEN]"
            cv2.putText(
                frame, banner, (10, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
            )

            cv2.imshow(_WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("f"):
                frozen = not frozen
                logger.info("Prediction %s", "frozen" if frozen else "resumed")
    finally:
        capture.release()
        cv2.destroyAllWindows()
