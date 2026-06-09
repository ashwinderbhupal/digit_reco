"""Air-drawing digit-recognition demo.

Instead of a mouse, the user draws a digit *in the air* by moving a pointer in
front of the webcam. The pointer's path is traced onto a separate black canvas;
pressing the predict key runs that canvas through the MNIST-style preprocessing
pipeline and overlays the prediction.

Two pointer trackers are supported:

* ``color`` (default) -- track a brightly coloured object (a cap, marker tip,
  sticky note) by HSV colour masking. Robust and dependency-free. Tune the
  colour range with ``--calibrate``.
* ``hand`` -- track the tip of the index finger with MediaPipe's hand landmark
  model. Feels more natural but needs ``mediapipe`` installed (and downloads a
  small landmark model on first use). Falls back to ``color`` if unavailable.

Controls
--------
* Move the pointer : draw (when the pen is down)
* Space            : toggle the pen up / down (reposition without drawing)
* ``p`` or Enter   : predict the current canvas
* ``c``            : clear the canvas
* ``d``            : toggle the debug view (the actual 28x28 model input)
* ``q`` / Esc      : quit
"""

from __future__ import annotations

from collections import deque
from typing import Protocol

import cv2
import numpy as np

from ..logging_utils import get_logger
from ..predictor import Predictor
from ..preprocess import preprocess_digit

logger = get_logger(__name__)

_WINDOW = "digitrec - air draw (space=pen, p=predict, c=clear, d=debug, q=quit)"
_BRUSH = 14  # stroke thickness on the full-resolution canvas
_MIN_RADIUS = 6  # ignore colour blobs smaller than this (noise)
_TRAIL_COLOR = (0, 255, 255)  # yellow overlay for the accumulated trail


class PointerTracker(Protocol):
    """Locates a drawing pointer in a BGR frame."""

    def find(self, frame_bgr: np.ndarray) -> tuple[int, int] | None:
        """Return the pointer ``(x, y)`` in pixel coords, or ``None`` if absent."""

    def close(self) -> None:
        """Release any held resources."""


# --------------------------------------------------------------------------- #
# Colour tracker
# --------------------------------------------------------------------------- #
class ColorTracker:
    """Track the largest blob within an HSV colour range.

    Args:
        lower: Inclusive lower HSV bound ``(H, S, V)`` with ``H`` in ``[0, 179]``.
        upper: Inclusive upper HSV bound ``(H, S, V)``.
    """

    def __init__(self, lower: tuple[int, int, int], upper: tuple[int, int, int]) -> None:
        self.lower = np.array(lower, dtype=np.uint8)
        self.upper = np.array(upper, dtype=np.uint8)
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return the cleaned binary colour mask for ``frame_bgr``."""
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower, self.upper)
        # Open then close to drop speckle and fill small holes in the blob.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)
        return mask

    def find(self, frame_bgr: np.ndarray) -> tuple[int, int] | None:
        contours, _ = cv2.findContours(
            self.mask(frame_bgr), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return None
        largest = max(contours, key=cv2.contourArea)
        (x, y), radius = cv2.minEnclosingCircle(largest)
        if radius < _MIN_RADIUS:
            return None
        return int(x), int(y)

    def close(self) -> None:  # noqa: D102 - nothing to release
        pass


# --------------------------------------------------------------------------- #
# Hand (fingertip) tracker -- optional, MediaPipe Tasks API
# --------------------------------------------------------------------------- #
class HandTracker:
    """Track the index-finger tip using MediaPipe's hand landmark model.

    Raises:
        RuntimeError: If MediaPipe (or its landmark model) is unavailable; the
            caller is expected to fall back to :class:`ColorTracker`.
    """

    _INDEX_TIP = 8  # MediaPipe hand landmark index for the index-finger tip.

    def __init__(self) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as exc:  # pragma: no cover - env dependent
            raise RuntimeError("mediapipe is not installed") from exc

        model_path = _ensure_hand_model()
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
        )
        self._mp = mp
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._t = 0

    def find(self, frame_bgr: np.ndarray) -> tuple[int, int] | None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        self._t += 33  # ~30 fps monotonic timestamp (ms) required by VIDEO mode
        result = self._landmarker.detect_for_video(image, self._t)
        if not result.hand_landmarks:
            return None
        tip = result.hand_landmarks[0][self._INDEX_TIP]
        h, w = frame_bgr.shape[:2]
        return int(tip.x * w), int(tip.y * h)

    def close(self) -> None:
        self._landmarker.close()


_HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def _ensure_hand_model() -> "object":
    """Return a path to the hand-landmark model, downloading it if needed."""
    import urllib.request
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    dest = root / "models" / "hand_landmarker.task"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading MediaPipe hand model to %s", dest)
        with urllib.request.urlopen(_HAND_MODEL_URL, timeout=60) as resp:
            dest.write_bytes(resp.read())
    return dest


def make_tracker(
    method: str,
    *,
    lower_hsv: tuple[int, int, int],
    upper_hsv: tuple[int, int, int],
) -> PointerTracker:
    """Build the requested tracker, falling back to colour if hand is unavailable.

    Args:
        method: ``"color"`` or ``"hand"``.
        lower_hsv: Lower HSV bound for the colour tracker.
        upper_hsv: Upper HSV bound for the colour tracker.

    Returns:
        A ready :class:`PointerTracker`.
    """
    if method == "hand":
        try:
            logger.info("Initialising MediaPipe hand tracker ...")
            return HandTracker()
        except Exception as exc:  # noqa: BLE001 - any failure -> colour fallback
            logger.warning("Hand tracking unavailable (%s); using colour tracker", exc)
    return ColorTracker(lower_hsv, upper_hsv)


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def calibrate_color(
    capture: cv2.VideoCapture,
    lower_hsv: tuple[int, int, int],
    upper_hsv: tuple[int, int, int],
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Interactively tune the HSV colour range with on-screen trackbars.

    Hold the coloured object in view and adjust the sliders until only the object
    shows white in the mask. Press ``Enter``/``s`` to accept, ``q`` to keep the
    starting range.

    Returns:
        The chosen ``(lower, upper)`` HSV tuples.
    """
    win = "calibrate (adjust until only the object is white; Enter=accept)"
    cv2.namedWindow(win)
    names = ["H low", "S low", "V low", "H high", "S high", "V high"]
    maxima = [179, 255, 255, 179, 255, 255]
    start = [*lower_hsv, *upper_hsv]
    for name, val, hi in zip(names, start, maxima):
        cv2.createTrackbar(name, win, val, hi, lambda _v: None)

    chosen = (lower_hsv, upper_hsv)
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        vals = [cv2.getTrackbarPos(n, win) for n in names]
        lower = (vals[0], vals[1], vals[2])
        upper = (vals[3], vals[4], vals[5])
        mask = ColorTracker(lower, upper).mask(frame)
        preview = cv2.bitwise_and(frame, frame, mask=mask)
        cv2.imshow(win, np.hstack([frame, preview]))
        key = cv2.waitKey(20) & 0xFF
        if key in (ord("s"), 13):  # s or Enter
            chosen = (lower, upper)
            break
        if key in (ord("q"), 27):
            break
    cv2.destroyWindow(win)
    logger.info("Calibrated HSV range: lower=%s upper=%s", *chosen)
    return chosen


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def _debug_panel(processed: np.ndarray | None, height: int) -> np.ndarray:
    """Render the 28x28 model input upscaled to ``height`` px for inspection."""
    side = min(height, 280)
    if processed is None:
        panel = np.zeros((side, side), dtype=np.uint8)
        img = cv2.cvtColor(panel, cv2.COLOR_GRAY2BGR)
        cv2.putText(img, "no digit", (10, side // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    else:
        big = cv2.resize((processed * 255).astype(np.uint8), (side, side),
                         interpolation=cv2.INTER_NEAREST)
        img = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
        cv2.putText(img, "model input 28x28", (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    # Pad to the full frame height so it stacks cleanly beside the feed.
    if img.shape[0] < height:
        pad = np.zeros((height - img.shape[0], img.shape[1], 3), dtype=np.uint8)
        img = np.vstack([img, pad])
    return img


def _compose(
    frame: np.ndarray,
    canvas: np.ndarray,
    point: tuple[int, int] | None,
    pen_down: bool,
    label: int | None,
    confidence: float,
) -> np.ndarray:
    """Overlay the trail, pointer, and prediction banner on the live frame."""
    display = frame.copy()
    display[canvas > 0] = _TRAIL_COLOR
    if point is not None:
        colour = (0, 0, 255) if pen_down else (200, 200, 200)
        cv2.circle(display, point, 9, colour, 2)

    banner = (
        f"Prediction: {label}  ({confidence * 100:.1f}%)"
        if label is not None
        else "Draw a digit in the air, then press 'p'"
    )
    pen = "PEN DOWN" if pen_down else "pen up"
    cv2.rectangle(display, (0, 0), (display.shape[1], 36), (40, 40, 40), -1)
    cv2.putText(display, banner, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(display, pen, (display.shape[1] - 130, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 0) if pen_down else (160, 160, 160), 2)
    return display


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def run(
    predictor: Predictor,
    *,
    tracker: PointerTracker,
    camera_index: int = 0,
) -> None:
    """Launch the air-drawing loop.

    Args:
        predictor: A loaded :class:`~digitrec.predictor.Predictor`.
        tracker: The pointer tracker (see :func:`make_tracker`).
        camera_index: OpenCV camera device index.
    """
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        logger.error("Could not open webcam at index %d", camera_index)
        return

    ok, frame = capture.read()
    if not ok:
        logger.error("Failed to read from webcam")
        capture.release()
        return
    h, w = frame.shape[:2]
    canvas = np.zeros((h, w), dtype=np.uint8)

    logger.info("Air-drawing demo started using backend=%s", predictor.backend)
    recent: deque[tuple[int, int] | None] = deque(maxlen=2)
    pen_down = True
    show_debug = False
    label: int | None = None
    confidence = 0.0
    processed: np.ndarray | None = None

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                logger.error("Failed to read frame from webcam")
                break
            frame = cv2.flip(frame, 1)  # mirror for natural interaction

            point = tracker.find(frame)
            recent.append(point)
            if pen_down and point is not None and recent[0] is not None:
                cv2.line(canvas, recent[0], point, 255, _BRUSH, cv2.LINE_AA)

            display = _compose(frame, canvas, point, pen_down, label, confidence)
            if show_debug:
                display = np.hstack([display, _debug_panel(processed, h)])
            cv2.imshow(_WINDOW, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                pen_down = not pen_down
                recent.clear()  # avoid connecting across the lift
                logger.info("Pen %s", "down" if pen_down else "up")
            elif key == ord("c"):
                canvas[:] = 0
                label, confidence, processed = None, 0.0, None
            elif key == ord("d"):
                show_debug = not show_debug
            elif key in (ord("p"), 13):  # p or Enter
                # The trail is a clean white-on-black drawing: treat it as binary,
                # thicken slightly, and soften to match MNIST stroke style.
                processed = preprocess_digit(
                    canvas, already_binary=True, dilate_iterations=1, blur_sigma=1.0
                )
                if processed is None:
                    logger.info("Canvas is empty; nothing to predict")
                    continue
                label, probs = predictor.predict(processed)
                confidence = float(probs[label])
                logger.info("Predicted %d (%.1f%%)", label, confidence * 100)
    finally:
        tracker.close()
        capture.release()
        cv2.destroyAllWindows()
