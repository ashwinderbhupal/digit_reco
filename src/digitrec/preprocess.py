"""Convert arbitrary digit images into MNIST-compatible 28x28 tensors.

The MNIST preprocessing pipeline matters more for live accuracy than the model
itself. A naive ``cv2.resize(img, (28, 28))`` ignores two properties baked into
MNIST during its creation:

1. Each digit is scaled so its bounding box fits inside a **20x20** box.
2. The 20x20 digit is then placed in a 28x28 field, translated so that its
   **centre of mass** lies at the image centre (pixel 13.5, 13.5).

Replicating these steps is what closes the train/serve gap for the drawing and
webcam demos. The functions here are pure NumPy/OpenCV and are unit-tested.
"""

from __future__ import annotations

import cv2
import numpy as np

from .data import IMAGE_SIZE
from .logging_utils import get_logger

logger = get_logger(__name__)

_INNER_BOX = 20  # MNIST digits are normalised to fit a 20x20 box.


def _largest_contour_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return ``(x, y, w, h)`` of the largest foreground contour, or ``None``."""
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) <= 0:
        return None
    return cv2.boundingRect(largest)


def center_of_mass_shift(image: np.ndarray) -> np.ndarray:
    """Translate a 28x28 image so its intensity centre of mass is centred.

    Args:
        image: Grayscale ``float`` array of shape ``(28, 28)`` with the digit in
            white (high values) on a black background.

    Returns:
        The shifted image, same shape and dtype family (float32).
    """
    if image.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"expected {(IMAGE_SIZE, IMAGE_SIZE)}, got {image.shape}")

    image = image.astype(np.float32)
    total = image.sum()
    if total <= 0:
        return image

    rows = np.arange(IMAGE_SIZE)
    cols = np.arange(IMAGE_SIZE)
    com_y = float((image.sum(axis=1) @ rows) / total)
    com_x = float((image.sum(axis=0) @ cols) / total)

    # Target the geometric centre (index 13.5 for a 28-pixel axis).
    shift_x = (IMAGE_SIZE - 1) / 2.0 - com_x
    shift_y = (IMAGE_SIZE - 1) / 2.0 - com_y

    matrix = np.array([[1, 0, shift_x], [0, 1, shift_y]], dtype=np.float32)
    shifted = cv2.warpAffine(
        image,
        matrix,
        (IMAGE_SIZE, IMAGE_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return shifted


def preprocess_digit(
    image: np.ndarray,
    *,
    invert: bool = True,
    already_binary: bool = False,
    adaptive: bool = False,
    dilate_iterations: int = 0,
    blur_sigma: float = 0.0,
) -> np.ndarray | None:
    """Turn a raw digit image into a normalised 28x28 ``float32`` array.

    The pipeline is: grayscale -> threshold (Otsu or adaptive, white-on-black) ->
    optional stroke dilation -> largest-contour bounding box -> aspect-preserving
    resize into a 20x20 box -> paste into 28x28 -> centre by centre of mass ->
    optional Gaussian blur. The output matches MNIST's ``[0, 1]`` white-on-black
    format.

    Args:
        image: Input image. May be color ``(H, W, 3)`` or grayscale ``(H, W)``.
        invert: If ``True`` invert intensities after thresholding. Use this when
            the source is dark-digit-on-light-paper (webcam); the drawing canvas
            already provides white-on-black and passes ``invert=False``.
        already_binary: If ``True`` skip thresholding and treat non-zero pixels as
            foreground (useful for synthetic canvases like the air-drawing trail).
        adaptive: If ``True`` use Gaussian adaptive thresholding instead of a
            single global Otsu cutoff, then clean the mask with a morphological
            open + close. This recovers faint or unevenly-lit strokes (e.g. a
            thin pencil digit on off-white paper) that a global threshold drops.
        dilate_iterations: If ``> 0`` thicken the foreground strokes with a 3x3
            dilation before normalisation. Air-drawn trails and thin pencil
            strokes are often thinner than an MNIST pen stroke; thickening them
            closes the train/serve gap.
        blur_sigma: If ``> 0`` apply a Gaussian blur (this ``sigma``) to the final
            28x28 image, softening hard edges to mimic MNIST's anti-aliased
            strokes. ``0`` leaves the image untouched.

    Returns:
        A ``(28, 28)`` ``float32`` array in ``[0, 1]``, or ``None`` if no digit
        (no foreground pixels) was found.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    gray = gray.astype(np.uint8)

    if already_binary:
        mask = (gray > 0).astype(np.uint8) * 255
    elif adaptive:
        # Adaptive thresholding compares each pixel to its local neighbourhood,
        # so a faint stroke that is only slightly darker than the paper around it
        # still registers -- unlike a single global Otsu cutoff that keeps just
        # the darkest fragment under low contrast or uneven light.
        flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        block = max(11, (min(gray.shape) // 8) | 1)  # odd window, scales w/ image
        mask = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, flag, block, 10
        )
        # Adaptive masks also flag fine texture/edges: open to drop speckle, then
        # close to reconnect a thin stroke that got broken into pieces.
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    else:
        # Otsu finds a data-driven threshold; THRESH_BINARY_INV makes the dark
        # ink the foreground when scanning paper, then optional invert restores
        # white-on-black depending on the source.
        flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        _, mask = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)

    if dilate_iterations > 0:
        # Thicken thin strokes (e.g. an air-drawn trail) towards MNIST pen width.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.dilate(mask, kernel, iterations=dilate_iterations)

    bbox = _largest_contour_bbox(mask)
    if bbox is None:
        return None
    x, y, w, h = bbox
    digit = mask[y : y + h, x : x + w]

    # Scale the longer side to 20 px, preserving aspect ratio.
    if w >= h:
        new_w = _INNER_BOX
        new_h = max(1, int(round(h * _INNER_BOX / w)))
    else:
        new_h = _INNER_BOX
        new_w = max(1, int(round(w * _INNER_BOX / h)))
    resized = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Paste into the centre of a 28x28 canvas, then refine via centre of mass.
    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    off_x = (IMAGE_SIZE - new_w) // 2
    off_y = (IMAGE_SIZE - new_h) // 2
    canvas[off_y : off_y + new_h, off_x : off_x + new_w] = resized.astype(np.float32)

    centered = center_of_mass_shift(canvas)

    if blur_sigma > 0:
        # A light blur anti-aliases the strokes so live input looks like the
        # soft-edged MNIST training digits rather than hard binary blobs.
        centered = cv2.GaussianBlur(centered, (0, 0), sigmaX=blur_sigma)

    centered = np.clip(centered / 255.0, 0.0, 1.0)
    return centered.astype(np.float32)


def to_model_input(image28: np.ndarray, *, flatten: bool = True) -> np.ndarray:
    """Shape a normalised 28x28 image into a model-ready batch of size 1.

    Args:
        image28: A ``(28, 28)`` ``float32`` array in ``[0, 1]``.
        flatten: If ``True`` return shape ``(1, 784)`` for the linear models;
            otherwise ``(1, 1, 28, 28)`` for the CNN.

    Returns:
        A batch array with a leading singleton dimension.
    """
    if flatten:
        return image28.reshape(1, -1).astype(np.float32)
    return image28.reshape(1, 1, IMAGE_SIZE, IMAGE_SIZE).astype(np.float32)
