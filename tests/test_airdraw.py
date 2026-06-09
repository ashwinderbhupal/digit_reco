"""Unit tests for the air-drawing pointer trackers (no camera required)."""

from __future__ import annotations

import numpy as np

from digitrec.demos.airdraw import ColorTracker, make_tracker


def _green_blob(size: int = 200, center=(120, 80), radius: int = 18) -> np.ndarray:
    """Return a BGR frame with a single bright-green disc on black."""
    frame = np.zeros((size, size, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:size, :size]
    mask = (xx - center[0]) ** 2 + (yy - center[1]) ** 2 <= radius**2
    frame[mask] = (0, 255, 0)  # pure green in BGR
    return frame


def test_color_tracker_locates_blob() -> None:
    """The tracker should report a centre close to the blob's true centre."""
    tracker = ColorTracker(lower=(35, 80, 80), upper=(85, 255, 255))
    found = tracker.find(_green_blob(center=(120, 80)))
    assert found is not None
    x, y = found
    assert abs(x - 120) <= 3
    assert abs(y - 80) <= 3


def test_color_tracker_returns_none_without_target() -> None:
    """An empty (black) frame yields no pointer."""
    tracker = ColorTracker(lower=(35, 80, 80), upper=(85, 255, 255))
    assert tracker.find(np.zeros((200, 200, 3), dtype=np.uint8)) is None


def test_make_tracker_defaults_to_color() -> None:
    """``make_tracker('color', ...)`` returns a usable colour tracker."""
    tracker = make_tracker("color", lower_hsv=(35, 80, 80), upper_hsv=(85, 255, 255))
    assert isinstance(tracker, ColorTracker)
    assert tracker.find(_green_blob()) is not None
