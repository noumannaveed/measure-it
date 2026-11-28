"""Pixels to millimetres. Pure OpenCV and numpy, no model needed.

The conversion in scale_mm_per_px is valid only if the object and the reference lie in
the same flat plane and the camera looks straight down on it. Tilt breaks both.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

REFERENCE_PATH = Path(__file__).resolve().parent.parent / "measurement" / "reference.json"


@dataclass
class Rect:
    long_px: float
    short_px: float
    fill: float  # mask area divided by rotated bounding rectangle area; low means occluded or ragged
    box: np.ndarray  # four corner points, for drawing


def load_reference_mm(path=REFERENCE_PATH):
    data = json.loads(Path(path).read_text())
    if data["long_mm"] is None or data["short_mm"] is None:
        raise SystemExit(f"measure the reference object with a calliper and fill in {path}")
    return data["long_mm"], data["short_mm"]


def fit_rect(mask):
    """Smallest rotated rectangle around the largest blob of a boolean mask."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    (_, _), (w, h), _ = rect = cv2.minAreaRect(contour)
    return Rect(max(w, h), min(w, h), float(mask.sum()) / max(w * h, 1e-6), cv2.boxPoints(rect))


def scale_mm_per_px(reference, reference_mm):
    """Millimetres per pixel from the reference, plus how much its two sides disagree.

    Each side of the card gives its own scale. In a flat, face-on scene they match; a tilted
    plane or a card that is partly hidden makes them differ, which is what we refuse on.
    """
    long_mm, short_mm = reference_mm
    from_long = long_mm / reference.long_px
    from_short = short_mm / reference.short_px
    return (from_long + from_short) / 2, abs(from_long / from_short - 1)


def object_size_mm(obj, scale):
    """Width is the shorter side of the object, height the longer."""
    return obj.short_px * scale, obj.long_px * scale
