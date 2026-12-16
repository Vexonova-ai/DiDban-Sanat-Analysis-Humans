"""Rank valid source observations without changing their provenance."""

import math
from numbers import Integral

import cv2
import numpy as np

from src.core.schemas import TrackedPerson


class QualitySelector:
    """Combine log sharpness and crop area; penalize known border contact.

    The shared observation lacks the original frame size, so only top/left
    border contact can be inferred. This is a quality heuristic, not a
    full-body visibility classifier. Thresholds require video calibration.
    """

    def __init__(self, min_pixels: int = 64, min_sharpness: float = 0.0) -> None:
        if isinstance(min_pixels, bool) or not isinstance(min_pixels, Integral) or min_pixels < 1:
            raise ValueError("min_pixels must be a positive integer")
        if not math.isfinite(min_sharpness) or min_sharpness < 0:
            raise ValueError("min_sharpness must be finite and nonnegative")
        self.min_pixels = min_pixels
        self.min_sharpness = min_sharpness

    def score(self, person: TrackedPerson) -> float | None:
        """Return a quality score, or None for an invalid/undersized observation."""
        crop = person.crop
        if (
            not isinstance(crop, np.ndarray)
            or crop.dtype != np.uint8
            or crop.ndim != 3
            or crop.shape[2] != 3
            or not crop.size
        ):
            return None
        if len(person.bbox) != 4 or any(
            isinstance(v, bool) or not isinstance(v, Integral) for v in person.bbox
        ):
            return None
        x1, y1, x2, y2 = person.bbox
        h, w = crop.shape[:2]
        if x1 < 0 or y1 < 0 or (y2 - y1, x2 - x1) != (h, w) or h * w < self.min_pixels:
            return None
        sharpness = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        if sharpness < self.min_sharpness:
            return None
        penalty = 0.5 if x1 == 0 or y1 == 0 else 1.0
        return penalty * (math.log1p(sharpness) + 0.25 * math.log1p(h * w))

    def select(self, observations: list[TrackedPerson]) -> TrackedPerson:
        """Return the best complete observation; ties retain the earliest input."""
        scored = [(self.score(person), person) for person in observations]
        valid = [(score, person) for score, person in scored if score is not None]
        if not valid:
            raise ValueError("No valid observations to select")
        return max(valid, key=lambda item: item[0])[1]
