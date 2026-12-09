"""Validate original-frame inputs without resizing or changing ownership."""

import math

import numpy as np

from src.core.exceptions import InvalidFrameError
from src.core.schemas import FrameData


class FramePreprocessor:
    """Check the shared BGR image contract while preserving coordinates."""

    def process(self, frame: FrameData) -> FrameData:
        """Return the original frame or raise InvalidFrameError."""
        image = frame.image
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or min(image.shape[:2]) == 0
        ):
            raise InvalidFrameError("Expected a nonempty H x W x 3 uint8 BGR image.")
        if (
            type(frame.frame_id) is not int
            or frame.frame_id < 0
            or not math.isfinite(frame.timestamp)
            or frame.timestamp < 0
        ):
            raise InvalidFrameError("Frame identity and timestamp must be nonnegative and finite.")
        return frame
