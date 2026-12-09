"""Independent crops in original-frame coordinates."""

from numbers import Integral

import numpy as np

from src.core.exceptions import InvalidFrameError
from src.core.schemas import FrameData

from .preprocessor import FramePreprocessor


class PersonCropper:
    """Clip exclusive xyxy bounds and copy image pixels."""

    def crop(self, image: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
        """Reject empty boxes and return an independently owned crop."""
        FramePreprocessor().process(FrameData(0, 0.0, image))
        if len(bbox) != 4 or any(isinstance(v, bool) or not isinstance(v, Integral) for v in bbox):
            raise InvalidFrameError("Bounding boxes require four integer coordinates.")
        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            raise InvalidFrameError("Bounding box has no pixels inside the frame.")
        return image[y1:y2, x1:x2].copy()
