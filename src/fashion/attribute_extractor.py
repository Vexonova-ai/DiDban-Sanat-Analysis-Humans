
"""Extract supported attributes from human parsing masks."""

import numpy as np

from src.core.exceptions import InvalidFrameError


class AttributeExtractor:
    """Extract category presence and pixel coverage from segmentation masks."""

    def __init__(self, presence_threshold: float = 0.01) -> None:
        """Initialize the minimum mask coverage required for presence."""
        if (
            not isinstance(presence_threshold, (int, float))
            or isinstance(presence_threshold, bool)
            or not 0 <= presence_threshold <= 1
        ):
            raise ValueError("presence_threshold must be a number between 0 and 1.")

        self.presence_threshold = float(presence_threshold)

    def extract(
        self,
        image: np.ndarray,
        masks: dict[str, np.ndarray],
    ) -> dict[str, bool | float]:
        """Extract presence and coverage attributes for each mask."""
        if not isinstance(image, np.ndarray):
            raise InvalidFrameError("image must be a NumPy array.")

        if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
            raise InvalidFrameError("image must be a non-empty HxWx3 array.")

        if image.dtype != np.uint8:
            raise InvalidFrameError("image must have uint8 data type.")

        if not isinstance(masks, dict):
            raise InvalidFrameError("masks must be a dictionary.")

        attributes: dict[str, bool | float] = {}

        for label, mask in masks.items():
            if not isinstance(label, str) or not label.strip():
                raise InvalidFrameError("Every mask label must be a non-empty string.")

            if not isinstance(mask, np.ndarray):
                raise InvalidFrameError(f"Mask '{label}' must be a NumPy array.")

            if mask.ndim != 2 or mask.size == 0:
                raise InvalidFrameError(f"Mask '{label}' must be a non-empty 2D array.")

            if mask.dtype != np.bool_:
                raise InvalidFrameError(f"Mask '{label}' must have Boolean data type.")

            if mask.shape != image.shape[:2]:
                raise InvalidFrameError(
                    f"Mask '{label}' dimensions must match the image dimensions."
                )

            coverage = float(np.count_nonzero(mask) / mask.size)

            attributes[f"{label}_present"] = (
                coverage >= self.presence_threshold
            )
            attributes[f"{label}_coverage"] = coverage

        return attributes
