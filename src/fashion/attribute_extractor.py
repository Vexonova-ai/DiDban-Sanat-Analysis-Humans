"""Extract clothing presence and coverage attributes from segmentation masks."""

import numpy as np

from src.core.exceptions import InvalidFrameError
from src.fashion.categories import is_garment


class AttributeExtractor:
    """Calculate presence and coverage attributes for clothing categories."""

    def __init__(
        self, presence_threshold: float = 0.01, *, colors: bool = False, min_pixels: int = 20
    ) -> None:
        """Initialize the extractor with a configurable presence threshold."""
        if (
            not isinstance(presence_threshold, (int, float))
            or isinstance(presence_threshold, bool)
            or not 0.0 <= presence_threshold <= 1.0
        ):
            raise ValueError("presence_threshold must be between 0 and 1.")

        if type(min_pixels) is not int or min_pixels < 1:
            raise ValueError("min_pixels must be a positive integer.")
        self.colors = colors
        self.min_pixels = min_pixels
        self.presence_threshold = float(presence_threshold)

    def extract(
        self,
        image: np.ndarray,
        masks: dict[str, np.ndarray],
    ) -> dict[str, bool | float | str]:
        """Calculate presence and coverage for every category mask.

        Coverage is the fraction of image pixels set to True.
        Presence requires a non-empty mask and coverage >= threshold.
        """
        if not isinstance(image, np.ndarray):
            raise InvalidFrameError("image must be a NumPy array.")

        if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
            raise InvalidFrameError("image must be a non-empty HxWx3 array.")

        if image.dtype != np.uint8:
            raise InvalidFrameError("image must have uint8 data type.")

        if not isinstance(masks, dict):
            raise InvalidFrameError("masks must be a dictionary.")

        attributes: dict[str, bool | float | str] = {}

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

            is_present = coverage > 0.0 and coverage >= self.presence_threshold

            attributes[f"{label}_present"] = is_present
            attributes[f"{label}_coverage"] = coverage
            if self.colors and is_garment(label):
                attributes[f"{label}_color"] = self._color(image[mask])

        return attributes

    def _color(self, pixels: np.ndarray) -> str:
        """Estimate a coarse masked HSV color; this is not a learned attribute."""
        if len(pixels) < self.min_pixels:
            return "unknown"
        import cv2

        hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        hue, saturation, value = hsv.T
        # OpenCV hue is 0–179. Use explicit intervals, with a red wraparound.
        names = [
            "red",
            "orange",
            "yellow",
            "green",
            "cyan",
            "blue",
            "purple",
            "pink",
            "brown",
            "black",
            "white",
            "gray",
        ]
        votes = np.full(len(pixels), 11, dtype=np.int64)
        dark = value < 50
        neutral = saturation < 40
        votes[dark] = 9
        votes[~dark & neutral & (value >= 200)] = 10
        chromatic = ~dark & ~neutral
        hue_bins = np.digitize(hue[chromatic], [10, 24, 35, 85, 100, 130, 150, 170])
        votes[chromatic] = np.where(hue_bins == 8, 0, hue_bins)
        votes[chromatic & (hue >= 10) & (hue < 35) & (value < 150)] = 8
        return names[int(np.bincount(votes, minlength=len(names)).argmax())]
