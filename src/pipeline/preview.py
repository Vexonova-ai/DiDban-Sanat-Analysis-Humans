"""Bounded, latest-only JPEG publication for one video session."""

from dataclasses import dataclass
from threading import Lock

import numpy as np

MAX_PREVIEW_SIDE = 960
MAX_PREVIEW_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True)
class PreviewFrame:
    """Immutable encoded image with its original, zero-based frame ID."""

    frame_id: int
    jpeg: bytes


class PreviewStore:
    """Keep one bounded image; readers retain snapshots without holding the lock."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._latest: PreviewFrame | None = None

    def publish(self, frame_id: int, image: np.ndarray) -> bool:
        """Encode outside the lock and replace the snapshot only on success."""
        import cv2

        if not image.size:
            return False
        try:
            height, width = image.shape[:2]
            scale = min(1.0, MAX_PREVIEW_SIDE / max(height, width))
            if scale < 1:
                image = cv2.resize(
                    image,
                    (max(1, round(width * scale)), max(1, round(height * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        except cv2.error:
            return False
        if not ok or not 0 < encoded.nbytes <= MAX_PREVIEW_BYTES:
            return False
        snapshot = PreviewFrame(frame_id, encoded.tobytes())
        with self._lock:
            self._latest = snapshot
        return True

    def snapshot(self) -> PreviewFrame | None:
        """Return the latest complete image, or None before the first publication."""
        with self._lock:
            return self._latest

    def clear(self) -> None:
        """Release the retained preview at the end of a non-retaining session."""
        with self._lock:
            self._latest = None
