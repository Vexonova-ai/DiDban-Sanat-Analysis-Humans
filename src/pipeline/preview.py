"""Bounded, latest-only JPEG publication for one video session."""

from dataclasses import dataclass
from threading import Condition
from time import perf_counter

import numpy as np

MAX_PREVIEW_SIDE = 960
MAX_PREVIEW_BYTES = 2 * 1024 * 1024
PREVIEW_INTEREST_SECONDS = 3.0


@dataclass(frozen=True)
class PreviewFrame:
    """Immutable encoded image with its original, zero-based frame ID."""

    frame_id: int
    jpeg: bytes


class PreviewStore:
    """Keep one bounded image; readers retain snapshots without holding the lock."""

    def __init__(self, *, demand_driven: bool = False) -> None:
        self._lock = Condition()
        self._latest: PreviewFrame | None = None
        self._demand_driven = demand_driven
        self._interested_until = 0.0
        self._last_attempt = float("-inf")
        self._max_side = MAX_PREVIEW_SIDE

    def configure(self, max_side: int) -> None:
        """Set the independent preview resolution before starting a new session."""
        self._max_side = max_side

    def request_preview(self) -> None:
        """Renew a short interest lease without requiring a persistent connection."""
        with self._lock:
            self._interested_until = perf_counter() + PREVIEW_INTEREST_SECONDS

    def due(self, fps: float) -> bool:
        """Reserve one publication opportunity at the requested maximum wall-clock rate."""
        if fps <= 0:
            return False
        now = perf_counter()
        with self._lock:
            if self._demand_driven and now >= self._interested_until:
                return False
            if now - self._last_attempt < 1 / fps:
                return False
            self._last_attempt = now
            return True

    def publish(self, frame_id: int, image: np.ndarray) -> bool:
        """Encode outside the lock and replace the snapshot only on success."""
        import cv2

        if not image.size:
            return False
        try:
            height, width = image.shape[:2]
            scale = min(1.0, self._max_side / max(height, width))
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
            self._lock.notify_all()
        return True

    def newer_than(self, frame_id: int) -> PreviewFrame | None:
        """Wait briefly for a newer JPEG without retaining a backlog."""
        with self._lock:
            ready = self._lock.wait_for(
                lambda: self._latest is not None and self._latest.frame_id > frame_id,
                timeout=0.75,
            )
            return self._latest if ready else None

    def snapshot(self) -> PreviewFrame | None:
        """Return the latest complete image, or None before the first publication."""
        with self._lock:
            return self._latest

    def clear(self) -> None:
        """Release the retained preview at the end of a non-retaining session."""
        with self._lock:
            self._latest = None
            self._last_attempt = float("-inf")
