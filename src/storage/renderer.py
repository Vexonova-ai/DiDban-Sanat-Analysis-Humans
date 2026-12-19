"""Render only explicitly aligned original-frame tracking and crop masks."""

import numpy as np

from src.core.exceptions import InvalidFrameError
from src.core.schemas import FashionResult, FrameData, TrackedPerson


class VideoRenderer:
    """Return an independent annotated frame; never propagate masks across frames."""

    def render(
        self,
        frame: FrameData,
        tracks: list[TrackedPerson],
        masks: list[FashionResult] | None = None,
    ) -> np.ndarray:
        """Require exact frame IDs, unique identities and crop-sized Boolean masks."""
        import cv2

        image = frame.image
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
            raise InvalidFrameError("Expected a nonempty BGR uint8 frame.")
        output = image.copy()
        h, w = image.shape[:2]
        by_person = {}
        for track in tracks:
            x1, y1, x2, y2 = track.bbox
            if (
                track.frame_id != frame.frame_id
                or track.person_id in by_person
                or not 0 <= x1 < x2 <= w
                or not 0 <= y1 < y2 <= h
            ):
                raise InvalidFrameError("Tracking data must be unique and aligned to the frame.")
            by_person[track.person_id] = track
        seen = set()
        for result in masks or []:
            if (
                result.frame_id != frame.frame_id
                or result.person_id not in by_person
                or result.person_id in seen
            ):
                raise InvalidFrameError("Masks must belong to a unique tracked source frame.")
            seen.add(result.person_id)
            x1, y1, x2, y2 = by_person[result.person_id].bbox
            roi = output[y1:y2, x1:x2]
            union = np.zeros(roi.shape[:2], dtype=bool)
            for mask in result.masks.values():
                if mask.dtype != np.bool_ or mask.shape != roi.shape[:2]:
                    raise InvalidFrameError("Mask dimensions must match the tracked crop.")
                union |= mask
            roi[union] = ((roi[union].astype(float) + [0, 255, 0]) / 2).astype(np.uint8)
        for track in tracks:
            x1, y1, x2, y2 = track.bbox
            cv2.rectangle(output, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 0), 1)
            cv2.putText(
                output,
                f"Person {track.person_id} | Track {track.track_id}",
                (x1, max(10, y1)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 0),
                1,
            )
        return output
