"""Render only explicitly aligned original-frame tracking and crop masks."""

from collections.abc import Set

import numpy as np

from src.core.exceptions import InvalidFrameError
from src.core.schemas import FashionResult, FrameData, TrackedPerson
from src.fashion.categories import paint_masks


class VideoRenderer:
    """Return an independent annotated frame; never propagate masks across frames."""

    def __init__(
        self, *, draw_boxes: bool = True, draw_masks: bool = True, mask_opacity: float = 0.55
    ) -> None:
        self.draw_boxes = draw_boxes
        self.draw_masks = draw_masks
        self.mask_opacity = mask_opacity

    def render(
        self,
        frame: FrameData,
        tracks: list[TrackedPerson],
        masks: list[FashionResult] | None = None,
        *,
        confirmed_ids: Set[int] | None = None,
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
            for mask in result.masks.values():
                if mask.dtype != np.bool_ or mask.shape != roi.shape[:2]:
                    raise InvalidFrameError("Mask dimensions must match the tracked crop.")
            if self.draw_masks:
                paint_masks(roi, result.masks, self.mask_opacity)
        if not self.draw_boxes:
            return output
        scale = max(0.4, max(w, h) / 960 * 0.8)
        thickness = max(1, round(max(w, h) / 480))
        font = cv2.FONT_HERSHEY_SIMPLEX
        occupied: list[tuple[int, int, int, int]] = []
        for track in tracks:
            x1, y1, x2, y2 = track.bbox
            confirmed = confirmed_ids is not None and track.person_id in confirmed_ids
            color = (186, 215, 76) if confirmed else (107, 196, 245)
            cv2.rectangle(output, (x1, y1), (x2 - 1, y2 - 1), (12, 18, 26), thickness + 2)
            cv2.rectangle(output, (x1, y1), (x2 - 1, y2 - 1), color, thickness)
        for track in tracks:
            x1, y1, _, _ = track.bbox
            confirmed = confirmed_ids is not None and track.person_id in confirmed_ids
            color = (186, 215, 76) if confirmed else (107, 196, 245)
            status = "C" if confirmed else "P"
            text = f"{status} ID {track.person_id} | T {track.track_id}"
            (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
            pad = max(2, thickness)
            label_width, label_height = tw + 2 * pad, th + baseline + 2 * pad
            left = max(0, min(x1, w - label_width))
            top = max(0, min(y1 - label_height, h - label_height))
            right = min(w - 1, left + label_width)
            # Keep nearby labels readable when people stand shoulder to shoulder.
            for offset in (-1, 0, -2, 1, 2):
                candidate = max(0, min(y1 + offset * label_height, h - label_height))
                bottom = min(h - 1, candidate + label_height)
                if all(
                    right < a or left > c or bottom < b or candidate > d for a, b, c, d in occupied
                ):
                    top = candidate
                    break
            bottom = min(h - 1, top + label_height)
            occupied.append((left, top, right, bottom))
            cv2.rectangle(
                output,
                (left, top),
                (right, bottom),
                (12, 18, 26),
                -1,
            )
            cv2.putText(
                output,
                text,
                (left + pad, top + th + pad),
                font,
                scale,
                color,
                thickness,
                cv2.LINE_AA,
            )
        return output
