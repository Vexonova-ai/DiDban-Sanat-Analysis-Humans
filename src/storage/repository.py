"""Transactional session records and optional source-aligned image artifacts."""

import json
import math
from pathlib import Path
from threading import Lock
from uuid import uuid4

import numpy as np

from src.core.exceptions import StorageError
from src.core.schemas import ConfirmedPerson, FashionResult
from src.fashion.categories import is_garment, mask_color, paint_masks

from .mask_storage import MaskStorage


class DataStorage:
    """Single-owner session repository with serialized writes."""

    def __init__(
        self, root: str | Path, mask_storage: MaskStorage, *, session_id: str | None = None
    ) -> None:
        if Path(root).resolve() != mask_storage.root:
            raise StorageError("JSON and mask storage must use the same root.")
        self.mask_storage = mask_storage
        self.session_id = session_id or uuid4().hex
        self.path = mask_storage.session_dir / "results.jsonl"
        self._lock = Lock()

    def save(self, result: FashionResult) -> None:
        """Validate JSON attributes before saving masks and append one complete record."""
        self._commit(result, {}, {})

    def save_person(
        self,
        result: FashionResult,
        person: ConfirmedPerson,
        confirmation_frame_id: int,
        *,
        save_crop: bool,
        save_overlay: bool,
        mask_opacity: float = 0.4,
    ) -> dict:
        """Save one validated source observation and return its metadata and artifact paths."""
        import cv2

        image = person.image
        x1, y1, x2, y2 = person.bbox
        if (
            result.person_id != person.person_id
            or result.frame_id != person.frame_id
            or type(person.person_id) is not int
            or person.person_id < 0
            or type(person.frame_id) is not int
            or not 0 <= person.frame_id <= confirmation_frame_id
            or type(confirmation_frame_id) is not int
            or type(person.confirmed_frames) is not int
            or person.confirmed_frames < 1
            or not math.isfinite(person.timestamp)
            or person.timestamp < 0
            or not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or not image.size
            or any(type(value) is not int for value in person.bbox)
            or not 0 <= x1 < x2
            or not 0 <= y1 < y2
            or image.shape[:2] != (y2 - y1, x2 - x1)
        ):
            raise StorageError(
                "Fashion result must match the selected source person, frame and crop."
            )
        categories = []
        occupied = np.zeros(image.shape[:2], dtype=bool)
        colors = {}
        for label, mask in result.masks.items():
            if not isinstance(label, str) or not label.strip():
                raise StorageError("Mask category names must be nonempty strings.")
            if (
                not isinstance(mask, np.ndarray)
                or mask.dtype != np.bool_
                or mask.shape != occupied.shape
                or (occupied & mask).any()
            ):
                raise StorageError("Semantic masks must be disjoint and match the selected crop.")
            occupied |= mask
            pixels = int(np.count_nonzero(mask))
            coverage = pixels / mask.size
            declared_coverage = result.attributes.get(f"{label}_coverage", coverage)
            if not isinstance(declared_coverage, (float, int)) or not math.isclose(
                declared_coverage, coverage
            ):
                raise StorageError("Category coverage must match the selected mask.")
            present = result.attributes.get(f"{label}_present", coverage >= 0.01)
            if type(present) is not bool or (present and pixels == 0):
                raise StorageError("Category presence must be a Boolean consistent with the mask.")
            garment = is_garment(label)
            color = result.attributes.get(f"{label}_color", "unknown") if garment else None
            if garment and not isinstance(color, str):
                raise StorageError("Garment color must be a string.")
            colors[label] = list(reversed(mask_color(label)))
            categories.append(
                {
                    "label": label,
                    "garment": garment,
                    "pixels": pixels,
                    "coverage": coverage,
                    "present": present,
                    "color": color,
                }
            )

        images = {}
        source_name = f"person-{person.person_id}-source.jpg" if save_crop else None
        overlay_name = f"person-{person.person_id}.jpg" if save_overlay else None
        if save_crop:
            images[source_name] = image
        if save_overlay:
            overlay = image.copy()
            paint_masks(overlay, result.masks, mask_opacity)
            images[overlay_name] = overlay
        encoded = {}
        for name, pixels in images.items():
            try:
                ok, data = cv2.imencode(".jpg", pixels)
            except cv2.error as error:
                raise StorageError("Cannot encode the selected crop image.") from error
            if not ok:
                raise StorageError("Cannot encode the selected crop image.")
            encoded[name] = data.tobytes()
        return self._commit(
            result,
            {
                "session_id": self.session_id,
                "timestamp": person.timestamp,
                "bbox": list(person.bbox),
                "crop_width": image.shape[1],
                "crop_height": image.shape[0],
                "confirmation_frame_id": confirmation_frame_id,
                "confirmed_frames": person.confirmed_frames,
                "image": overlay_name,
                "source_image": source_name,
                "mask_colors": colors,
                "labels": list(result.masks),
                "categories": categories,
            },
            encoded,
        )

    def _append(self, record: dict) -> None:
        payload = (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        offset = self.path.stat().st_size if self.path.exists() else 0
        try:
            with self.path.open("ab") as stream:
                if stream.write(payload) != len(payload):
                    raise OSError("Incomplete JSON record")
                stream.flush()
        except OSError as error:
            if self.path.exists():
                with self.path.open("r+b") as stream:
                    stream.truncate(offset)
            raise StorageError("JSON append failed.") from error

    def _commit(self, result: FashionResult, metadata: dict, images: dict[str, bytes]) -> dict:
        try:
            attributes = json.loads(json.dumps(result.attributes, allow_nan=False))
        except (TypeError, ValueError) as error:
            raise StorageError(
                "Attributes must be finite JSON data, not arrays or images."
            ) from error
        with self._lock:
            paths = self.mask_storage.save(result)
            record = dict(
                session=self.mask_storage.session_id,
                person_id=result.person_id,
                frame_id=result.frame_id,
                attributes=attributes,
                paths=paths,
                **metadata,
            )
            for category in record.get("categories", []):
                category["mask_path"] = paths.get(category["label"])
            written = []
            try:
                for name, data in images.items():
                    path = self.mask_storage.root / name
                    with path.open("xb") as stream:
                        written.append(path)
                        if stream.write(data) != len(data):
                            raise OSError("Incomplete crop image write")
                self._append(record)
            except BaseException as error:
                try:
                    for path in written:
                        path.unlink(missing_ok=True)
                    self.mask_storage.rollback(result, paths)
                except OSError as cleanup_error:
                    error.add_note(f"Artifact rollback also failed: {cleanup_error}")
                raise
            return record
