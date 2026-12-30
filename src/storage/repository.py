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

from .mask_storage import MaskStorage, write_image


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
        """Save a standalone mask observation and append one complete record."""
        with self._lock, self.mask_storage.observation(result.person_id, result.frame_id) as folder:
            paths = self.mask_storage.write_masks(folder, result.masks)
            self._append(self._record(result.person_id, result.frame_id, result.attributes, paths))

    def save_person(
        self,
        result: FashionResult | None,
        person: ConfirmedPerson,
        confirmation_frame_id: int,
        *,
        save_crop: bool,
        save_overlay: bool,
        mask_opacity: float = 0.4,
    ) -> dict:
        """Save the selected observation, including metadata when parsing is unavailable."""
        image = person.image
        x1, y1, x2, y2 = person.bbox
        if (
            (
                result is not None
                and (result.person_id, result.frame_id) != (person.person_id, person.frame_id)
            )
            or type(person.person_id) is not int
            or person.person_id < 0
            or type(person.frame_id) is not int
            or type(confirmation_frame_id) is not int
            or not 0 <= person.frame_id <= confirmation_frame_id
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
        masks = result.masks if result is not None else {}
        attributes = result.attributes if result is not None else {}
        colors = {}
        occupied = np.zeros(image.shape[:2], dtype=bool)
        for label, mask in masks.items():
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
            declared_coverage = attributes.get(f"{label}_coverage", coverage)
            if not isinstance(declared_coverage, (float, int)) or not math.isclose(
                declared_coverage, coverage
            ):
                raise StorageError("Category coverage must match the selected mask.")
            present = attributes.get(f"{label}_present", coverage >= 0.01)
            if type(present) is not bool or (present and pixels == 0):
                raise StorageError("Category presence must be a Boolean consistent with the mask.")
            garment = is_garment(label)
            color = attributes.get(f"{label}_color", "unknown") if garment else None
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

        with self._lock, self.mask_storage.observation(person.person_id, person.frame_id) as folder:
            relative = folder.relative_to(self.mask_storage.root).as_posix()
            paths = self.mask_storage.write_masks(folder, masks)
            artifacts = {
                "metadata": f"{relative}/person.json",
                "class_masks": paths,
                "source_image": None,
                "overlay_image": None,
                "parsing_mask": None,
                "parsing_labels": {},
                "parts": {},
            }
            if save_crop:
                write_image(folder / "person.jpg", image)
                artifacts["source_image"] = f"{relative}/person.jpg"
            if result is not None and save_overlay:
                overlay = image.copy()
                paint_masks(overlay, masks, mask_opacity)
                write_image(folder / "person-overlay.jpg", overlay)
                artifacts["overlay_image"] = f"{relative}/person-overlay.jpg"
            if result is not None and self.mask_storage.retain:
                artifacts["parsing_mask"] = f"{relative}/parsing.png"
                artifacts["parsing_labels"] = self._save_parsing(folder, image.shape[:2], masks)
                if save_crop:
                    artifacts["parts"] = self._save_parts(folder, relative, image, masks, paths)
            for category in categories:
                category["mask_path"] = paths.get(category["label"])
            record = self._record(person.person_id, person.frame_id, attributes, paths)
            record.update(
                session_id=self.session_id,
                timestamp=person.timestamp,
                bbox=list(person.bbox),
                crop_width=image.shape[1],
                crop_height=image.shape[0],
                confirmation_frame_id=confirmation_frame_id,
                confirmed_frames=person.confirmed_frames,
                analysis_available=result is not None,
                image=artifacts["overlay_image"],
                source_image=artifacts["source_image"],
                mask_colors=colors,
                labels=list(masks),
                categories=categories,
                artifacts=artifacts,
            )
            with (folder / "person.json").open("x", encoding="utf-8") as stream:
                json.dump(record, stream, indent=2, allow_nan=False, ensure_ascii=False)
            if result is not None:
                self._append(record)
            return record

    @staticmethod
    def _save_parsing(
        folder: Path, shape: tuple[int, int], masks: dict[str, np.ndarray]
    ) -> dict[str, str]:
        """Store crop-aligned class indices with zero reserved for unlabeled pixels."""
        if len(masks) > np.iinfo(np.uint16).max:
            raise StorageError("Too many classes for the parsing PNG.")
        parsing = np.zeros(shape, dtype=np.uint8 if len(masks) <= 255 else np.uint16)
        labels = {}
        for value, label in enumerate(sorted(masks), start=1):
            parsing[masks[label]] = value
            labels[str(value)] = label
        write_image(folder / "parsing.png", parsing)
        return labels

    @staticmethod
    def _save_parts(
        folder: Path,
        relative: str,
        image: np.ndarray,
        masks: dict[str, np.ndarray],
        paths: dict[str, str],
    ) -> dict[str, str]:
        """Save source pixels for each nonempty class against a transparent background."""
        import cv2

        parts = {}
        target = folder / "parts"
        source = None
        for label, mask in masks.items():
            if not mask.any():
                continue
            if source is None:
                target.mkdir()
                source = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
            name = Path(paths[label]).name
            part = cv2.copyTo(source, mask.view(np.uint8))
            write_image(target / name, part)
            parts[label] = f"{relative}/parts/{name}"
        return parts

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

    def _record(
        self, person_id: int, frame_id: int, attributes: dict, paths: dict[str, str]
    ) -> dict:
        try:
            attributes = json.loads(json.dumps(attributes, allow_nan=False))
        except (TypeError, ValueError) as error:
            raise StorageError(
                "Attributes must be finite JSON data, not arrays or images."
            ) from error
        return dict(
            session=self.mask_storage.session_id,
            person_id=person_id,
            frame_id=frame_id,
            attributes=attributes,
            paths=paths,
        )
