"""Session-scoped lossless mask persistence."""

import hashlib
import re
from pathlib import Path
from uuid import uuid4

import numpy as np

from src.core.exceptions import StorageError
from src.core.schemas import FashionResult


class MaskStorage:
    """Reserve a unique session directory and save immutable mask batches."""

    def __init__(
        self, root: str | Path, session_id: str | None = None, *, retain: bool = True
    ) -> None:
        self.root = Path(root).resolve()
        self.session_id = session_id or uuid4().hex
        if type(retain) is not bool:
            raise StorageError("Mask retention must be Boolean.")
        self.retain = retain
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", self.session_id):
            raise StorageError("Session ID must be a safe identifier.")
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            self.session_dir = self.root / self.session_id
            self.session_dir.mkdir(exist_ok=False)
        except OSError as error:
            raise StorageError("Cannot reserve a new storage session.") from error

    def save(self, result: FashionResult) -> dict[str, str]:
        """Write 0/255 PNG masks; returned paths are relative to the storage root."""
        import cv2

        if any(type(v) is not int or v < 0 for v in (result.person_id, result.frame_id)):
            raise StorageError("Person and frame IDs must be nonnegative integers.")
        encoded = {}
        shape = None
        for label, mask in result.masks.items():
            if not isinstance(label, str) or not label:
                raise StorageError("Mask labels must be nonempty strings.")
            if (
                not isinstance(mask, np.ndarray)
                or mask.dtype != np.bool_
                or mask.ndim != 2
                or not mask.size
            ):
                raise StorageError("Masks must be nonempty two-dimensional Boolean arrays.")
            if shape is not None and shape != mask.shape:
                raise StorageError("All masks must share the selected crop dimensions.")
            shape = mask.shape
            if not self.retain:
                continue
            try:
                ok, data = cv2.imencode(".png", mask.astype(np.uint8) * 255)
                if not ok:
                    raise StorageError("PNG encoding failed.")
                encoded[label] = data.tobytes()
            except cv2.error as error:
                raise StorageError("PNG encoding failed.") from error
        folder = self.session_dir / str(result.person_id) / str(result.frame_id)
        try:
            folder.mkdir(parents=True, exist_ok=False)
        except OSError as error:
            raise StorageError(
                "Cannot reserve frame output; duplicate results are rejected."
            ) from error
        written = []
        paths = {}
        try:
            for label, data in encoded.items():
                path = folder / (hashlib.sha256(label.encode()).hexdigest() + ".png")
                with path.open("xb") as stream:
                    written.append(path)
                    if stream.write(data) != len(data):
                        raise OSError("Incomplete mask write")
                paths[label] = path.relative_to(self.root).as_posix()
            return paths
        except OSError as error:
            for path in written:
                path.unlink(missing_ok=True)
            folder.rmdir()
            raise StorageError("Cannot write mask files.") from error

    def rollback(self, result: FashionResult, paths: dict[str, str]) -> None:
        """Remove only the files and directory reserved by a successful save."""
        folder = self.session_dir / str(result.person_id) / str(result.frame_id)
        for label, relative in paths.items():
            path = folder / (hashlib.sha256(label.encode()).hexdigest() + ".png")
            if path.relative_to(self.root).as_posix() != relative:
                raise StorageError("Cannot roll back a mask outside its reserved frame directory.")
            path.unlink(missing_ok=True)
        folder.rmdir()
