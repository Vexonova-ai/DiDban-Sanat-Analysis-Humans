"""JSONL records referencing session-scoped masks; no source-image persistence."""

import json
from pathlib import Path
from threading import Lock

from src.core.exceptions import StorageError
from src.core.schemas import FashionResult

from .mask_storage import MaskStorage


class DataStorage:
    """Single-owner session repository with serialized writes."""

    def __init__(self, root: str | Path, mask_storage: MaskStorage) -> None:
        if Path(root).resolve() != mask_storage.root:
            raise StorageError("JSON and mask storage must use the same root.")
        self.mask_storage = mask_storage
        self.path = mask_storage.session_dir / "results.jsonl"
        self._lock = Lock()

    def save(self, result: FashionResult) -> None:
        """Validate JSON attributes before saving masks and append one complete record."""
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
            )
            try:
                with self.path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            except OSError as error:
                raise StorageError("JSON append failed; unreferenced masks may remain.") from error
