"""Session-scoped lossless mask persistence."""

import re
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

import numpy as np

from src.core.exceptions import StorageError
from src.core.schemas import FashionResult


def semantic_filenames(labels: Mapping[str, np.ndarray]) -> dict[str, str]:
    """Use readable names with deterministic suffixes for normalized collisions."""
    counts: Counter[str] = Counter()
    filenames = {}
    for label in sorted(labels):
        stem = re.sub(r"[^a-z0-9]+", "_", label.casefold()).strip("_")[:64].rstrip("_")
        stem = stem or "class"
        if re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]", stem):
            stem = f"class_{stem}"
        counts[stem] += 1
        suffix = f"-{counts[stem]}" if counts[stem] > 1 else ""
        filenames[label] = f"{stem}{suffix}.png"
    return filenames


def write_image(path: Path, image: np.ndarray) -> None:
    """Encode and exclusively create an image in a reserved observation."""
    import cv2

    try:
        ok, data = cv2.imencode(path.suffix, image)
        if not ok:
            raise StorageError(f"Cannot encode image {path.name}.")
        with path.open("xb") as stream:
            if stream.write(memoryview(data)) != data.nbytes:
                raise OSError("Incomplete image write")
    except (OSError, cv2.error) as error:
        raise StorageError(f"Cannot save image {path.name}.") from error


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
        with self.observation(result.person_id, result.frame_id) as folder:
            return self.write_masks(folder, result.masks)

    @contextmanager
    def observation(self, person_id: int, frame_id: int) -> Iterator[Path]:
        """Reserve one observation and remove its files if persistence fails."""
        if any(type(value) is not int or value < 0 for value in (person_id, frame_id)):
            raise StorageError("Person and frame IDs must be nonnegative integers.")
        folder = self.session_dir / str(person_id) / str(frame_id)
        try:
            folder.mkdir(parents=True, exist_ok=False)
        except OSError as error:
            raise StorageError(
                "Cannot reserve frame output; duplicate results are rejected."
            ) from error
        try:
            yield folder
        except BaseException as error:
            try:
                rmtree(folder)
                with suppress(OSError):
                    folder.parent.rmdir()
            except OSError as cleanup_error:
                error.add_note(f"Artifact rollback also failed: {cleanup_error}")
            raise

    def write_masks(self, folder: Path, masks: Mapping[str, np.ndarray]) -> dict[str, str]:
        """Validate and write lossless class masks into a reserved observation."""
        shape = None
        for label, mask in masks.items():
            if not isinstance(label, str) or not label.strip():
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
        if not self.retain or not masks:
            return {}
        mask_dir = folder / "masks"
        mask_dir.mkdir()
        paths = {}
        for label, filename in semantic_filenames(masks).items():
            path = mask_dir / filename
            write_image(path, masks[label].astype(np.uint8) * 255)
            paths[label] = path.relative_to(self.root).as_posix()
        return paths
