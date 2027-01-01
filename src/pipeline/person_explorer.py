"""Read-only queries for dashboard session manifests and their declared artifacts."""

import json
import math
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from stat import S_ISREG
from threading import BoundedSemaphore, Lock
from typing import BinaryIO

SESSION_ID = re.compile(r"[a-f0-9]{32}")
PAGE_SIZE = 25
SOURCE_FIELDS = ("frame_id", "timestamp", "bbox", "confirmation_frame_id", "confirmed_frames")
PERSON_FIELDS = ("first_frame", "first_timestamp", "last_frame", "last_timestamp", "observations")
ARTIFACT_NAMES = {
    "source": "person.jpg",
    "overlay": "person-overlay.jpg",
    "parsing": "parsing.png",
    "metadata": "person.json",
}
SESSION_STATES = {"running", "completed", "cancelled", "failed"}


class InvalidManifest(ValueError):
    """The known session no longer has a readable manifest."""


def _object(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _items(value: object) -> list:
    return value if isinstance(value, list) else []


def _id(value: object) -> bool:
    return type(value) is int and value >= 0


def _fields(values: dict, keys: tuple[str, ...]) -> dict:
    """Copy available JSON scalars or numeric coordinates only."""
    selected = {}
    for key in keys:
        value = values.get(key)
        if isinstance(value, (str, bool, int)) or (
            isinstance(value, float) and math.isfinite(value)
        ):
            selected[key] = value
        elif key == "bbox" and isinstance(value, list) and len(value) == 4 and all(map(_id, value)):
            selected[key] = value
    return selected


def _path_parts(path: object) -> tuple[str, ...]:
    if (
        not isinstance(path, str)
        or not path
        or len(path) > 1024
        or any(char in path for char in ("\\", ":", "\0"))
    ):
        return ()
    parts = PurePosixPath(path)
    if parts.is_absolute() or parts.as_posix() != path or ".." in parts.parts:
        return ()
    return parts.parts


def _file_path(directory: Path, relative: str) -> Path:
    parts = _path_parts(relative)
    if not parts:
        raise FileNotFoundError
    path = directory.joinpath(*parts)
    try:
        if path.resolve(strict=True) != path or not path.is_file():
            raise FileNotFoundError
    except RuntimeError as error:
        raise FileNotFoundError from error
    return path


@contextmanager
def open_file(directory: Path, relative: str) -> Iterator[BinaryIO]:
    """Open a declared regular file without following redirects in its path."""
    path = _file_path(directory, relative)
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        if (
            not S_ISREG(opened.st_mode)
            or not os.path.samestat(opened, path.stat(follow_symlinks=False))
            or _file_path(directory, relative) != path
        ):
            raise FileNotFoundError
        yield stream


def _candidates(directory: Path) -> Iterator[tuple[str, int, int]]:
    for name in ("persons.json", "report.json"):
        with suppress(OSError, RuntimeError):
            status = _file_path(directory, name).stat()
            yield name, status.st_mtime_ns, status.st_size


def _record(person: dict) -> dict:
    return _object(person.get("fashion")) if "confirmation" in person else person


def _labels(person: dict) -> set[str]:
    record = _record(person)
    artifacts = _object(person.get("artifacts")) or _object(record.get("artifacts"))
    labels = {label for label in _items(record.get("labels")) if isinstance(label, str)}
    for field in (record.get("paths"), artifacts.get("class_masks"), artifacts.get("parts")):
        labels.update(_object(field))
    labels.update(
        entry["label"]
        for entry in _items(record.get("categories"))
        if isinstance(_object(entry).get("label"), str)
    )
    return {label for label in labels if label and len(label) <= 128}


@dataclass(frozen=True)
class _Session:
    people: dict[int, dict]
    labels: dict[int, set[str]]
    categories: list[str]
    index: dict
    session_id: str | None


def _index(rows: list, document: dict) -> _Session:
    people = {row["person_id"]: row for row in rows if _id(_object(row).get("person_id"))}
    labels = {person_id: _labels(person) for person_id, person in people.items()}
    return _Session(
        dict(sorted(people.items())),
        labels,
        sorted({label for names in labels.values() for label in names}, key=str.casefold),
        _object(document.get("artifact_index")),
        document.get("session_id"),
    )


@lru_cache(maxsize=4)
def _saved_session(directory: Path, revision: tuple[tuple[str, int, int], ...]) -> _Session:
    for name, _, _ in revision:
        try:
            with open_file(directory, name) as stream:
                document = json.load(stream)
            rows = _object(document).get("persons" if name == "persons.json" else "results")
            if name == "report.json":
                rows = _object(document).get("gallery", rows)
            if isinstance(rows, list):
                return _index(rows, document)
        except (ValueError, OSError, RuntimeError):
            continue
    raise InvalidManifest("This session has no readable person manifest.")


def _owned_path(path: object, person_id: int, frame: object, kind: str) -> bool:
    parts = _path_parts(path)
    if kind == "source" and parts == (f"person-{person_id}-source.jpg",):
        return True
    if kind == "overlay" and parts == (f"person-{person_id}.jpg",):
        return True
    if not _id(frame) or parts[:3] != ("records", str(person_id), str(frame)):
        return False
    remaining = parts[3:]
    if kind in ARTIFACT_NAMES:
        return remaining == (ARTIFACT_NAMES[kind],)
    if kind == "mask" and len(remaining) == 1:
        return remaining[0].endswith(".png")
    folder = "parts" if kind == "part" else "masks"
    return len(remaining) == 2 and remaining[0] == folder and remaining[1].endswith(".png")


def _observation_files(person_id: int, frame: object, record: dict, refs: dict) -> list[dict]:
    files = []

    def add(path: object, kind: str, label: str | None = None) -> None:
        if _owned_path(path, person_id, frame, kind):
            files.append({"path": path, "kind": kind, "label": label, "frame_id": frame})

    add(refs.get("source_image") or record.get("source_image"), "source")
    add(refs.get("overlay_image") or record.get("image"), "overlay")
    add(refs.get("parsing_mask"), "parsing")
    add(refs.get("metadata"), "metadata")
    masks = _object(record.get("paths")) | _object(refs.get("class_masks"))
    for category in _items(record.get("categories")):
        if isinstance(_object(category).get("label"), str):
            masks.setdefault(category["label"], category.get("mask_path"))
    for label, path in masks.items():
        add(path, "mask", label)
    for label, path in _object(refs.get("parts")).items():
        add(path, "part", label)
    return files


def session_summary(document: dict) -> dict:
    """Project recorded session metadata without exposing source locations."""
    summary = {}
    source = document.get("source_kind")
    analyzed = document.get("analyzed", _object(document.get("aggregates")).get("analyzed_people"))
    elapsed = document.get("elapsed", document.get("elapsed_seconds"))
    state = document.get("state")
    if isinstance(state, str) and state in SESSION_STATES:
        summary["status"] = state
    if source in ("camera", "stream", "file"):
        summary["source_kind"] = source
    elif source is None and ("upload_retained" in document or "source_reported_frames" in document):
        summary["source_kind"] = "file"
    if _id(analyzed):
        summary["analyzed"] = analyzed
    if type(elapsed) in (int, float) and 0 <= elapsed < math.inf:
        summary["elapsed"] = elapsed
    return summary


@lru_cache(maxsize=128)
def _saved_summary(directory: Path, revision: tuple[tuple[str, int, int], ...]) -> dict:
    # Only retain the projection in memory. The report can contain a large gallery.
    summary = {}
    for name, _, _ in revision:
        try:
            with open_file(directory, name) as stream:
                summary = session_summary(_object(json.load(stream))) | summary
        except (OSError, ValueError, RuntimeError):
            continue
        if {"status", "source_kind", "analyzed", "elapsed"} <= summary.keys():
            break
    return summary


class PersonExplorer:
    """Cache saved session discovery and index the dashboard's committed gallery."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = Lock()
        self._saved: dict[str, int] = {}
        self._scanned = False
        self._active_rows: list | None = None
        self._active_index: _Session | None = None
        self.archive_slot = BoundedSemaphore(1)

    def directory(self, key: str) -> Path:
        """Resolve one dashboard job directory without accepting filesystem aliases."""
        if not SESSION_ID.fullmatch(key):
            raise FileNotFoundError
        directory = self.root / key
        try:
            if directory.resolve(strict=True) != directory or not directory.is_dir():
                raise FileNotFoundError
        except RuntimeError as error:
            raise FileNotFoundError from error
        return directory

    def _saved_time(self, key: str) -> int | None:
        with suppress(OSError, RuntimeError):
            return max((stamp for _, stamp, _ in _candidates(self.directory(key))), default=None)
        return None

    def remember(self, key: str) -> None:
        """Index a newly completed dashboard job without listing the output root."""
        stamp = self._saved_time(key)
        if stamp is not None:
            with self._lock:
                self._saved[key] = stamp

    def sessions(self, jobs: list[tuple[str, str]], offset: int, *, refresh: bool) -> dict:
        """Page dashboard sessions, scanning the output root only on demand."""
        with self._lock:
            if not self._scanned or refresh:
                self._saved = {
                    path.name: stamp
                    for path in self.root.iterdir()
                    if SESSION_ID.fullmatch(path.name)
                    and (stamp := self._saved_time(path.name)) is not None
                }
                self._scanned = True
            saved = dict(self._saved)
        active = [
            {"id": key, "state": state}
            for key, state in reversed(jobs)
            if key not in saved or state == "running"
        ]
        states = dict(jobs)
        rows = active + [
            {"id": key, "state": states.get(key, "saved"), "saved_at": saved[key] / 1e9}
            for key in sorted(saved, key=saved.get, reverse=True)
            if states.get(key) != "running"
        ]
        return {"sessions": rows[offset : offset + PAGE_SIZE], "total": len(rows)}

    def saved_summary(self, key: str) -> dict:
        """Read summary fields from existing manifests, cached by file revision."""
        try:
            directory = self.directory(key)
        except OSError:
            return {}
        return _saved_summary(directory, tuple(reversed(list(_candidates(directory)))))

    def session(self, key: str, state: str | None, rows: list) -> _Session:
        """Use published gallery records during processing and the manifest after it ends."""
        if state != "running":
            try:
                directory = self.directory(key)
                revision = tuple(_candidates(directory))
            except (OSError, RuntimeError):
                revision = ()
            if revision:
                return _saved_session(directory, revision)
            if state is None:
                raise FileNotFoundError
        with self._lock:
            if rows is not self._active_rows or self._active_index is None:
                self._active_rows = rows
                self._active_index = _index(rows, {})
            return self._active_index

    @staticmethod
    def people(session: _Session, query: str, category: str, offset: int) -> dict:
        """Filter over the session index and return a bounded page of IDs."""
        matches = [
            person_id
            for person_id in session.people
            if query in str(person_id) and (not category or category in session.labels[person_id])
        ]
        return {
            "persons": matches[offset : offset + PAGE_SIZE],
            "total": len(matches),
            "categories": session.categories,
        }

    def cards(self, key: str, session: _Session, person_ids: list[int]) -> list[dict]:
        """Return selected-frame thumbnail references for one page of anonymous people."""
        cards = []
        for person_id in person_ids:
            person = session.people[person_id]
            record = _record(person)
            source = _object(person.get("confirmation")) or record
            frame = source.get("frame_id")
            refs = _object(person.get("artifacts")) or _object(record.get("artifacts"))
            thumbnail = next(
                (
                    file
                    for file in _observation_files(person_id, frame, record, refs)
                    if file["kind"] in ("source", "overlay") and self.available(key, file["path"])
                ),
                None,
            )
            cards.append(
                {
                    "person_id": person_id,
                    "thumbnail": thumbnail,
                    "source": _fields(source, ("frame_id", "timestamp")),
                    "analysis": (
                        "analyzed"
                        if record.get("attributes")
                        or record.get("categories")
                        or record.get("labels")
                        else "confirmed"
                        if _id(frame)
                        else "observed"
                    ),
                }
            )
        return cards

    def person(self, key: str, session: _Session, person_id: int) -> dict:
        """Return source provenance, known attributes, and declared observation files."""
        person = session.people[person_id]
        record = _record(person)
        source = _object(person.get("confirmation")) or record
        frame = source.get("frame_id")
        refs = _object(person.get("artifacts")) or _object(record.get("artifacts"))
        files = _observation_files(person_id, frame, record, refs)
        directory = self.root / key
        for indexed_frame, path in _object(session.index.get(str(person_id))).items():
            if not indexed_frame.isdecimal() or len(indexed_frame) > 12:
                continue
            observation = int(indexed_frame)
            if not _owned_path(path, person_id, observation, "metadata"):
                continue
            files.extend(_observation_files(person_id, observation, {}, {"metadata": path}))
            if observation == frame and refs:
                continue
            try:
                with open_file(directory, path) as stream:
                    extra = _object(json.load(stream))
            except (ValueError, OSError, RuntimeError):
                continue
            if (extra.get("person_id"), extra.get("frame_id")) == (person_id, observation) and (
                session.session_id is None or extra.get("session_id") == session.session_id
            ):
                files.extend(
                    _observation_files(
                        person_id, observation, extra, _object(extra.get("artifacts"))
                    )
                )
        attributes = _object(record.get("attributes"))
        return {
            "person_id": person_id,
            "session_id": session.session_id or record.get("session_id"),
            "source": _fields(source, SOURCE_FIELDS),
            "observations": _fields(person, PERSON_FIELDS),
            "categories": sorted(session.labels[person_id], key=str.casefold),
            "attributes": _fields(attributes, tuple(attributes)),
            "class_details": [
                _fields(item, ("label", "coverage", "color", "present", "garment", "pixels"))
                for item in _items(record.get("categories"))
                if isinstance(item, dict)
            ],
            "parsing_labels": _object(refs.get("parsing_labels")),
            "files": list({item["path"]: item for item in files}.values()),
        }

    def available(self, key: str, relative: str) -> bool:
        """Check a declared path without reading its contents."""
        with suppress(OSError, RuntimeError):
            return bool(_file_path(self.directory(key), relative))
        return False
