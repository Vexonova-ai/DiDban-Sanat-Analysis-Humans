"""Validate source provenance, rollback and identity-level structured statistics."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.core.exceptions import StorageError
from src.core.schemas import ConfirmedPerson, FashionResult, FrameData, TrackedPerson
from src.fashion.attribute_extractor import AttributeExtractor
from src.storage.mask_storage import MaskStorage
from src.storage.repository import DataStorage
from src.storage.session_results import SessionResults


def selected(pid=1, frame=0):
    crop = np.full((10, 10, 3), (0, 0, 255), dtype=np.uint8)
    return ConfirmedPerson(pid, frame, frame / 30, 2, (2, 2, 12, 12), crop)


def fashion(person):
    shirt = np.zeros((10, 10), dtype=bool)
    shirt[:6] = True
    face = ~shirt
    hat = np.zeros_like(shirt)
    hat[9, 9] = True
    face[9, 9] = False
    masks = {"Shirt": shirt, "Face": face, "Hat": hat}
    attributes = AttributeExtractor(presence_threshold=0.02, colors=True).extract(
        person.image, masks
    )
    return FashionResult(person.person_id, person.frame_id, masks, attributes)


@pytest.mark.parametrize("error", ["person", "frame", "shape", "overlap", "coverage"])
def test_source_and_mask_validation_reject_invalid_associations(tmp_path, error):
    person = selected()
    result = fashion(person)
    if error == "person":
        result.person_id = 9
    elif error == "frame":
        result.frame_id = 4
    elif error == "shape":
        result.masks["Shirt"] = np.ones((3, 3), dtype=bool)
    elif error == "overlap":
        result.masks["Face"] = np.ones((10, 10), dtype=bool)
    else:
        result.attributes["Shirt_coverage"] = 0.1
    storage = DataStorage(tmp_path, MaskStorage(tmp_path, "records"))
    with pytest.raises(StorageError):
        storage.save_person(result, person, 1, save_crop=True, save_overlay=True)
    assert not list(tmp_path.rglob("*.jpg")) and not storage.path.exists()


def test_failed_record_append_rolls_back_masks_and_images(tmp_path, monkeypatch):
    person = selected()
    storage = DataStorage(tmp_path, MaskStorage(tmp_path, "records"))
    append = storage._append

    def fail(_):
        raise StorageError("simulated append failure")

    monkeypatch.setattr(storage, "_append", fail)
    with pytest.raises(StorageError, match="append failure"):
        storage.save_person(fashion(person), person, 1, save_crop=True, save_overlay=True)
    assert not list(tmp_path.rglob("*.png")) and not list(tmp_path.rglob("*.jpg"))
    assert not storage.path.exists()
    monkeypatch.setattr(storage, "_append", append)
    result = storage.save_person(fashion(person), person, 1, save_crop=True, save_overlay=True)
    assert all((tmp_path / path).is_file() for path in result["paths"].values())
    assert (tmp_path / result["image"]).is_file() and (tmp_path / result["source_image"]).is_file()


def test_partial_jsonl_write_preserves_previous_record_and_removes_new_artifacts(
    tmp_path, monkeypatch
):
    storage = DataStorage(tmp_path, MaskStorage(tmp_path, "records"))
    first = selected(1)
    saved = storage.save_person(fashion(first), first, 1, save_crop=True, save_overlay=True)
    before = storage.path.read_bytes()
    original_open = Path.open

    class PartialWrite:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def write(self, data):
            self.stream.write(data[:12])
            self.stream.flush()
            raise OSError("partial record")

        def __exit__(self, *_):
            self.stream.close()

    def open_path(path, mode="r", *args, **kwargs):
        stream = original_open(path, mode, *args, **kwargs)
        return PartialWrite(stream) if path == storage.path and mode == "ab" else stream

    monkeypatch.setattr(Path, "open", open_path)
    second = selected(2)
    with pytest.raises(StorageError, match="JSON append failed"):
        storage.save_person(fashion(second), second, 1, save_crop=True, save_overlay=True)
    assert storage.path.read_bytes() == before
    assert all((tmp_path / path).exists() for path in saved["paths"].values())
    assert not list(tmp_path.glob("person-2*.jpg"))


def test_session_aggregates_use_analyzed_people_and_only_present_garments(tmp_path):
    session = SessionResults(tmp_path)
    storage = DataStorage(
        tmp_path, MaskStorage(tmp_path, "records", retain=False), session_id=session.session_id
    )
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    for frame_id in (0, 1):
        frame = FrameData(frame_id, frame_id / 30, image)
        tracks = [
            TrackedPerson(
                frame_id, frame.timestamp, pid + 10, pid, (2, 2, 12, 12), selected(pid).image
            )
            for pid in (1, 2, 3)
        ]
        session.observe(frame, tracks)
    for pid in (1, 2):
        person = selected(pid)
        session.confirm(person, frame, tracks)
        result = fashion(person) if pid == 1 else FashionResult(pid, 0, {}, {})
        saved = storage.save_person(
            result, person, frame.frame_id, save_crop=False, save_overlay=False
        )
        session.analyze(saved)
    files = session.export("completed", 2)
    document = json.loads((tmp_path / files["persons_json"]).read_text())
    aggregate = document["aggregates"]
    assert aggregate["tracked_people"] == 3 and aggregate["confirmed_people"] == 2
    assert aggregate["analyzed_people"] == 2 and aggregate["present_garments"] == 1
    assert set(aggregate["categories"]) == {"Shirt", "Hat"}
    assert aggregate["categories"]["Hat"]["present_people"] == 0
    assert aggregate["categories"]["Hat"]["mean_coverage_present"] is None
    assert aggregate["categories"]["Shirt"]["prevalence"] == 0.5
    assert aggregate["categories"]["Shirt"]["mean_coverage_present"] == 0.6
    assert aggregate["garment_color_counts"] == aggregate["person_color_counts"] == {"red": 1}
    assert document["persons"][0]["confirmation"]["frame_id"] == 0
    assert document["persons"][0]["confirmation"]["confirmation_frame_id"] == 1
    assert document["persons"][2]["fashion"] is None
    assert not list(tmp_path.rglob("*.png")) and not list(tmp_path.rglob("*.jpg"))
    with (tmp_path / files["categories_csv"]).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["label"] for row in rows} == {"Shirt", "Face", "Hat"}
    assert all(row["source_frame"] == "0" and row["mask_path"] == "" for row in rows)


def test_shoe_labels_and_below_threshold_regions_keep_distinct_presence(tmp_path):
    session = SessionResults(tmp_path)
    storage = DataStorage(
        tmp_path, MaskStorage(tmp_path, "records", retain=False), session_id=session.session_id
    )
    crop = np.zeros((100, 100, 3), dtype=np.uint8)
    crop[0] = (0, 0, 255)
    crop[1, :99] = (255, 0, 0)
    frame = FrameData(0, 0.0, crop)
    track = TrackedPerson(0, 0.0, 1, 0, (0, 0, 100, 100), crop)
    person = ConfirmedPerson(0, 0, 0.0, 1, track.bbox, crop)
    session.observe(frame, [track])
    session.confirm(person, frame, [track])
    left = np.zeros(crop.shape[:2], dtype=bool)
    right = left.copy()
    left[0] = True
    right[1, :99] = True
    masks = {"Left-shoe": left, "Right-shoe": right}
    attrs = AttributeExtractor(colors=True).extract(crop, masks)
    result = storage.save_person(
        FashionResult(0, 0, masks, attrs), person, 0, save_crop=False, save_overlay=False
    )
    session.analyze(result)
    left_category, right_category = result["categories"]
    assert left_category["coverage"] == 0.01 and left_category["present"]
    assert right_category["coverage"] == 0.0099 and not right_category["present"]
    assert left_category["color"] == "red" and right_category["color"] == "blue"
    files = session.export("completed", 1)
    doc = json.loads((tmp_path / files["persons_json"]).read_text())
    categories = doc["aggregates"]["categories"]
    assert categories["Left-shoe"]["prevalence"] == 1
    assert categories["Right-shoe"]["prevalence"] == 0
    assert categories["Right-shoe"]["predicted_people"] == 1
    assert doc["aggregates"]["garment_color_counts"] == {"red": 1}
    with (tmp_path / files["categories_csv"]).open(newline="", encoding="utf-8") as stream:
        rows = {row["label"]: row for row in csv.DictReader(stream)}
    assert rows["Left-shoe"]["present"] == "True"
    assert rows["Right-shoe"]["present"] == "False"
