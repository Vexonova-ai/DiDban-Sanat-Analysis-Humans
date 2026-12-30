"""Validate source provenance, rollback and identity-level structured statistics."""

import csv
import json
from pathlib import Path, PurePosixPath

import cv2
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
    assert not list(tmp_path.rglob("person.json"))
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
    assert not (tmp_path / "records/2").exists()


def test_observation_artifacts_preserve_semantics_and_source_pixels(tmp_path):
    storage = DataStorage(tmp_path, MaskStorage(tmp_path, "records"))
    labels = ["Hair", "Upper-clothes", "upper clothes", "Pants", "CON", "../../Aux"]
    expected_names = [
        "hair.png",
        "upper_clothes.png",
        "upper_clothes-2.png",
        "pants.png",
        "class_con.png",
        "class_aux.png",
    ]
    saved = []
    for frame in (0, 3):
        person = selected(frame=frame)
        masks = {}
        for row, label in enumerate(labels):
            height, width = person.image.shape[:2]
            region = np.zeros((height, width * 2), dtype=bool)[:, ::2]
            region[row, :4] = True
            masks[label] = region
        if frame:
            masks = dict(reversed(list(masks.items())))
        result = FashionResult(person.person_id, frame, masks, {"Hair_confidence": 0.8})
        record = storage.save_person(result, person, frame + 1, save_crop=True, save_overlay=True)
        saved.append(record)
        artifacts = record["artifacts"]
        folder = PurePosixPath(f"records/1/{frame}")
        assert record["source_image"] == str(folder / "person.jpg")
        assert record["image"] == str(folder / "person-overlay.jpg")
        assert json.loads((tmp_path / artifacts["metadata"]).read_text()) == record
        assert record["attributes"]["Hair_confidence"] == 0.8
        assert set(record["labels"]) == set(labels)
        assert record["paths"] == artifacts["class_masks"]
        parsing = cv2.imdecode(
            np.frombuffer((tmp_path / artifacts["parsing_mask"]).read_bytes(), np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        class_indices = {label: int(index) for index, label in artifacts["parsing_labels"].items()}
        assert parsing[-1, -1] == 0
        for label, name in zip(labels, expected_names, strict=True):
            assert record["paths"][label] == str(folder / "masks" / name)
            assert artifacts["parts"][label] == str(folder / "parts" / name)
            np.testing.assert_array_equal(parsing == class_indices[label], masks[label])
            part = cv2.imdecode(
                np.frombuffer((tmp_path / artifacts["parts"][label]).read_bytes(), np.uint8),
                cv2.IMREAD_UNCHANGED,
            )
            np.testing.assert_array_equal(part[:, :, 3] == 255, masks[label])
            np.testing.assert_array_equal(part[masks[label], :3], person.image[masks[label]])
            assert not part[~masks[label]].any()
        with pytest.raises(StorageError, match="duplicate"):
            storage.save_person(result, person, frame + 1, save_crop=True, save_overlay=True)
    assert all((tmp_path / record["source_image"]).exists() for record in saved)


@pytest.mark.parametrize("save_masks, save_crop", [(False, True), (True, False)])
def test_parts_respect_both_mask_and_crop_retention(tmp_path, save_masks, save_crop):
    storage = DataStorage(tmp_path, MaskStorage(tmp_path, "records", retain=save_masks))
    person = selected()
    result = storage.save_person(
        fashion(person), person, 1, save_crop=save_crop, save_overlay=False
    )
    artifacts = result["artifacts"]
    assert bool(result["source_image"]) == save_crop
    assert bool(artifacts["parsing_mask"]) == bool(artifacts["class_masks"]) == save_masks
    assert artifacts["parts"] == {} and not list(tmp_path.rglob("parts"))


def test_all_background_preserves_parsing_without_inventing_classes(tmp_path):
    storage = DataStorage(tmp_path, MaskStorage(tmp_path, "records"))
    person = selected()
    record = storage.save_person(
        FashionResult(1, 0, {}, {}), person, 1, save_crop=True, save_overlay=False
    )
    artifacts = record["artifacts"]
    assert artifacts["class_masks"] == artifacts["parsing_labels"] == artifacts["parts"] == {}
    parsing = cv2.imdecode(
        np.frombuffer((tmp_path / artifacts["parsing_mask"]).read_bytes(), np.uint8),
        cv2.IMREAD_UNCHANGED,
    )
    assert parsing.shape == person.image.shape[:2] and not parsing.any()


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
    assert document["artifact_index"] == {
        "1": {"0": "records/1/0/person.json"},
        "2": {"0": "records/2/0/person.json"},
    }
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
