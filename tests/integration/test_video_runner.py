"""Actual decoding, tracking and output codecs with injected test-only inference."""

import json
from threading import Event
from zipfile import ZipFile

import cv2
import numpy as np
import pytest

from src.core.schemas import Detection, FashionResult
from src.pipeline.video_runner import ModelPaths, RunOptions, VideoRunner


class SyntheticDetector:
    def __init__(self, *args, **kwargs):
        pass

    def detect(self, frame):
        return [Detection((8, 4, 24, 28), 0.9, frame.image[4:28, 8:24].copy())]


class SyntheticReID:
    def __init__(self, *args, **kwargs):
        pass

    def extract(self, image):
        return np.array([1.0, 0.0])


class SyntheticFashion:
    def __init__(self, *args, **kwargs):
        pass

    def predict(self, person):
        return FashionResult(
            person.person_id,
            person.frame_id,
            {"Shirt": np.ones(person.image.shape[:2], dtype=bool)},
            {"Shirt_present": True, "Shirt_color": "red"},
        )


@pytest.fixture
def input_video(tmp_path, monkeypatch):
    monkeypatch.setattr("src.detection.person_detector.PersonDetector", SyntheticDetector)
    monkeypatch.setattr("src.tracking.reid_model.ReIDModel", SyntheticReID)
    monkeypatch.setattr("src.fashion.fashion_model.FashionModel", SyntheticFashion)
    path = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (32, 32))
    assert writer.isOpened()
    for _ in range(25):
        writer.write(np.full((32, 32, 3), 100, dtype=np.uint8))
    writer.release()
    return path


def test_full_run_creates_playable_video_report_and_archive(tmp_path, input_video):
    output = tmp_path / "run"
    events = []
    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        input_video, output, RunOptions(), events.append, Event()
    )
    assert report["state"] == "completed" and report["frames"] == 25
    assert report["people"] == 1 and len(report["results"]) == 1
    source_frame = report["results"][0]["frame_id"]
    assert source_frame < 18  # selected provenance is not the confirmation frame
    record = json.loads((output / "records/results.jsonl").read_text())
    assert record["frame_id"] == source_frame
    capture = cv2.VideoCapture(str(output / "annotated.webm"))
    try:
        assert capture.isOpened() and capture.read()[0]
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 25
    finally:
        capture.release()
    with ZipFile(output / "results.zip") as archive:
        assert {"report.json", "annotated.webm", "person-0.jpg"} <= set(archive.namelist())
    assert events[-1]["frames"] == 25
    assert (output / report["results"][0]["source_image"]).is_file()
    assert "Shirt" in report["results"][0]["mask_colors"]


def test_cancel_releases_writer_and_produces_partial_report(tmp_path, input_video):
    cancel = Event()

    def emit(event):
        if event.get("frames") == 5:
            cancel.set()

    output = tmp_path / "cancelled"
    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        input_video, output, RunOptions(), emit, cancel
    )
    assert report["state"] == "cancelled" and report["frames"] == 5
    assert (output / "results.zip").is_file()


def test_invalid_video_fails_before_loading_models(tmp_path):
    invalid = tmp_path / "invalid.video"
    invalid.write_bytes(b"not a video")
    with pytest.raises(ValueError, match="decode"):
        VideoRunner(ModelPaths(invalid, invalid)).run(
            invalid, tmp_path / "bad", RunOptions(), lambda event: None, Event()
        )


def test_repeated_runs_reuse_models_without_reusing_identities(tmp_path, input_video):
    runner = VideoRunner(ModelPaths(input_video, input_video))
    first = runner.run(input_video, tmp_path / "first", RunOptions(), lambda _: None, Event())
    models = runner._inference
    second = runner.run(input_video, tmp_path / "second", RunOptions(), lambda _: None, Event())
    assert runner._inference is models
    assert first["results"] == second["results"]
    assert first["people"] == second["people"] == 1
    runner.run(input_video, tmp_path / "cpu", RunOptions(device="cpu"), lambda _: None, Event())
    assert runner._inference is not models


@pytest.mark.parametrize("width", [-1, 100, True, 1280.0])
def test_invalid_output_width(width):
    with pytest.raises(ValueError, match="Output width"):
        RunOptions(output_width=width)


@pytest.mark.parametrize(("limit", "width", "height"), [(640, 640, 26), (0, 800, 32)])
def test_output_resize_preserves_inference_coordinates(tmp_path, input_video, limit, width, height):
    video = tmp_path / "wide.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (800, 32))
    assert writer.isOpened()
    writer.write(np.full((32, 800, 3), 100, dtype=np.uint8))
    writer.release()
    root = tmp_path / "resized"
    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        video, root, RunOptions(output_width=limit), lambda _: None, Event()
    )
    assert report["output_width_limit"] == limit
    capture = cv2.VideoCapture(str(root / "annotated.webm"))
    try:
        success, frame = capture.read()
        assert success and frame.shape[:2] == (height, width)
    finally:
        capture.release()
