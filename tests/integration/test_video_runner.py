"""Actual decoding, tracking and output codecs with injected test-only inference."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from zipfile import ZipFile

import cv2
import numpy as np
import pytest

from src.core.schemas import Detection, FashionResult
from src.pipeline.dashboard import DashboardHandler, JobManager
from src.pipeline.preview import PreviewStore
from src.pipeline.video_runner import ModelPaths, RunOptions, VideoRunner
from tests.fixtures.dashboard_http import credentials, request, serve_dashboard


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
    previews = PreviewStore()
    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        input_video, output, RunOptions(), events.append, Event(), preview_store=previews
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
        assert {"report.json", "annotated.webm", "person-0.jpg", "preview.jpg"} <= set(
            archive.namelist()
        )
        assert archive.read("preview.jpg") == previews.snapshot().jpeg
    assert previews.snapshot().frame_id == 24
    assert report["preview_frame"] == 24
    assert not (output / "preview.jpg").exists()
    assert not (output / "preview-next.jpg").exists()
    assert events[-1]["frames"] == 25
    assert (output / report["results"][0]["source_image"]).is_file()
    assert "Shirt" in report["results"][0]["mask_colors"]


def test_cancel_releases_writer_and_produces_partial_report(tmp_path, input_video):
    cancel = Event()

    def emit(event):
        if event.get("frames") == 5:
            cancel.set()

    output = tmp_path / "cancelled"
    previews = PreviewStore()
    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        input_video, output, RunOptions(), emit, cancel, preview_store=previews
    )
    assert report["state"] == "cancelled" and report["frames"] == 5
    with ZipFile(output / "results.zip") as archive:
        assert archive.read("preview.jpg") == previews.snapshot().jpeg
    assert previews.snapshot().frame_id == 4
    assert report["preview_frame"] == 4
    assert not (output / "preview.jpg").exists()


def test_preview_encoding_failure_does_not_abort_analysis(tmp_path, input_video, monkeypatch):
    output = tmp_path / "run"
    events = []
    previews = PreviewStore()
    monkeypatch.setattr(previews, "publish", lambda *args: False)
    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        input_video, output, RunOptions(), events.append, Event(), preview_store=previews
    )
    assert report["state"] == "completed" and report["frames"] == 25
    assert "encoding failed" in report["preview_warning"]
    assert report["preview_frame"] is None
    assert "encoding failed" in events[-1]["preview_warning"]
    assert previews.snapshot() is None
    with ZipFile(output / "results.zip") as archive:
        assert "annotated.webm" in archive.namelist() and "preview.jpg" not in archive.namelist()


def test_http_preview_does_not_block_runner_and_is_evicted_on_next_job(
    tmp_path, input_video, monkeypatch
):
    # Gate real publication and one HTTP request to guarantee overlap on every platform.
    first_attempt, allow_first, first_ready, advance = (Event() for _ in range(4))
    reader_waiting, release_reader = Event(), Event()
    publish = PreviewStore.publish
    respond = DashboardHandler._preview_response

    def gated_publish(store, frame_id, image):
        if frame_id == 0:
            first_attempt.set()
            assert allow_first.wait(10)
        result = publish(store, frame_id, image)
        if frame_id == 0:
            first_ready.set()
            assert advance.wait(10)
        return result

    def gated_response(handler, preview):
        if handler.headers.get("X-Test-Slow-Reader"):
            reader_waiting.set()
            assert release_reader.wait(10)
        respond(handler, preview)

    monkeypatch.setattr(PreviewStore, "publish", gated_publish)
    monkeypatch.setattr(DashboardHandler, "_preview_response", gated_response)
    manager = JobManager(tmp_path / "dashboard", VideoRunner(ModelPaths(input_video, input_video)))
    with serve_dashboard(manager) as server, ThreadPoolExecutor(max_workers=1) as readers:
        try:
            headers = credentials(server)
            code, _, body = request(
                server, "POST", "/api/uploads", input_video.read_bytes(), headers
            )
            assert code == 200
            payload = json.dumps({"upload_id": json.loads(body)["upload_id"]})
            code, _, body = request(server, "POST", "/api/jobs", payload, headers)
            assert code == 202
            job = json.loads(body)["id"]
            path = f"/artifacts/{job}/preview.jpg"
            assert first_attempt.wait(5)
            assert request(server, "GET", path, headers=headers)[0] == 404
            assert "preview" not in manager.snapshot(job)
            assert request(server, "GET", path)[0] == 403
            allow_first.set()
            assert first_ready.wait(5)
            first = manager.preview(job)
            assert first.frame_id == 0 and manager.snapshot(job)["preview_frame"] == 0

            slow_headers = dict(headers, **{"X-Test-Slow-Reader": "1"})
            pending = readers.submit(request, server, "GET", path, None, slow_headers)
            assert reader_waiting.wait(5)
            advance.set()
            manager.thread.join(5)
            assert not manager.thread.is_alive()
            status = manager.snapshot(job)
            assert status["state"] == "completed" and status["preview_frame"] == 24

            code, info, jpeg = request(server, "GET", path, headers=headers)
            assert code == 200 and info["Content-Type"] == "image/jpeg"
            assert info["Content-Length"] == str(len(jpeg)) and info["X-Preview-Frame"] == "24"
            assert cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR) is not None
            ranged = dict(headers, Range="bytes=0-9")
            code, info, part = request(server, "GET", path, headers=ranged)
            assert code == 206 and part == jpeg[:10]
            assert info["Content-Range"] == f"bytes 0-9/{len(jpeg)}"
            assert (
                request(server, "GET", path, headers=dict(headers, Range="bytes=9999999-"))[0]
                == 416
            )
            assert not pending.done()
            release_reader.set()
            code, info, old_jpeg = pending.result(5)
            assert code == 200 and info["X-Preview-Frame"] == "0" and old_jpeg == first.jpeg

            with ZipFile(manager.root / job / "results.zip") as archive:
                assert archive.read("preview.jpg") == jpeg
                assert (
                    "annotated.webm" in archive.namelist() and "report.json" in archive.namelist()
                )
            assert not (manager.root / job / "preview.jpg").exists()
            assert not (manager.root / job / "preview-next.jpg").exists()

            # A new job never inherits the previous image, even before its first frame.
            allow_first.clear()
            first_attempt.clear()
            code, _, body = request(server, "POST", "/api/jobs", payload, headers)
            assert code == 202
            second_job = json.loads(body)["id"]
            assert first_attempt.wait(5)
            assert request(server, "GET", path, headers=headers)[0] == 404
            assert "preview" not in manager.snapshot(job)
            second_path = f"/artifacts/{second_job}/preview.jpg"
            assert request(server, "GET", second_path, headers=headers)[0] == 404
            assert (
                request(server, "POST", f"/api/jobs/{second_job}/cancel", "{}", headers)[0] == 200
            )
            allow_first.set()
            manager.thread.join(5)
            assert not manager.thread.is_alive()
            assert manager.snapshot(second_job)["state"] == "cancelled"
            assert request(server, "GET", second_path, headers=headers)[0] == 200
            assert (manager.root / second_job / "results.zip").is_file()
        finally:
            allow_first.set()
            advance.set()
            release_reader.set()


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
