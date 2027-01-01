"""Actual decoding, tracking and output codecs with injected test-only inference."""

import csv
import json
import multiprocessing
import signal
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from threading import Event
from time import monotonic, sleep
from urllib.parse import urlencode
from zipfile import ZipFile

import cv2
import numpy as np
import pytest

from scripts.analyze_video import main as analyze_main
from scripts.benchmark import main as benchmark_main
from scripts.check_tracking import main as tracking_main
from src.core.exceptions import InvalidFrameError, StorageError
from src.core.schemas import Detection, FashionResult
from src.detection import live_video_reader as live_module
from src.detection.live_video_reader import LiveSource
from src.detection.video_reader import VideoReader
from src.fashion.attribute_extractor import AttributeExtractor
from src.pipeline.benchmark import BenchmarkOptions, BenchmarkRunner
from src.pipeline.configuration import LIVE_RETENTION_OFF
from src.pipeline.dashboard import DashboardHandler, JobManager
from src.pipeline.preview import PreviewStore
from src.pipeline.profiling import RunProfiler
from src.pipeline.video_runner import ModelPaths, RunOptions, VideoRunner
from tests.fixtures.dashboard_http import credentials, request, serve_dashboard
from tests.fixtures.live_capture import mock_opencv_worker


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


@pytest.mark.parametrize("mode", ["sequential", "threaded"])
def test_live_frames_use_the_shared_ordered_pipeline(tmp_path, input_video, monkeypatch, mode):
    monkeypatch.setattr(live_module, "_capture_worker", mock_opencv_worker)
    frames = []

    class Detector(SyntheticDetector):
        def detect(self, frame):
            frames.append((frame.frame_id, frame.timestamp, int(frame.image[0, 0, 0])))
            return super().detect(frame)

    monkeypatch.setattr("src.detection.person_detector.PersonDetector", Detector)
    profiler = RunProfiler()
    options = RunOptions(
        device="cpu",
        execution_mode=mode,
        queue_size=1,
        max_frames=8,
        confirmation_frames=2,
        warmup_models=False,
        **LIVE_RETENTION_OFF,
    )

    def present(image, stats):
        sleep(0.04)

    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        LiveSource(0),
        tmp_path / "live",
        options,
        lambda _: None,
        Event(),
        profiler=profiler,
        frame_sink=present,
        preview_store=PreviewStore(),
    )
    assert report["state"] == "completed" and report["termination_reason"] == "frame_limit"
    assert report["frames"] == report["decoded_frames"] == report["tracked_frames"] == 8
    assert [frame for frame, _, _ in frames] == list(range(8))
    assert [pixel for _, _, pixel in frames] == list(range(1, 9))
    stamps = [stamp for _, stamp, _ in frames]
    assert stamps[0] == 0 and all(
        first < second for first, second in zip(stamps, stamps[1:], strict=False)
    )
    assert report["source_reported_frames"] is report["total"] is None
    assert report["source_state"] == "stopped" and report["capture_fps"] > 0
    assert report["source_fps_estimated"] and report["skipped_frames"] == 0
    assert report["preview_frame"] is not None and not report["preview_saved"]
    if mode == "threaded":
        queues = profiler.report()["queues"]
        assert all(queue["peak_depth"] == 1 and queue["capacity"] == 1 for queue in queues.values())
    with ZipFile(tmp_path / "live/results.zip") as archive:
        assert "persons.json" in archive.namelist()
        assert not any(name.endswith((".jpg", ".png", ".webm")) for name in archive.namelist())


def test_live_interruption_finalizes_processed_prefix(tmp_path, input_video, monkeypatch):
    monkeypatch.setattr(live_module, "_capture_worker", mock_opencv_worker)
    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        LiveSource(1),
        tmp_path / "interrupted",
        RunOptions(
            device="cpu",
            live_reconnect_attempts=1,
            warmup_models=False,
            **LIVE_RETENTION_OFF,
        ),
        lambda _: None,
        Event(),
    )
    assert report["state"] == "failed" and report["termination_reason"] == "live_disconnected"
    assert report["queue_capacity"] == 1
    assert report["source_reconnects"] == 1 and report["source_state"] == "failed"
    assert report["frames"] == report["decoded_frames"] == 2
    assert (tmp_path / "interrupted/results.zip").is_file()


def test_continuous_camera_exceeds_previous_cap_and_releases_workers(
    tmp_path, input_video, monkeypatch
):
    monkeypatch.setattr(live_module, "_capture_worker", mock_opencv_worker)
    runner = VideoRunner(ModelPaths(input_video, input_video))
    options = RunOptions(device="cpu", warmup_models=False, **LIVE_RETENTION_OFF)
    original_children = {child.pid for child in multiprocessing.active_children()}
    for frames in (305, 3):
        cancel = Event()
        root = tmp_path / f"camera-{frames}"

        def present(_image, status, *, frames=frames, cancel=cancel):
            if status["frames"] == frames:
                cancel.set()

        result = runner.run(
            LiveSource(0), root, options, lambda _: None, cancel, frame_sink=present
        )
        assert result["frames"] == frames and result["total"] is None
        assert result["termination_reason"] == "cancelled" and result["source_state"] == "stopped"
        assert {child.pid for child in multiprocessing.active_children()} == original_children
        with ZipFile(root / "results.zip") as archive:
            assert archive.testzip() is None
            assert json.loads(archive.read("persons.json"))["processed_frames"] == frames


def test_cli_live_source_defaults_and_explicit_retention(tmp_path, input_video, monkeypatch):
    monkeypatch.setattr(live_module, "_capture_worker", mock_opencv_worker)
    options_seen = []
    original_run = VideoRunner.run

    def run(self, source, root, options, emit, cancel, **kwargs):
        options_seen.append(options)
        assert isinstance(source, LiveSource)

        def present(_image, status):
            if status["frames"] == 2:
                cancel.set()

        kwargs["frame_sink"] = present
        return original_run(self, source, root, options, emit, cancel, **kwargs)

    monkeypatch.setattr(VideoRunner, "run", run)
    common = [
        "--camera",
        "0",
        "--detector-weights",
        str(input_video),
        "--no-reid",
        "--no-fashion",
        "--device",
        "cpu",
        "--output",
        str(tmp_path / "cli-live"),
        "--no-warmup-models",
    ]
    assert analyze_main(common) == 130
    assert analyze_main([*common, "--export", "--format", "avi", "--read-timeout", "3"]) == 130
    assert all(options.max_frames is None for options in options_seen)
    assert all(not getattr(options_seen[0], field) for field in LIVE_RETENTION_OFF)
    assert options_seen[1].export_video and not options_seen[1].save_crops
    assert options_seen[1].live_read_timeout == 3
    (video,) = (tmp_path / "cli-live").rglob("annotated.avi")
    capture = cv2.VideoCapture(str(video))
    try:
        assert capture.isOpened()
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 2
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(30)
    finally:
        capture.release()


def test_live_dashboard_explorer_keeps_committed_person_after_cancellation(
    tmp_path, input_video, monkeypatch
):
    monkeypatch.setattr(live_module, "_capture_worker", mock_opencv_worker)
    blocked, resume = Event(), Event()
    fashion_calls = []

    class Detector(SyntheticDetector):
        def detect(self, frame):
            if frame.frame_id == 7:
                blocked.set()
                assert resume.wait(10)
            return super().detect(frame)

    class Fashion(SyntheticFashion):
        def predict(self, person):
            fashion_calls.append((person.person_id, person.frame_id))
            return super().predict(person)

    monkeypatch.setattr("src.detection.person_detector.PersonDetector", Detector)
    monkeypatch.setattr("src.fashion.fashion_model.FashionModel", Fashion)
    manager = JobManager(
        tmp_path / "dashboard",
        VideoRunner(ModelPaths(input_video, input_video)),
        RunOptions(device="cpu", confirmation_frames=2, warmup_models=False),
    )
    with serve_dashboard(manager) as server:
        headers = credentials(server)
        try:
            status, _, started = request(
                server,
                "POST",
                "/api/jobs",
                json.dumps(
                    {
                        "source": {"type": "camera", "index": 0},
                        "max_frames": 20,
                        "save_crops": True,
                        "save_masks": True,
                        "save_overlays": True,
                        "preview": True,
                    }
                ),
                headers,
            )
            assert status == 202
            key = json.loads(started)["id"]
            assert blocked.wait(8)
            base = f"/api/explorer/sessions/{key}/persons"
            deadline = monotonic() + 5
            while True:
                status, _, body = request(server, "GET", base, headers=headers)
                assert status == 200
                ids = json.loads(body)["persons"]
                if ids or monotonic() >= deadline:
                    break
                sleep(0.02)
            (person_id,) = ids
            route = f"{base}/{person_id}"
            status, _, body = request(server, "GET", route, headers=headers)
            assert status == 200 and manager.state(key) == "running"
            active = json.loads(body)
            source_frame = active["source"]["frame_id"]
            assert source_frame < active["source"]["confirmation_frame_id"]
            assert {item["kind"] for item in active["files"] if item["available"]} == {
                "source",
                "overlay",
                "parsing",
                "mask",
                "part",
                "metadata",
            }
            (crop,) = [item["path"] for item in active["files"] if item["kind"] == "source"]
            original = request(
                server, "GET", f"{route}/file?{urlencode({'path': crop})}", headers=headers
            )
            gallery = request(server, "GET", f"/artifacts/{key}/{crop}", headers=headers)
            assert original[0] == gallery[0] == 200 and original[2] == gallery[2]
            assert (
                request(server, "GET", f"/artifacts/{key}/preview.jpg", headers=headers)[0] == 200
            )
            assert request(server, "POST", f"/api/jobs/{key}/cancel", "{}", headers)[0] == 200
        finally:
            resume.set()
        manager.thread.join(8)
        assert not manager.thread.is_alive() and manager.state(key) == "cancelled"
        status, _, body = request(server, "GET", route, headers=headers)
        assert status == 200 and json.loads(body)["files"] == active["files"]
        status, _, body = request(server, "GET", f"{route}/zip", headers=headers)
        assert status == 200
        with ZipFile(BytesIO(body)) as archive:
            assert archive.testzip() is None
            names = set(archive.namelist())
            assert names == {item["path"] for item in active["files"]}
        manifest = json.loads((manager.root / key / "persons.json").read_text())
        assert manifest["artifact_index"][str(person_id)][str(source_frame)] in names
        assert fashion_calls == [(person_id, source_frame)]


def test_full_run_creates_playable_video_report_and_archive(tmp_path, input_video):
    output = tmp_path / "run"
    output.mkdir()
    events = []
    previews = PreviewStore()
    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        input_video, output, RunOptions(), events.append, Event(), preview_store=previews
    )
    assert report["state"] == "completed" and report["frames"] == 25
    assert report["termination_reason"] == "decoder_end"
    assert report["source_frame_count_status"] == "matched"
    assert report["decoded_frames"] == report["detected_frames"] == report["tracked_frames"] == 25
    assert report["abandoned_frames"] == report["skipped_frames"] == 0
    assert report["people"] == 1 and len(report["results"]) == 1
    assert report["active_tracks"] == report["confirmed"] == report["analyzed"] == 1
    assert report["pending_tracks"] == 0
    assert any(event.get("pending_tracks", 0) > 0 for event in events)
    assert report["encoding"]["verified_frames"] == report["frames"]
    assert report["encoding"]["submitted_frames"] == report["frames"]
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
        artifacts = record["artifacts"]
        expected = {
            "report.json",
            "annotated.webm",
            "preview.jpg",
            artifacts["metadata"],
            artifacts["source_image"],
            artifacts["overlay_image"],
            artifacts["parsing_mask"],
            artifacts["class_masks"]["Shirt"],
            artifacts["parts"]["Shirt"],
        }
        assert expected <= set(archive.namelist())
        assert all(archive.namelist().count(name) == 1 for name in expected)
        assert json.loads(archive.read(artifacts["metadata"])) == record
        assert archive.read("preview.jpg") == previews.snapshot().jpeg
    assert previews.snapshot().frame_id == 24
    assert report["preview_frame"] == 24
    assert not (output / "preview.jpg").exists()
    assert not (output / "preview-next.jpg").exists()
    assert events[-1]["frames"] == 25
    assert (output / report["results"][0]["source_image"]).is_file()
    assert "Shirt" in report["results"][0]["mask_colors"]
    with ZipFile(output / "results.zip") as archive:
        assert {"persons.json", "persons.csv", "categories.csv", "aggregates.csv"} <= set(
            archive.namelist()
        )
    document = json.loads((output / "persons.json").read_text())
    assert document["session_id"] == report["session_id"] == record["session_id"]
    assert document["persons"][0]["confirmation"]["frame_id"] == source_frame
    assert document["artifact_index"] == {"0": {str(source_frame): artifacts["metadata"]}}
    with (output / "persons.csv").open(newline="", encoding="utf-8") as stream:
        (person_row,) = csv.DictReader(stream)
    with (output / "categories.csv").open(newline="", encoding="utf-8") as stream:
        (class_row,) = csv.DictReader(stream)
    assert person_row["source_image"] == record["source_image"]
    assert person_row["overlay_image"] == record["image"]
    assert class_row["mask_path"] == record["paths"]["Shirt"]


def test_metadata_only_cli_retains_no_image_artifacts(tmp_path, input_video, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A metadata-only headless run must not initialize a video or preview encoder")

    monkeypatch.setattr("src.storage.video_encoder.VideoEncoder", forbidden)
    monkeypatch.setattr(PreviewStore, "publish", forbidden)
    output = tmp_path / "metadata"
    assert (
        analyze_main(
            [
                str(input_video),
                "--detector-weights",
                str(input_video),
                "--reid-weights",
                str(input_video),
                "--device",
                "cpu",
                "--metadata-only",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    (session,) = output.iterdir()
    report = json.loads((session / "report.json").read_text())
    (result,) = report["results"]
    assert report["video"] is None and not report["preview_saved"]
    assert report["encoding"] is None and report["preview_frame"] is None
    assert result["image"] is result["source_image"] is None and result["paths"] == {}
    assert result["categories"][0]["mask_path"] is None
    assert (session / result["artifacts"]["metadata"]).is_file()
    assert report["aggregates"]["analyzed_people"] == 1
    image_suffixes = {".jpg", ".png", ".webm", ".avi", ".mp4"}
    assert not any(path.suffix in image_suffixes for path in session.rglob("*"))
    with ZipFile(session / "results.zip") as archive:
        assert not any(name.endswith(tuple(image_suffixes)) for name in archive.namelist())
        assert "persons.json" in archive.namelist() and "categories.csv" in archive.namelist()


@pytest.mark.parametrize("mode", ["sequential", "threaded"])
def test_premature_decoder_end_preserves_failed_prefix(tmp_path, input_video, monkeypatch, mode):
    read = VideoReader.read

    def premature_end(reader):
        return None if reader._index == 18 else read(reader)

    monkeypatch.setattr(VideoReader, "read", premature_end)
    profiler = RunProfiler()
    root = tmp_path / "early-end"
    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        input_video,
        root,
        RunOptions(device="cpu", execution_mode=mode, video_format="avi"),
        lambda _: None,
        Event(),
        profiler=profiler,
    )
    assert report["state"] == "failed"
    assert report["termination_reason"] == "decoder_ended_before_reported_count"
    assert report["source_frame_count_status"] == "overreported_or_incomplete"
    assert "metadata may be inaccurate" in report["error"]
    assert report["frames"] == report["decoded_frames"] == 18
    assert report["source_reported_frames"] == 25
    assert report["abandoned_frames"] == report["skipped_frames"] == 0
    assert report["encoding"]["verified_frames"] == 18
    assert profiler.report()["failure_stage"] == "decode"
    document = json.loads((root / "persons.json").read_text())
    assert document["state"] == "failed" and document["processed_frames"] == 18
    with ZipFile(root / "results.zip") as archive:
        assert archive.testzip() is None
        assert json.loads(archive.read("report.json"))["state"] == "failed"


@pytest.mark.parametrize(
    ("reported_count", "limit", "end", "state", "reason", "count_status"),
    [
        (25, 10, 18, "completed", "frame_limit", "not_verified"),
        (25, 20, 18, "failed", "decoder_ended_before_reported_count", "overreported_or_incomplete"),
        (
            25,
            None,
            0,
            "failed",
            "decoder_ended_before_reported_count",
            "overreported_or_incomplete",
        ),
        (0, None, 0, "failed", "no_decodable_frames", "unavailable"),
        (0, None, 25, "completed", "decoder_end", "unavailable"),
        (10, None, 25, "completed", "decoder_end", "underreported"),
        (10, 15, 25, "completed", "frame_limit", "underreported"),
    ],
)
def test_source_count_metadata_and_termination(
    tmp_path, input_video, monkeypatch, reported_count, limit, end, state, reason, count_status
):
    capture = cv2.VideoCapture
    read = VideoReader.read

    class ReportedCountCapture:
        def __init__(self, path):
            self.capture = capture(path)

        def get(self, property_id):
            if property_id == cv2.CAP_PROP_FRAME_COUNT:
                return reported_count
            return self.capture.get(property_id)

        def __getattr__(self, name):
            return getattr(self.capture, name)

    monkeypatch.setattr(cv2, "VideoCapture", ReportedCountCapture)
    monkeypatch.setattr(
        VideoReader, "read", lambda reader: None if reader._index == end else read(reader)
    )
    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        input_video,
        tmp_path / "metadata",
        RunOptions(device="cpu", max_frames=limit, export_video=False, save_preview=False),
        lambda _: None,
        Event(),
    )
    assert (report["state"], report["termination_reason"], report["source_frame_count_status"]) == (
        state,
        reason,
        count_status,
    )
    assert report["frames"] == (min(end, limit) if limit is not None else end)
    assert bool(report["error"]) == (state == "failed")
    if count_status == "underreported" or (count_status == "unavailable" and state == "completed"):
        assert report["source_metadata_warning"]


def test_early_decoder_end_reaches_cli_and_dashboard_failure(
    tmp_path, input_video, monkeypatch, capsys
):
    read = VideoReader.read
    monkeypatch.setattr(
        VideoReader, "read", lambda reader: None if reader._index == 18 else read(reader)
    )
    assert (
        analyze_main(
            [
                str(input_video),
                "--detector-weights",
                str(input_video),
                "--reid-weights",
                str(input_video),
                "--device",
                "cpu",
                "--metadata-only",
                "--output",
                str(tmp_path / "cli"),
            ]
        )
        == 1
    )
    assert "decoder stopped after 18 frames" in capsys.readouterr().err
    manager = JobManager(tmp_path / "dashboard", VideoRunner(ModelPaths(input_video, input_video)))
    with serve_dashboard(manager) as server:
        headers = credentials(server)
        status, _, body = request(server, "POST", "/api/uploads", input_video.read_bytes(), headers)
        assert status == 200
        upload = json.loads(body)["upload_id"]
        payload = json.dumps({"upload_id": upload, "device": "cpu", "preset": "performance"})
        status, _, body = request(server, "POST", "/api/jobs", payload, headers)
        assert status == 202
        key = json.loads(body)["id"]
        manager.thread.join(10)
        status, _, body = request(server, "GET", f"/api/jobs/{key}", headers=headers)
        assert status == 200
        snapshot = json.loads(body)
        assert snapshot["state"] == "failed" and snapshot["phase"] == "Analysis failed"
        assert snapshot["termination_reason"] == "decoder_ended_before_reported_count"
        assert snapshot["frames"] == 18 and snapshot["download"] == "results.zip"
        assert "metadata may be inaccurate" in snapshot["error"]
        status, _, body = request(server, "GET", f"/artifacts/{key}/report.json", headers=headers)
        assert status == 200 and json.loads(body)["state"] == "failed"


def test_benchmark_rejects_a_premature_end_in_measured_trial(tmp_path, input_video, monkeypatch):
    read = VideoReader.read
    monkeypatch.setattr(
        VideoReader, "read", lambda reader: None if reader._index == 18 else read(reader)
    )
    report = BenchmarkRunner(
        ModelPaths(input_video, input_video),
        RunOptions(device="cpu", export_video=False),
        BenchmarkOptions(repeats=1, warmup_frames=5),
    ).run(input_video, tmp_path / "benchmark", Event(), lambda _: None)
    assert report["state"] == "failed"
    trial = report["trials"][0]
    assert trial["warmup"]["termination_reason"] == "frame_limit"
    measured = trial["measurement"]
    assert measured["state"] == "failed" and measured["frames"] == 18
    assert measured["termination_reason"] == "decoder_ended_before_reported_count"
    assert measured["error"] and measured["profile"]["failure_stage"] == "decode"
    assert not report["comparison"]["eligible"]
    assert report["comparison"]["threaded_speedup_ratio"] is None


def test_cli_cancellation_and_decoder_exception_exit_codes(
    tmp_path, input_video, monkeypatch, capsys
):
    read = VideoReader.read

    def interrupt(reader):
        frame = read(reader)
        if frame is not None and frame.frame_id == 5:
            signal.raise_signal(signal.SIGINT)
        return frame

    arguments = [
        str(input_video),
        "--detector-weights",
        str(input_video),
        "--reid-weights",
        str(input_video),
        "--execution-mode",
        "sequential",
        "--device",
        "cpu",
        "--metadata-only",
        "--output",
        str(tmp_path / "cli"),
    ]
    monkeypatch.setattr(VideoReader, "read", interrupt)
    assert analyze_main(arguments) == 130
    assert "Termination: cancelled" in capsys.readouterr().out
    (session,) = (tmp_path / "cli").iterdir()
    report = json.loads((session / "report.json").read_text())
    assert report["state"] == "cancelled" and report["frames"] == 5
    assert report["abandoned_frames"] == 1

    def broken_decode(reader):
        raise InvalidFrameError("The decoder returned an invalid image")

    monkeypatch.setattr(VideoReader, "read", broken_decode)
    assert analyze_main(arguments) == 1
    assert "decoder_failure" in capsys.readouterr().err


def test_people_free_video_completes_with_empty_structured_results(
    tmp_path, input_video, monkeypatch
):
    class EmptyDetector(SyntheticDetector):
        def detect(self, frame):
            return []

    monkeypatch.setattr("src.detection.person_detector.PersonDetector", EmptyDetector)
    output = tmp_path / "no-people"
    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        input_video, output, RunOptions(device="cpu", export_video=False), lambda _: None, Event()
    )
    assert report["state"] == "completed" and report["frames"] == 25
    assert report["people"] == report["confirmed"] == report["analyzed"] == 0
    assert report["results"] == report["gallery"] == []
    document = json.loads((output / "persons.json").read_text())
    assert document["persons"] == [] and document["aggregates"] == report["aggregates"]
    for name in ("persons.csv", "categories.csv", "aggregates.csv"):
        assert len((output / name).read_text().splitlines()) == 1


def test_two_people_keep_distinct_source_frames_crops_masks_and_colors(
    tmp_path, input_video, monkeypatch
):
    class Detector(SyntheticDetector):
        def detect(self, frame):
            boxes = [(8, 8, 24, 32), (32, 8, 48, 32)]
            return [
                Detection(box, 0.9, frame.image[box[1] : box[3], box[0] : box[2]].copy())
                for box in boxes
            ]

    class Fashion(SyntheticFashion):
        def predict(self, person):
            label = "Shirt" if person.bbox[0] < 30 else "Pants"
            masks = {label: np.ones(person.image.shape[:2], dtype=bool)}
            attrs = AttributeExtractor(colors=True).extract(person.image, masks)
            return FashionResult(person.person_id, person.frame_id, masks, attrs)

    monkeypatch.setattr("src.detection.person_detector.PersonDetector", Detector)
    monkeypatch.setattr("src.fashion.fashion_model.FashionModel", Fashion)
    source = tmp_path / "two.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    assert writer.isOpened()
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    frame[8:32, 8:24] = (0, 0, 255)
    frame[8:32, 32:48] = (255, 0, 0)
    for _ in range(25):
        writer.write(frame)
    writer.release()
    output = tmp_path / "two-session"
    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        source,
        output,
        RunOptions(device="cpu", use_reid=False, export_video=False),
        lambda _: None,
        Event(),
    )
    assert report["people"] == report["confirmed"] == 2
    assert report["aggregates"]["garment_color_counts"] == {"blue": 1, "red": 1}
    assert len({record["person_id"] for record in report["results"]}) == 2
    for result in report["results"]:
        (category,) = result["categories"]
        color = "red" if result["bbox"][0] < 30 else "blue"
        assert category["color"] == color and category["coverage"] == 1
        assert result["frame_id"] < result["confirmation_frame_id"]
        mask = cv2.imdecode(
            np.frombuffer((output / category["mask_path"]).read_bytes(), np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        assert mask.shape == (result["crop_height"], result["crop_width"]) and (mask == 255).all()
    document = json.loads((output / "persons.json").read_text())
    assert {person["person_id"] for person in document["persons"]} == {
        record["person_id"] for record in report["results"]
    }
    assert len(document["artifact_index"]) == 2
    assert {record["artifacts"]["metadata"] for record in report["results"]} == {
        path
        for observations in document["artifact_index"].values()
        for path in observations.values()
    }


@pytest.mark.parametrize("export", [False, True])
def test_standalone_headless_processing_and_optional_export(
    tmp_path, input_video, monkeypatch, export
):
    def forbidden(*args):
        pytest.fail("Headless processing must never open a GUI")

    monkeypatch.setattr(cv2, "namedWindow", forbidden)
    output = tmp_path / "cli"
    args = [
        str(input_video),
        "--detector-weights",
        str(input_video),
        "--reid-weights",
        str(input_video),
        "--device",
        "cpu",
        "--headless",
        "--output",
        str(output),
    ]
    if export:
        args += ["--export", "--format", "avi"]
    assert analyze_main(args) == 0
    (session,) = output.iterdir()
    report = json.loads((session / "report.json").read_text())
    assert report["frames"] == 25 and report["termination_reason"] == "decoder_end"
    assert report["device"] == "cpu" and report["display_wait_seconds"] == 0
    assert report["video"] == ("annotated.avi" if export else None)
    with ZipFile(session / "results.zip") as archive:
        assert ("annotated.avi" in archive.namelist()) is export
        assert "report.json" in archive.namelist()
    if export:
        capture = cv2.VideoCapture(str(session / "annotated.avi"))
        try:
            assert capture.isOpened() and capture.read()[0]
            assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 25
        finally:
            capture.release()
    else:
        assert not list(session.glob("annotated.*"))


def test_tracking_diagnostic_uses_shared_runner_with_legacy_defaults(tmp_path, input_video):
    output = tmp_path / "legacy"
    assert (
        tracking_main(
            [
                str(input_video),
                "--detector-weights",
                str(input_video),
                "--reid-weights",
                str(input_video),
                "--device",
                "cpu",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    (session,) = output.iterdir()
    report = json.loads((session / "report.json").read_text())
    assert session.name.startswith("tracking-check-")
    assert report["execution_mode"] == "sequential" and report["video"] == "annotated.avi"
    assert report["tracked_observations"] >= 15 and len(report["confirmations"]) == 1
    assert report["elapsed_seconds"] == report["elapsed"]


def test_standalone_reports_missing_or_invalid_input(tmp_path, input_video, capsys):
    with pytest.raises(SystemExit) as failure:
        analyze_main([str(tmp_path / "absent.avi")])
    assert failure.value.code == 2
    assert "Required local file is missing" in capsys.readouterr().err
    invalid = tmp_path / "invalid.avi"
    invalid.write_bytes(b"not a video")
    assert (
        analyze_main(
            [
                str(invalid),
                "--detector-weights",
                str(input_video),
                "--reid-weights",
                str(input_video),
                "--output",
                str(tmp_path / "cli"),
            ]
        )
        == 1
    )
    assert "Cannot decode" in capsys.readouterr().err


def test_live_frame_sink_receives_every_annotated_frame(tmp_path, input_video):
    received = []
    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        input_video,
        tmp_path / "sink",
        RunOptions(device="cpu", export_video=False),
        lambda _: None,
        Event(),
        frame_sink=lambda image, stats: received.append((image, stats)),
    )
    assert [stats["frames"] for _, stats in received] == list(range(1, 26))
    assert all(stats["total"] == 25 and stats["input_fps"] == 30 for _, stats in received)
    assert all(stats["processing_fps"] > 0 for _, stats in received)
    assert report["video"] is None and report["display_wait_seconds"] >= 0
    assert report["display_fps"] is None and report["displayed_frames"] == 0


@pytest.mark.parametrize("mode", ["sequential", "threaded"])
def test_profiled_runner_metrics_match_actual_stage_and_frame_counts(tmp_path, input_video, mode):
    profiler = RunProfiler()
    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        input_video,
        tmp_path / mode,
        RunOptions(device="cpu", execution_mode=mode, queue_size=2, video_format="avi"),
        lambda _: None,
        Event(),
        profiler=profiler,
    )
    metrics = profiler.report()
    assert metrics["frame_counts"] == {
        "decoded": 25,
        "detected": 25,
        "tracked": 25,
        "processed": 25,
        "abandoned": 0,
    }
    for stage in ("decode", "detection", "tracking", "render", "encode"):
        assert metrics["stage_seconds"][stage]["count"] == 25
        assert metrics["stage_seconds"][stage]["p99"] >= 0
    for stage in ("fashion", "storage"):
        assert metrics["stage_seconds"][stage]["count"] == 1
    assert metrics["latency_seconds"]["count"] == 25
    assert metrics["latency_seconds"]["p99"] >= metrics["latency_seconds"]["p50"]
    times = metrics["timing_seconds"]
    assert times["total"] == pytest.approx(
        times["startup"] + times["processing"] + times["finalization"]
    )
    assert metrics["throughput"]["processing_fps"] == pytest.approx(25 / times["processing"])
    assert report["input_fps"] == report["output_playback_fps"] == 30
    assert report["display_fps"] is None
    if mode == "threaded":
        assert len(metrics["queues"]) == 2
        assert all(
            queue["enqueued"] == queue["dequeued"] == 25 for queue in metrics["queues"].values()
        )
    else:
        assert metrics["queues"] == {}


def test_display_rate_uses_actual_presentation_timestamps(tmp_path, input_video):
    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        input_video,
        tmp_path / "display",
        RunOptions(device="cpu", max_frames=5, export_video=False),
        lambda _: None,
        Event(),
        frame_sink=lambda image, stats: 10.0 + stats["frames"] / 5,
    )
    assert report["displayed_frames"] == 5
    assert report["display_fps"] == pytest.approx(5)
    assert report["input_fps"] == 30 and report["output_playback_fps"] is None
    assert report["termination_reason"] == "frame_limit"


def test_headless_without_visual_consumers_skips_render_and_preview(tmp_path, input_video):
    profiler = RunProfiler()
    previews = PreviewStore(demand_driven=True)
    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        input_video,
        tmp_path / "no-consumer",
        RunOptions(device="cpu", export_video=False, save_preview=False),
        lambda _: None,
        Event(),
        preview_store=previews,
        profiler=profiler,
    )
    assert report["frames"] == report["decoded_frames"] == report["tracked_frames"] == 25
    assert report["skipped_frames"] == 0
    assert report["preview_metrics"]["skipped_frames"] == 25
    assert report["preview_metrics"]["published_frames"] == 0
    assert profiler.report()["stage_seconds"]["render"]["count"] == 0
    assert profiler.report()["stage_seconds"]["preview"]["count"] == 0
    assert previews.snapshot() is None


def test_explicit_preview_interest_can_start_mid_session_without_skipping_analysis(
    tmp_path, input_video
):
    previews = PreviewStore(demand_driven=True)
    profiler = RunProfiler()

    def emit(event):
        if event.get("frames") == 5:
            assert previews.snapshot() is None
            previews.request_preview()

    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        input_video,
        tmp_path / "interest",
        RunOptions(device="cpu", export_video=False, save_preview=False),
        emit,
        Event(),
        preview_store=previews,
        profiler=profiler,
    )
    assert report["frames"] == 25 and report["skipped_frames"] == 0
    assert 0 < report["preview_metrics"]["published_frames"] < 25
    assert report["preview_frame"] >= 5
    assert previews.snapshot() is None


def test_retention_only_preview_is_final_frame_even_when_live_rate_is_zero(tmp_path, input_video):
    profiler = RunProfiler()
    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        input_video,
        tmp_path / "final-only",
        RunOptions(device="cpu", export_video=False, preview_fps=0),
        lambda _: None,
        Event(),
        profiler=profiler,
    )
    assert report["preview_frame"] == 24 and report["preview_saved"]
    assert report["preview_metrics"]["published_frames"] == 1
    assert profiler.report()["stage_seconds"]["render"]["count"] == 1
    assert profiler.report()["stage_seconds"]["preview"]["count"] == 1
    with ZipFile(tmp_path / "final-only" / "results.zip") as archive:
        assert "preview.jpg" in archive.namelist()


def test_benchmark_command_warms_each_trial_and_saves_structured_paired_report(
    tmp_path, input_video, monkeypatch
):
    monkeypatch.setattr("src.pipeline.resources.shutil.which", lambda _: None)
    output = tmp_path / "benchmarks"
    code = benchmark_main(
        [
            str(input_video),
            "--detector-weights",
            str(input_video),
            "--reid-weights",
            str(input_video),
            "--device",
            "cpu",
            "--output",
            str(output),
            "--max-frames",
            "20",
            "--warmup-frames",
            "8",
            "--confirmation-frames",
            "4",
            "--repeats",
            "2",
            "--sample-interval",
            "0.01",
        ]
    )
    assert code == 0
    (path,) = output.iterdir()
    report = json.loads(path.read_text())
    assert report["schema_version"] == 1 and report["state"] == "completed"
    assert [trial["mode"] for trial in report["trials"]] == [
        "sequential",
        "threaded",
        "threaded",
        "sequential",
    ]
    assert report["comparison"]["eligible"]
    assert report["comparison"]["threaded_speedup_ratio"] > 0
    for trial in report["trials"]:
        warmup, measured = trial["warmup"], trial["measurement"]
        assert warmup["frames"] == 8 and measured["frames"] == 20
        assert warmup["model_cache_reused"] is False and measured["model_cache_reused"] is True
        assert measured["display_fps"] is None and measured["output_playback_fps"] is None
        assert measured["profile"]["latency_seconds"]["count"] == 20
        assert measured["profile"]["stage_seconds"]["encode"]["count"] == 0
        assert measured["resources"]["sample_count"] >= 2
        rss = measured["resources"]["metrics"]["process_rss_bytes"]
        if measured["resources"]["psutil_available"]:
            assert rss["count"] >= 2 and rss["peak"] > 0
        else:
            assert rss["mean"] is None
        assert not measured["export_video"]


def test_benchmark_failure_still_writes_report_without_speed_ratio(tmp_path, input_video):
    invalid = tmp_path / "invalid.avi"
    invalid.write_bytes(b"not a video")
    output = tmp_path / "benchmarks"
    assert (
        benchmark_main(
            [
                str(invalid),
                "--detector-weights",
                str(input_video),
                "--reid-weights",
                str(input_video),
                "--device",
                "cpu",
                "--output",
                str(output),
                "--repeats",
                "1",
            ]
        )
        == 1
    )
    (path,) = output.iterdir()
    report = json.loads(path.read_text())
    assert report["state"] == "failed" and report["trials"][0]["measurement"] is None
    assert report["trials"][0]["warmup"]["profile"]["failure_stage"] == "source_probe"
    assert report["comparison"]["threaded_speedup_ratio"] is None


def test_pre_cancelled_benchmark_keeps_no_temporary_runs(tmp_path, input_video):
    cancel = Event()
    cancel.set()
    output = tmp_path / "benchmarks"
    report = BenchmarkRunner(
        ModelPaths(input_video, input_video),
        RunOptions(device="cpu"),
        BenchmarkOptions(repeats=1),
    ).run(input_video, output, cancel, lambda _: None)
    assert report["state"] == "cancelled" and report["trials"] == []
    assert report["comparison"]["threaded_speedup_ratio"] is None
    assert not list(output.iterdir())


def test_cancel_releases_writer_and_produces_partial_report(tmp_path, input_video):
    cancel = Event()

    def emit(event):
        if event.get("frames") == 5:
            cancel.set()

    output = tmp_path / "cancelled"
    previews = PreviewStore()
    profiler = RunProfiler()
    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        input_video, output, RunOptions(), emit, cancel, preview_store=previews, profiler=profiler
    )
    assert report["state"] == "cancelled" and report["frames"] == 5
    assert report["termination_reason"] == "cancelled"
    assert report["source_frame_count_status"] == "not_verified"
    assert report["decoded_frames"] >= report["detected_frames"] >= report["tracked_frames"] >= 5
    assert report["abandoned_frames"] == report["decoded_frames"] - 5
    assert report["skipped_frames"] == 0
    assert json.loads((output / "persons.json").read_text())["state"] == "cancelled"
    assert profiler.report()["latency_seconds"]["count"] == 5
    assert profiler.report()["frame_counts"]["abandoned"] == report["abandoned_frames"]
    assert report["encoding"]["verified_frames"] == report["frames"] == 5
    assert report["encoding"]["submitted_frames"] == 5
    with ZipFile(output / "results.zip") as archive:
        assert archive.read("preview.jpg") == previews.snapshot().jpeg
    assert previews.snapshot().frame_id == 4
    assert report["preview_frame"] == 4
    assert not (output / "preview.jpg").exists()


def test_encode_failure_is_reported_and_partial_video_is_removed(
    tmp_path, input_video, monkeypatch
):
    from src.storage.video_encoder import VideoEncoder

    original_write = VideoEncoder.write

    def fail_second_frame(self, image):
        if self.frames == 1:
            raise StorageError("Encoder failed after one frame")
        original_write(self, image)

    monkeypatch.setattr(VideoEncoder, "write", fail_second_frame)
    output = tmp_path / "failed-encoding"
    profiler = RunProfiler()
    with pytest.raises(StorageError, match="Encoder failed after one frame"):
        VideoRunner(ModelPaths(input_video, input_video)).run(
            input_video,
            output,
            RunOptions(device="cpu", video_format="avi"),
            lambda _: None,
            Event(),
            profiler=profiler,
        )
    assert profiler.report()["failure_stage"] == "encode"
    assert not list(output.glob("*.avi"))
    assert json.loads((output / "persons.json").read_text())["state"] == "failed"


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
            payload = json.dumps({"upload_id": json.loads(body)["upload_id"], "preview": True})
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
            assert status["telemetry"]["latency_frames"] == 25
            assert status["telemetry"]["stages"]["detection"]["calls"] == 25
            assert status["telemetry"]["queues"]["detection_to_tracking"]["depth"] == 0
            assert status["telemetry"]["latency_mean_ms"] > 0
            assert status["aggregates"]["analyzed_people"] == 1
            url = f"/api/jobs/{job}?gallery_from="
            code, _, body = request(server, "GET", url + "0", headers=headers)
            gallery = json.loads(body)
            assert code == 200 and gallery["gallery_total"] == 1
            assert gallery["gallery"] == status["results"] and "results" not in gallery
            code, _, body = request(server, "GET", url + "1", headers=headers)
            assert code == 200 and json.loads(body)["gallery"] == []
            assert request(server, "GET", url + "-1", headers=headers)[0] == 400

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


def test_nonempty_output_directory_cannot_include_unrelated_files(tmp_path, input_video):
    output = tmp_path / "existing"
    output.mkdir()
    unrelated = output / "unrelated.txt"
    unrelated.write_text("existing file", encoding="utf-8")
    runner = VideoRunner(ModelPaths(input_video, input_video))
    with pytest.raises(FileExistsError, match="output directory"):
        runner.run(input_video, output, RunOptions(), lambda _: None, Event())
    assert list(output.iterdir()) == [unrelated]
    assert unrelated.read_text(encoding="utf-8") == "existing file"


def test_reused_preview_is_cleared_on_pre_cancelled_session(tmp_path, input_video):
    previews = PreviewStore()
    runner = VideoRunner(ModelPaths(input_video, input_video))
    runner.run(
        input_video,
        tmp_path / "first",
        RunOptions(),
        lambda _: None,
        Event(),
        preview_store=previews,
    )
    assert previews.snapshot() is not None
    cancel = Event()
    cancel.set()
    report = runner.run(
        input_video,
        tmp_path / "second",
        RunOptions(),
        lambda _: None,
        cancel,
        preview_store=previews,
    )
    assert report["state"] == "cancelled" and report["frames"] == 0
    assert previews.snapshot() is None


def test_preview_retention_disabled_even_if_final_progress_fails(tmp_path, input_video):
    previews = PreviewStore()

    def emit(values):
        if values.get("phase") == "Finalizing session artifacts":
            assert previews.snapshot() is not None
            raise RuntimeError("Progress callback failed")

    runner = VideoRunner(ModelPaths(input_video, input_video))
    with pytest.raises(RuntimeError, match="Progress callback failed"):
        runner.run(
            input_video,
            tmp_path / "failed",
            RunOptions(save_preview=False),
            emit,
            Event(),
            preview_store=previews,
        )
    assert previews.snapshot() is None


def test_live_aggregates_track_unconfirmed_people(tmp_path, input_video):
    events = []
    runner = VideoRunner(ModelPaths(input_video, input_video))
    runner.run(input_video, tmp_path / "run", RunOptions(max_frames=10), events.append, Event())
    status = {}
    for event in events:
        status.update(event)
        if event.get("phase") == "Analyzing video":
            assert status["aggregates"]["tracked_people"] == status["people"]
    assert status["people"] == 1 and status["confirmed"] == 0


def test_repeated_runs_reuse_models_without_reusing_identities(tmp_path, input_video, monkeypatch):
    monkeypatch.setattr(
        "src.pipeline.video_runner.resolve_device", lambda x: "cuda" if x == "auto" else x
    )
    runner = VideoRunner(ModelPaths(input_video, input_video))
    first = runner.run(input_video, tmp_path / "first", RunOptions(), lambda _: None, Event())
    models = runner._inference
    second = runner.run(input_video, tmp_path / "second", RunOptions(), lambda _: None, Event())
    assert runner._inference is models
    assert first["results"][0]["session_id"] != second["results"][0]["session_id"]
    assert {k: v for k, v in first["results"][0].items() if k != "session_id"} == {
        k: v for k, v in second["results"][0].items() if k != "session_id"
    }
    assert first["people"] == second["people"] == 1
    runner.run(input_video, tmp_path / "cuda", RunOptions(device="cuda"), lambda _: None, Event())
    assert runner._inference is models
    runner.run(input_video, tmp_path / "cpu", RunOptions(device="cpu"), lambda _: None, Event())
    assert runner._inference is not models


def test_auto_cuda_startup_failure_retries_fp32_on_cpu_before_processing(
    tmp_path, input_video, monkeypatch
):
    attempts = []

    class Detector(SyntheticDetector):
        def __init__(self, *args, device, **kwargs):
            self.device = device
            attempts.append(device)

        def warmup(self, size):
            if self.device == "cuda":
                raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr("src.pipeline.video_runner.resolve_device", lambda _: "cuda")
    monkeypatch.setattr("src.detection.person_detector.PersonDetector", Detector)
    events = []
    profiler = RunProfiler()
    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        input_video, tmp_path / "fallback", RunOptions(), events.append, Event(), profiler=profiler
    )
    assert attempts == ["cuda", "cpu"]
    assert report["state"] == "completed" and report["frames"] == 25
    assert report["device"] == "cpu" and report["precision"] == "fp32"
    assert any(event.get("hardware_fallback") for event in events)
    assert profiler.report()["failure_stage"] is None


def test_model_warmup_runs_once_per_compatible_runtime_and_resets_session_state(
    tmp_path, input_video, monkeypatch
):
    calls = []

    class Detector(SyntheticDetector):
        def warmup(self, size):
            assert size == (32, 32)
            calls.append("detector")

        def release_session(self):
            calls.append("release")

    class Reid(SyntheticReID):
        def warmup(self):
            calls.append("reid")

    class Fashion(SyntheticFashion):
        def warmup(self):
            calls.append("fashion")

    monkeypatch.setattr("src.detection.person_detector.PersonDetector", Detector)
    monkeypatch.setattr("src.tracking.reid_model.ReIDModel", Reid)
    monkeypatch.setattr("src.fashion.fashion_model.FashionModel", Fashion)
    runner = VideoRunner(ModelPaths(input_video, input_video))
    options = RunOptions(device="cpu", export_video=False, save_preview=False, warmup_models=False)
    first = runner.run(input_video, tmp_path / "first", options, lambda _: None, Event())
    assert calls == ["release"]
    options = replace(options, warmup_models=True)
    second = runner.run(input_video, tmp_path / "second", options, lambda _: None, Event())
    third = runner.run(input_video, tmp_path / "third", options, lambda _: None, Event())
    assert calls == ["release", "detector", "reid", "fashion", "release", "release"]
    assert second["model_cache_reused"] and third["model_cache_reused"]
    assert second["model_cache_warmed"] and third["model_cache_warmed"]
    assert first["confirmations"] == second["confirmations"] == third["confirmations"]
    assert len({first["session_id"], second["session_id"], third["session_id"]}) == 3
    runner.run(
        input_video,
        tmp_path / "new-settings",
        replace(options, detector_confidence=0.2),
        lambda _: None,
        Event(),
    )
    assert calls[-4:] == ["detector", "reid", "fashion", "release"]


def test_warmup_failure_invalidates_runtime_before_analysis(tmp_path, input_video, monkeypatch):
    class Detector(SyntheticDetector):
        def warmup(self, size):
            raise RuntimeError("Cannot warm model")

    monkeypatch.setattr("src.detection.person_detector.PersonDetector", Detector)
    runner = VideoRunner(ModelPaths(input_video, input_video))
    profiler = RunProfiler()
    with pytest.raises(RuntimeError, match="Cannot warm model"):
        runner.run(
            input_video,
            tmp_path / "failed-warmup",
            RunOptions(device="cpu"),
            lambda _: None,
            Event(),
            profiler=profiler,
        )
    assert runner._inference is None
    assert profiler.report()["failure_stage"] == "model_warmup"
    assert profiler.report()["frame_counts"]["decoded"] == 0


def test_threaded_and_sequential_use_same_stages_and_confirmation_policy(tmp_path, input_video):
    runner = VideoRunner(ModelPaths(input_video, input_video))
    threaded = runner.run(
        input_video,
        tmp_path / "threaded",
        RunOptions(device="cpu", queue_size=1, confirmation_frames=4),
        lambda _: None,
        Event(),
    )
    sequential = runner.run(
        input_video,
        tmp_path / "sequential",
        RunOptions(device="cpu", execution_mode="sequential", confirmation_frames=4),
        lambda _: None,
        Event(),
    )
    for report in (threaded, sequential):
        assert report["device"] == "cpu" and report["precision"] == "fp32"
        assert report["frames"] == report["decoded_frames"] == report["tracked_frames"] == 25
        assert report["confirmed"] == len(report["results"]) == 1
        record = report["results"][0]
        assert record["frame_id"] < 7
    assert threaded["queue_capacity"] == 1 and sequential["queue_capacity"] == 0
    assert {k: v for k, v in threaded["results"][0].items() if k != "session_id"} == {
        k: v for k, v in sequential["results"][0].items() if k != "session_id"
    }


def test_runtime_applies_model_options_and_reid_refresh(tmp_path, input_video, monkeypatch):
    detector_args = []
    reid_calls = []
    fashion_calls = []

    class Detector(SyntheticDetector):
        def __init__(self, *args, **kwargs):
            detector_args.append(kwargs)

    class ReID(SyntheticReID):
        def extract(self, image):
            reid_calls.append(True)
            return super().extract(image)

    class Fashion(SyntheticFashion):
        def predict(self, person):
            fashion_calls.append(person.person_id)
            return super().predict(person)

    monkeypatch.setattr("src.detection.person_detector.PersonDetector", Detector)
    monkeypatch.setattr("src.tracking.reid_model.ReIDModel", ReID)
    monkeypatch.setattr("src.fashion.fashion_model.FashionModel", Fashion)
    report = VideoRunner(ModelPaths(input_video, input_video)).run(
        input_video,
        tmp_path / "configured",
        RunOptions(
            device="cpu",
            detector_image_size=320,
            detector_confidence=0.25,
            detector_precision="fp16",
            reid_refresh_frames=5,
            confirmation_frames=4,
        ),
        lambda _: None,
        Event(),
    )
    assert detector_args == [{"conf": 0.25, "image_size": 320, "device": "cpu"}]
    assert report["precision"] == "fp32"
    assert len(reid_calls) == 5
    assert len(fashion_calls) == report["confirmed"] == 1


def test_explicit_bytetrack_only_and_disabled_fashion_skip_optional_models(
    tmp_path, input_video, monkeypatch
):
    def forbidden(*args, **kwargs):
        pytest.fail("A disabled model must not be constructed")

    monkeypatch.setattr("src.tracking.reid_model.ReIDModel", forbidden)
    monkeypatch.setattr("src.fashion.fashion_model.FashionModel", forbidden)
    runner = VideoRunner(ModelPaths(input_video, input_video))
    options = RunOptions(device="cpu", use_reid=False, fashion_enabled=False)
    manifests = []
    for name in ("first", "second"):
        output = tmp_path / name
        report = runner.run(input_video, output, options, lambda _: None, Event())
        assert report["tracking_mode"] == "ByteTrack only" and not report["fashion_enabled"]
        assert report["people"] == report["confirmed"] == 1
        assert report["results"] == [] and report["frames"] == 25
        assert len(report["gallery"]) == 1
        assert report["gallery"][0]["confirmation_frame_id"] >= report["gallery"][0]["frame_id"]
        (record,) = report["gallery"]
        assert record["image"] is None and not record["analysis_available"]
        assert record["labels"] == [] and record["artifacts"]["parsing_mask"] is None
        assert (output / record["source_image"]).is_file()
        assert json.loads((output / record["artifacts"]["metadata"]).read_text()) == record
        assert not (output / "records/results.jsonl").exists()
        manifests.append(json.loads((output / "persons.json").read_text()))
    first, second = manifests
    assert first["session_id"] != second["session_id"]
    assert first["persons"][0]["track_ids"] == second["persons"][0]["track_ids"]
    assert first["artifact_index"] == second["artifact_index"]


def test_inference_failure_invalidates_runtime_and_next_session_can_run(
    tmp_path, input_video, monkeypatch
):
    class FailingDetector(SyntheticDetector):
        def detect(self, frame):
            if frame.frame_id == 7:
                raise RuntimeError("detector failed")
            return super().detect(frame)

    runner = VideoRunner(ModelPaths(input_video, input_video))
    monkeypatch.setattr("src.detection.person_detector.PersonDetector", FailingDetector)
    profiler = RunProfiler()
    with pytest.raises(RuntimeError, match="detector failed"):
        runner.run(
            input_video,
            tmp_path / "failed",
            RunOptions(),
            lambda _: None,
            Event(),
            profiler=profiler,
        )
    assert runner._inference is None
    failed = profiler.report()
    assert failed["failure_stage"] == "detection"
    assert failed["frame_counts"]["decoded"] == 8 and failed["frame_counts"]["detected"] == 7
    assert failed["timing_seconds"]["processing"] is None
    assert json.loads((tmp_path / "failed" / "persons.json").read_text())["state"] == "failed"
    monkeypatch.setattr("src.detection.person_detector.PersonDetector", SyntheticDetector)
    report = runner.run(input_video, tmp_path / "retried", RunOptions(), lambda _: None, Event())
    assert report["frames"] == 25 and report["confirmed"] == 1


def test_failure_after_confirmation_preserves_committed_structured_results(
    tmp_path, input_video, monkeypatch
):
    class FailingDetector(SyntheticDetector):
        def detect(self, frame):
            if frame.frame_id == 22:
                raise RuntimeError("detector failed late")
            return super().detect(frame)

    monkeypatch.setattr("src.detection.person_detector.PersonDetector", FailingDetector)
    output = tmp_path / "failed-partial"
    with pytest.raises(RuntimeError, match="failed late"):
        VideoRunner(ModelPaths(input_video, input_video)).run(
            input_video,
            output,
            RunOptions(device="cpu", execution_mode="sequential"),
            lambda _: None,
            Event(),
        )
    document = json.loads((output / "persons.json").read_text())
    assert document["state"] == "failed" and document["processed_frames"] == 22
    assert document["aggregates"]["analyzed_people"] == 1
    result = document["persons"][0]["fashion"]
    assert all((output / path).is_file() for path in result["paths"].values())
    assert (output / result["image"]).is_file()


def test_parsing_failure_keeps_available_confirmation_artifacts(tmp_path, input_video, monkeypatch):
    class FailingFashion(SyntheticFashion):
        def predict(self, person):
            raise RuntimeError("parsing failed")

    monkeypatch.setattr("src.fashion.fashion_model.FashionModel", FailingFashion)
    output = tmp_path / "failed-parsing"
    with pytest.raises(RuntimeError, match="parsing failed"):
        VideoRunner(ModelPaths(input_video, input_video)).run(
            input_video,
            output,
            RunOptions(device="cpu", warmup_models=False),
            lambda _: None,
            Event(),
        )
    manifest = json.loads((output / "persons.json").read_text())
    assert manifest["state"] == "failed" and manifest["aggregates"]["analyzed_people"] == 0
    (person,) = manifest["persons"]
    assert person["fashion"] is None
    paths = person["artifacts"]
    assert (output / paths["metadata"]).is_file() and (output / paths["source_image"]).is_file()
    assert paths["parsing_mask"] is None


def test_runtime_rejects_concurrent_sessions(tmp_path, input_video):
    runner = VideoRunner(ModelPaths(input_video, input_video))
    loading, release = Event(), Event()

    def emit(event):
        if event.get("phase") == "Loading models":
            loading.set()
            assert release.wait(5)

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(
            runner.run, input_video, tmp_path / "first", RunOptions(), emit, Event()
        )
        try:
            assert loading.wait(5)
            with pytest.raises(RuntimeError, match="already processing"):
                runner.run(input_video, tmp_path / "second", RunOptions(), lambda _: None, Event())
        finally:
            release.set()
        assert future.result(5)["frames"] == 25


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
    with ZipFile(root / "results.zip") as archive:
        image = cv2.imdecode(np.frombuffer(archive.read("preview.jpg"), np.uint8), cv2.IMREAD_COLOR)
        assert image.shape[:2] == (32, 800)
