"""Local HTTP boundaries and worker lifecycle without model downloads."""

import http.client
import json
import socket
from pathlib import Path
from threading import Event, Thread

import numpy as np
import pytest

from src.detection.live_video_reader import LiveSource
from src.pipeline.configuration import LIVE_RETENTION_OFF
from src.pipeline.dashboard import MAX_UPLOAD, DashboardHandler, JobManager, model_status
from src.pipeline.video_runner import ModelPaths, RunOptions
from tests.fixtures.dashboard_http import credentials, request, serve_dashboard


class ControlledRunner:
    """Block until cancellation so concurrent requests can be tested reliably."""

    def __init__(self):
        self.ready = Event()

    def run(self, video, root, options, emit, cancel, *, preview_store=None):
        root.mkdir()
        (root / "annotated.webm").write_bytes(b"0123456789")
        (root / "annotated.mp4").write_bytes(b"0123456789")
        emit({"frames": 5})
        self.ready.set()
        assert cancel.wait(10)
        return {"state": "cancelled"}


@pytest.fixture
def service(tmp_path):
    manager = JobManager(tmp_path, ControlledRunner())
    with serve_dashboard(manager) as server:
        yield server


def test_persian_dashboard_assets_are_served_locally(service):
    code, _, body = request(service, "GET", "/")
    assert code == 200 and b'<html lang="fa" dir="rtl">' in body
    assert b'<script src="/dashboard_fa.js">' in body
    assert b'href="/dashboard.css"' in body
    assert b'<link rel="icon" type="image/jpeg" href="/bina_sanat_veera_logo.jpg">' in body
    headers = credentials(service)
    code, media, locale = request(service, "GET", "/dashboard_fa.js", headers=headers)
    assert code == 200 and media["Content-Type"] == "text/javascript; charset=utf-8"
    assert b"globalThis.dashboardLocale" in locale
    code, media, font = request(service, "GET", "/fonts/vazirmatn.woff2", headers=headers)
    assert code == 200 and media["Content-Type"] == "font/woff2"
    assert font.startswith(b"wOF2")
    code, media, css = request(service, "GET", "/dashboard.css", headers=headers)
    assert code == 200 and media["Content-Type"] == "text/css; charset=utf-8"
    assert b".source-actions" in css
    code, media, logo = request(service, "GET", "/bina_sanat_veera_logo.jpg", headers=headers)
    assert code == 200 and media["Content-Type"] == "image/jpeg"
    assert logo.startswith(b"\xff\xd8")


def test_upload_run_cancel_and_range_download(service):
    headers = credentials(service)
    code, _, body = request(service, "POST", "/api/uploads", b"video", headers)
    assert code == 200
    upload = json.loads(body)["upload_id"]
    payload = json.dumps({"upload_id": upload, "max_frames": 10})
    code, _, body = request(service, "POST", "/api/jobs", payload, headers)
    assert code == 202
    key = json.loads(body)["id"]
    assert service.manager.runner.ready.wait(5)
    assert request(service, "GET", f"/artifacts/{key}/annotated.webm", headers=headers)[0] == 404
    assert request(service, "GET", f"/artifacts/{key}/annotated.mp4", headers=headers)[0] == 404
    assert request(service, "POST", "/api/jobs", payload, headers)[0] == 400
    code, _, body = request(service, "GET", "/api/jobs/" + key, headers=headers)
    assert code == 200 and json.loads(body)["state"] == "running"
    request(service, "POST", f"/api/jobs/{key}/cancel", "{}", headers)
    service.manager.thread.join(5)
    assert service.manager.snapshot(key)["state"] == "cancelled"
    ranged = dict(headers, Range="bytes=2-5")
    code, info, body = request(service, "GET", f"/artifacts/{key}/annotated.webm", headers=ranged)
    assert code == 206 and body == b"2345" and info["Content-Range"] == "bytes 2-5/10"
    code, info, body = request(service, "GET", f"/artifacts/{key}/annotated.mp4", headers=ranged)
    assert code == 206 and body == b"2345" and info["Content-Type"] == "video/mp4"
    assert request(service, "GET", f"/artifacts/{key}/../../secret", headers=headers)[0] == 404


def test_person_gallery_serves_nested_and_legacy_jpegs(service):
    key = "a" * 32
    service.manager.jobs[key] = {"state": "completed"}
    for path in ("records/1/0/person.jpg", "records/1/0/person-overlay.jpg", "person-1.jpg"):
        image = service.manager.root / key / path
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"retained image")
        code, headers, body = request(
            service, "GET", f"/artifacts/{key}/{path}", headers=credentials(service)
        )
        assert code == 200 and headers["Content-Type"] == "image/jpeg" and body == b"retained image"
    for path in ("records/1/0/person.json", "records/1/0/../0/person.jpg"):
        assert (
            request(service, "GET", f"/artifacts/{key}/{path}", headers=credentials(service))[0]
            == 404
        )


def test_dashboard_gallery_rejects_output_links(service, tmp_path):
    key = "a" * 32
    service.manager.jobs[key] = {"state": "completed"}
    elsewhere = tmp_path / "separate-fixture.jpg"
    elsewhere.write_bytes(b"not a job artifact")
    directory = service.manager.root / key
    directory.mkdir()
    try:
        (directory / "person-1.jpg").symlink_to(elsewhere)
    except OSError:
        pytest.skip("This host does not permit creating file symlinks.")
    assert (
        request(service, "GET", f"/artifacts/{key}/person-1.jpg", headers=credentials(service))[0]
        == 404
    )


def test_live_dashboard_requires_an_explicit_action_and_restarts(tmp_path, monkeypatch):
    class CaptureRunner:
        def __init__(self):
            self.started = Event()
            self.options = []

        def run(self, video, root, options, emit, cancel, *, preview_store=None):
            assert isinstance(video, LiveSource)
            root.mkdir()
            (root / "report.json").write_text("{}", encoding="utf-8")
            self.options.append(options)
            emit({"source_kind": video.kind, "source_state": "connected"})
            preview_store.publish(0, np.zeros((16, 16, 3), dtype=np.uint8))
            self.started.set()
            assert cancel.wait(5)
            return {"state": "cancelled", "source_state": "stopped"}

    runner = CaptureRunner()
    manager = JobManager(tmp_path, runner)
    monkeypatch.setattr("src.pipeline.dashboard.MAX_LIVE_JOBS", 1)
    with serve_dashboard(manager) as server:
        headers = credentials(server)
        assert not runner.options
        for data in (
            {"source": {"type": "camera", "index": -1}},
            {"source": {"type": "stream", "url": "file:///private.mp4"}},
            {"source": {"type": "camera", "index": 0}, "upload_id": "other"},
        ):
            assert request(server, "POST", "/api/jobs", json.dumps(data), headers)[0] == 400
        keys = []
        for source in (
            {"type": "camera", "index": 0},
            {"type": "stream", "url": "rtsp://operator:secret@example.invalid/video"},
        ):
            runner.started.clear()
            body = json.dumps({"source": source, "preset": "full_export", "preview": True})
            assert request(server, "POST", "/api/jobs", body)[0] == 403
            code, _, payload = request(server, "POST", "/api/jobs", body, headers)
            assert code == 202
            key = json.loads(payload)["id"]
            keys.append(key)
            assert runner.started.wait(5)
            status, _, snapshot = request(server, "GET", f"/api/jobs/{key}", headers=headers)
            assert status == 200 and json.loads(snapshot)["source_state"] == "connected"
            assert b"secret" not in snapshot and b"example.invalid" not in snapshot
            assert (
                request(server, "GET", f"/artifacts/{key}/preview.jpg", headers=headers)[0] == 200
            )
            endpoint = f"/artifacts/{key}/preview.jpg?after="
            code, info, image = request(server, "GET", endpoint + "-1", headers=headers)
            assert code == 200 and image and info["X-Preview-Frame"] == "0"
            assert request(server, "GET", endpoint + "0", headers=headers)[0] == 204
            assert request(server, "GET", endpoint + "-2", headers=headers)[0] == 400
            assert request(server, "POST", f"/api/jobs/{key}/cancel", "{}", headers)[0] == 200
            manager.thread.join(5)
            assert not manager.thread.is_alive()
            assert manager.snapshot(key)["source_state"] == "stopped"
        assert len(manager.jobs) == 1
        assert request(server, "GET", f"/api/jobs/{keys[0]}", headers=headers)[0] == 404
        assert (tmp_path / keys[0] / "report.json").is_file()
        assert all(
            not getattr(options, field)
            for options in runner.options
            for field in LIVE_RETENTION_OFF
        )


def test_uploaded_video_is_removed_on_cancel_when_retention_disabled(tmp_path):
    manager = JobManager(tmp_path, ControlledRunner(), RunOptions(retain_uploads=False))
    with serve_dashboard(manager) as server:
        headers = credentials(server)
        code, _, body = request(server, "POST", "/api/uploads", b"video", headers)
        assert code == 200
        upload = json.loads(body)["upload_id"]
        path = manager.uploads[upload]
        payload = json.dumps({"upload_id": upload})
        code, _, body = request(server, "POST", "/api/jobs", payload, headers)
        assert code == 202
        key = json.loads(body)["id"]
        assert request(server, "POST", f"/api/jobs/{key}/cancel", "{}", headers)[0] == 200
        manager.thread.join(5)
        assert manager.snapshot(key)["state"] == "cancelled"
        assert manager.snapshot(key)["upload_retained"] is False
        assert not path.exists() and upload not in manager.uploads
        assert request(server, "POST", "/api/jobs", payload, headers)[0] == 400


def test_status_preview_interest_is_explicit_and_validated(tmp_path):
    class InterestRunner:
        def __init__(self):
            self.ready = Event()
            self.store = None

        def run(self, video, root, options, emit, cancel, *, preview_store=None):
            self.store = preview_store
            self.ready.set()
            assert cancel.wait(10)
            return {"state": "cancelled"}

    runner = InterestRunner()
    manager = JobManager(tmp_path, runner)
    with serve_dashboard(manager) as server:
        headers = credentials(server)
        upload = manager.register(Path("synthetic.video"))
        code, _, body = request(
            server, "POST", "/api/jobs", json.dumps({"upload_id": upload}), headers
        )
        assert code == 202
        key = json.loads(body)["id"]
        assert runner.ready.wait(5)
        url = f"/api/jobs/{key}"
        assert request(server, "GET", url, headers=headers)[0] == 200
        assert not runner.store.due(2)
        assert request(server, "GET", url + "?preview=0", headers=headers)[0] == 200
        assert not runner.store.due(2)
        assert request(server, "GET", url + "?preview=invalid", headers=headers)[0] == 400
        assert request(server, "GET", url + "?preview=1", headers=headers)[0] == 200
        assert runner.store.due(2)
        assert request(server, "POST", url + "/cancel", "{}", headers)[0] == 200
        manager.thread.join(5)


def test_cross_origin_and_unauthenticated_requests_are_rejected(service):
    assert request(service, "GET", "/api/health")[0] == 403
    headers = credentials(service)
    headers["Origin"] = "https://example.com"
    assert request(service, "POST", "/api/uploads", b"abc", headers)[0] == 403
    headers["Host"] = "attacker.example"
    assert request(service, "GET", "/", headers=headers)[0] == 403


def test_windows_client_abort_does_not_escape_http_handler(service, monkeypatch):
    headers = credentials(service)
    error = Event()
    respond = DashboardHandler._json

    def disconnected(handler, data, code=200):
        if handler.headers.get("X-Test-Disconnect"):
            raise ConnectionAbortedError(10053, "Connection aborted by host software")
        return respond(handler, data, code)

    monkeypatch.setattr(DashboardHandler, "_json", disconnected)
    monkeypatch.setattr(service, "handle_error", lambda *args: error.set())
    with pytest.raises(http.client.RemoteDisconnected):
        request(service, "GET", "/api/health", headers=dict(headers, **{"X-Test-Disconnect": "1"}))
    assert request(service, "GET", "/api/health", headers=headers)[0] == 200
    assert not error.is_set()


def test_oversized_upload_and_invalid_settings(service):
    headers = credentials(service)
    oversized = dict(headers, **{"Content-Length": str(MAX_UPLOAD + 1)})
    assert request(service, "POST", "/api/uploads", b"", oversized)[0] == 400
    for settings in (
        {"max_frames": True},
        {"max_frames": -1},
        {"device": "wrong"},
        {"save_crops": "false"},
        {"retain_uploads": 1},
    ):
        assert request(service, "POST", "/api/jobs", json.dumps(settings), headers)[0] == 400


@pytest.mark.parametrize("settings", [{}, {"max_frames": None}])
def test_dashboard_uses_full_file_and_continuous_live_defaults(service, settings):
    headers = credentials(service)
    _, _, body = request(service, "GET", "/api/health", headers=headers)
    defaults = json.loads(body)["defaults"]
    assert defaults["max_frames"] is None and defaults["detector_precision"] == "fp32"
    assert defaults["export_video"] and defaults["save_masks"] and defaults["save_crops"]
    _, _, uploaded = request(service, "POST", "/api/uploads", b"video", headers)
    upload = json.loads(uploaded)["upload_id"]
    for source in ({"upload_id": upload}, {"source": {"type": "camera", "index": 0}}):
        code, _, body = request(
            service, "POST", "/api/jobs", json.dumps(source | settings), headers
        )
        assert code == 202
        key = json.loads(body)["id"]
        options = service.manager.snapshot(key)["options"]
        assert options["max_frames"] is None and options["detector_precision"] == "fp32"
        assert options["fashion_enabled"] and options["use_reid"]
        assert options["save_masks"] == ("upload_id" in source)
        assert request(service, "POST", f"/api/jobs/{key}/cancel", b"{}", headers)[0] == 200
        service.manager.thread.join(5)
        assert service.manager.state(key) == "cancelled"


def test_interrupted_upload_is_removed(service):
    headers = credentials(service)
    connection = http.client.HTTPConnection("127.0.0.1", service.server_port, timeout=5)
    try:
        connection.request(
            "POST", "/api/uploads", b"partial", dict(headers, **{"Content-Length": "100"})
        )
        connection.sock.shutdown(socket.SHUT_WR)
        response = connection.getresponse()
        assert response.status == 400
        assert "interrupted" in json.loads(response.read())["error"]
    finally:
        connection.close()
    assert not list((service.manager.root / "uploads").iterdir())
    assert not service.manager.uploads


def test_worker_failure_is_reported_and_next_run_can_start(tmp_path):
    class BrokenRunner:
        def __init__(self):
            self.runs = 0

        def run(self, *args, preview_store):
            assert preview_store.snapshot() is None
            self.runs += 1
            if self.runs == 1:
                assert preview_store.publish(0, np.zeros((32, 32, 3), dtype=np.uint8))
            raise RuntimeError("Cannot decode video")

    manager = JobManager(tmp_path, BrokenRunner())
    upload = manager.register(Path("synthetic.video"))
    keys = []
    for _ in range(2):
        key = manager.start(upload, RunOptions())
        keys.append(key)
        manager.thread.join(5)
        state = manager.snapshot(key)
        assert state["state"] == "failed" and "decode" in state["error"]
        assert state["termination_reason"] == "processing_failure"
        state["results"].append("cannot mutate the manager")
        assert not manager.snapshot(key)["results"]
        if len(keys) == 1:
            assert manager.preview(key).frame_id == 0
    for key in keys:
        assert "preview" not in manager.snapshot(key)
        with pytest.raises(KeyError):
            manager.preview(key)


def test_pipeline_defaults_are_preserved_by_dashboard_run_settings(tmp_path):
    class Runner:
        def run(self, video, root, options, emit, cancel, *, preview_store=None):
            assert options.queue_size == 2 and options.confirmation_frames == 4
            assert options.device == "cpu" and options.max_frames == 8
            assert not options.save_crops and not options.export_video and options.save_masks
            return {"state": "completed"}

    manager = JobManager(
        tmp_path, Runner(), RunOptions(device="cpu", queue_size=2, confirmation_frames=4)
    )
    upload = manager.register(Path("synthetic.video"))
    with serve_dashboard(manager) as server:
        headers = credentials(server)
        code, _, body = request(server, "GET", "/api/health", headers=headers)
        assert code == 200 and json.loads(body)["device"] == "cpu"
        assert json.loads(body)["defaults"]["save_crops"] is True
        assert json.loads(body)["confirmation_frames"] == 4
        payload = json.dumps(
            {"upload_id": upload, "max_frames": 8, "save_crops": False, "export_video": False}
        )
        code, _, body = request(server, "POST", "/api/jobs", payload, headers)
        assert code == 202
        manager.thread.join(5)
        assert manager.snapshot(json.loads(body)["id"])["state"] == "completed"


@pytest.mark.parametrize(
    ("preset", "expected"),
    [
        ("performance", {"export_video": False, "preview_fps": 0, "save_crops": False}),
        ("visual", {"export_video": False, "preview_fps": 4, "save_crops": True}),
        ("full_export", {"export_video": True, "video_format": "avi", "save_crops": True}),
    ],
)
def test_presets_apply_backend_options_and_overrides(tmp_path, preset, expected):
    class Runner:
        def run(self, video, root, options, emit, cancel, *, preview_store=None):
            assert options.queue_size == 2 and options.confirmation_frames == 4
            assert options.retain_uploads is False
            assert options.draw_boxes is False and options.mask_opacity == 0.7
            for field, value in expected.items():
                assert getattr(options, field) == value
            return {"state": "completed"}

    manager = JobManager(tmp_path, Runner(), RunOptions(queue_size=2, confirmation_frames=4))
    upload = manager.register(Path("synthetic.video"))
    with serve_dashboard(manager) as server:
        headers = credentials(server)
        code, _, body = request(server, "GET", "/api/health", headers=headers)
        assert code == 200 and preset in json.loads(body)["presets"]
        payload = {
            "upload_id": upload,
            "preset": preset,
            "video_format": "avi",
            "draw_boxes": False,
            "mask_opacity": 0.7,
        }
        code, _, body = request(server, "POST", "/api/jobs", json.dumps(payload), headers)
        assert code == 202
        manager.thread.join(5)
        assert manager.snapshot(json.loads(body)["id"])["state"] == "completed"
        payload["preset"] = "invalid"
        assert request(server, "POST", "/api/jobs", json.dumps(payload), headers)[0] == 400


def test_configured_optional_models_do_not_block_readiness(tmp_path, monkeypatch):
    detector = tmp_path / "detector.pt"
    detector.touch()
    imported = []

    def find_spec(name):
        imported.append(name)
        return object()

    monkeypatch.setattr("src.pipeline.dashboard.importlib.util.find_spec", find_spec)
    checks = model_status(
        ModelPaths(detector, tmp_path / "missing-reid.pth"),
        RunOptions(use_reid=False, fashion_enabled=False),
    )
    assert all(check["ready"] for check in checks)
    assert checks[1]["enabled"] is checks[2]["enabled"] is False
    assert "torchreid" not in imported and "transformers" not in imported


def test_job_start_failure_does_not_leave_running_state(tmp_path, monkeypatch):
    manager = JobManager(tmp_path, ControlledRunner())
    upload = manager.register(Path("synthetic.video"))
    start = Thread.start

    def fail(_):
        raise RuntimeError("Cannot start thread")

    monkeypatch.setattr(Thread, "start", fail)
    with pytest.raises(ValueError, match="Cannot start an analysis worker"):
        manager.start(upload, RunOptions())
    assert not manager.jobs and manager.thread is None
    monkeypatch.setattr(Thread, "start", start)
    key = manager.start(upload, RunOptions())
    manager.stop(key)
    manager.thread.join(5)
    assert manager.snapshot(key)["state"] == "cancelled"


@pytest.mark.parametrize("value", [0, -1, 20001, True, 1.5])
def test_frame_limit_validation(value):
    with pytest.raises(ValueError):
        RunOptions(max_frames=value)
