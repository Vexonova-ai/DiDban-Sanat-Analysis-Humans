"""Local HTTP boundaries and worker lifecycle without model downloads."""

import http.client
import json
import socket
from pathlib import Path

import numpy as np
import pytest

from src.pipeline.dashboard import MAX_UPLOAD, JobManager
from src.pipeline.video_runner import RunOptions
from tests.fixtures.dashboard_http import credentials, request, serve_dashboard


class ControlledRunner:
    """Block until cancellation so concurrent requests can be tested reliably."""

    def run(self, video, root, options, emit, cancel, *, preview_store=None):
        root.mkdir()
        (root / "annotated.webm").write_bytes(b"0123456789")
        emit({"frames": 5})
        assert cancel.wait(10)
        return {"state": "cancelled"}


@pytest.fixture
def service(tmp_path):
    manager = JobManager(tmp_path, ControlledRunner())
    with serve_dashboard(manager) as server:
        yield server


def test_upload_run_cancel_and_range_download(service):
    headers = credentials(service)
    code, _, body = request(service, "POST", "/api/uploads", b"video", headers)
    assert code == 200
    upload = json.loads(body)["upload_id"]
    payload = json.dumps({"upload_id": upload, "max_frames": 10})
    code, _, body = request(service, "POST", "/api/jobs", payload, headers)
    assert code == 202
    key = json.loads(body)["id"]
    assert request(service, "POST", "/api/jobs", payload, headers)[0] == 400
    code, _, body = request(service, "GET", "/api/jobs/" + key, headers=headers)
    assert code == 200 and json.loads(body)["state"] == "running"
    request(service, "POST", f"/api/jobs/{key}/cancel", "{}", headers)
    service.manager.thread.join(5)
    assert service.manager.snapshot(key)["state"] == "cancelled"
    ranged = dict(headers, Range="bytes=2-5")
    code, info, body = request(service, "GET", f"/artifacts/{key}/annotated.webm", headers=ranged)
    assert code == 206 and body == b"2345" and info["Content-Range"] == "bytes 2-5/10"
    assert request(service, "GET", f"/artifacts/{key}/../../secret", headers=headers)[0] == 404


def test_cross_origin_and_unauthenticated_requests_are_rejected(service):
    assert request(service, "GET", "/api/health")[0] == 403
    headers = credentials(service)
    headers["Origin"] = "https://example.com"
    assert request(service, "POST", "/api/uploads", b"abc", headers)[0] == 403
    headers["Host"] = "attacker.example"
    assert request(service, "GET", "/", headers=headers)[0] == 403


def test_oversized_upload_and_invalid_settings(service):
    headers = credentials(service)
    oversized = dict(headers, **{"Content-Length": str(MAX_UPLOAD + 1)})
    assert request(service, "POST", "/api/uploads", b"", oversized)[0] == 400
    for settings in ({"max_frames": True}, {"max_frames": -1}, {"device": "wrong"}):
        assert request(service, "POST", "/api/jobs", json.dumps(settings), headers)[0] == 400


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
        state["results"].append("cannot mutate the manager")
        assert not manager.snapshot(key)["results"]
        if len(keys) == 1:
            assert manager.preview(key).frame_id == 0
    for key in keys:
        assert "preview" not in manager.snapshot(key)
        with pytest.raises(KeyError):
            manager.preview(key)


@pytest.mark.parametrize("value", [0, -1, 20001, True, 1.5])
def test_frame_limit_validation(value):
    with pytest.raises(ValueError):
        RunOptions(max_frames=value)
