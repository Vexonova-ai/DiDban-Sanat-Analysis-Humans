"""Local HTTP boundaries and worker lifecycle without model downloads."""

import http.client
import json
from pathlib import Path
from threading import Thread

import pytest

from src.pipeline.dashboard import MAX_UPLOAD, DashboardServer, JobManager
from src.pipeline.video_runner import RunOptions


class ControlledRunner:
    """Block until cancellation so concurrent requests can be tested reliably."""

    def run(self, video, root, options, emit, cancel):
        root.mkdir()
        (root / "annotated.webm").write_bytes(b"0123456789")
        emit({"frames": 5})
        assert cancel.wait(10)
        return {"state": "cancelled"}


@pytest.fixture
def service(tmp_path):
    manager = JobManager(tmp_path, ControlledRunner())
    server = DashboardServer(0, manager, [{"name": "test", "ready": True}])
    thread = Thread(target=server.serve_forever)
    thread.start()
    yield server
    manager.cancel.set()
    if manager.thread:
        manager.thread.join(10)
    server.shutdown()
    server.server_close()
    thread.join()


def request(server, method, path, body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    connection.request(method, path, body=body, headers=headers or {})
    response = connection.getresponse()
    result = response.status, dict(response.getheaders()), response.read()
    connection.close()
    return result


def credentials(server):
    code, headers, body = request(server, "GET", "/")
    assert code == 200 and b"Vision Lab" in body
    return {
        "Cookie": headers["Set-Cookie"].split(";")[0],
        "Origin": server.origin,
        "X-Requested-With": "DiDban",
    }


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


def test_worker_failure_is_reported_and_next_run_can_start(tmp_path):
    class BrokenRunner:
        def run(self, *args):
            raise RuntimeError("Cannot decode video")

    manager = JobManager(tmp_path, BrokenRunner())
    upload = manager.register(Path("synthetic.video"))
    for _ in range(2):
        key = manager.start(upload, RunOptions())
        manager.thread.join(5)
        state = manager.snapshot(key)
        assert state["state"] == "failed" and "decode" in state["error"]
        state["results"].append("cannot mutate the manager")
        assert not manager.snapshot(key)["results"]


@pytest.mark.parametrize("value", [0, -1, 20001, True, 1.5])
def test_frame_limit_validation(value):
    with pytest.raises(ValueError):
        RunOptions(max_frames=value)
