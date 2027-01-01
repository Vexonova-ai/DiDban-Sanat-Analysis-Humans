"""Exercise live capture with test doubles and a local HTTP backend."""

import multiprocessing as mp
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread
from time import sleep

import cv2
import numpy as np
import pytest

from src.detection import live_video_reader as live_module
from src.detection.live_video_reader import LiveSource, LiveVideoReader
from tests.fixtures.live_capture import mock_opencv_worker


def reader(
    source, cancel=None, emit=lambda status: None, *, retries=0, read_timeout=3, open_timeout=5
):
    return LiveVideoReader(
        LiveSource(source),
        cancel or Event(),
        emit,
        open_timeout=open_timeout,
        read_timeout=read_timeout,
        reconnect_attempts=retries,
        fallback_fps=30,
    )


@pytest.fixture
def mock_capture(monkeypatch):
    monkeypatch.setattr(live_module, "_capture_worker", mock_opencv_worker)


@pytest.mark.parametrize(
    "value",
    [
        -1,
        True,
        2**31,
        "file:///data.avi",
        "ftp://example.org/a",
        "rtsp://user:password@",
        "http://example.org:bad",
    ],
)
def test_invalid_sources_do_not_echo_the_value(value):
    with pytest.raises(ValueError) as error:
        LiveSource(value)
    assert "password" not in str(error.value)


@pytest.mark.parametrize(
    "source", [0, "rtsp://user:secret@example.invalid/cam", "https://example.invalid/video"]
)
def test_mocked_camera_and_stream_start_stop_and_restart(mock_capture, source):
    states = []
    for _ in range(2):
        with reader(source, emit=states.append) as capture:
            assert capture.open()
            assert capture.last_capture_ns is None
            first = capture.read()
            first_read = capture.last_capture_ns
            second = capture.read()
            assert capture.last_capture_ns > first_read
            assert (first.frame_id, second.frame_id) == (0, 1)
            assert first.timestamp == 0 < second.timestamp
            assert np.all(first.image == 1) and np.all(second.image == 2)
            assert capture.fps == (30 if source == 0 else 25)
            assert capture.status()["source_fps_estimated"] is (source == 0)
        assert capture.status()["source_state"] == "stopped"
    assert [state["source_state"] for state in states] == ["connecting", "connected", "stopped"] * 2
    assert "secret" not in str(states) and "secret" not in repr(LiveSource(source))


def test_reconnection_preserves_frame_sequence_and_exhausts_total_budget(mock_capture):
    states = []
    with reader(1, emit=states.append, retries=2) as capture:
        assert capture.open()
        frames = [capture.read() for _ in range(3)]
        assert [frame.frame_id for frame in frames] == [0, 1, 2]
        assert 0 == frames[0].timestamp < frames[1].timestamp < frames[2].timestamp
        assert capture.read() is None
        assert capture.failure_code == "live_disconnected"
    assert capture.status()["source_state"] == "failed"
    assert capture.status()["source_reconnects"] == 2
    assert sum(state["source_state"] == "connected" for state in states) == 3


@pytest.mark.parametrize(("source", "failure"), [(3, "live_open_failed"), (4, "live_open_timeout")])
def test_invalid_camera_and_stalled_native_open(mock_capture, source, failure):
    with reader(source, open_timeout=2) as capture:
        assert not capture.open()
        assert capture.failure_code == failure


def test_native_read_timeout_and_cancellation_release_the_worker(mock_capture):
    with reader(2, read_timeout=0.1) as capture:
        assert capture.open() and capture.read() is None
        assert capture.failure_code == "live_read_timeout"
    cancel = Event()
    waiting = Event()
    frames = []
    before = {child.pid for child in mp.active_children()}
    with reader(2, cancel, read_timeout=30) as capture:
        assert capture.open()

        def read_one():
            waiting.set()
            frames.append(capture.read())

        worker = Thread(target=read_one)
        worker.start()
        assert waiting.wait(2)
        sleep(0.1)
        cancel.set()
        worker.join(2)
        assert not worker.is_alive()
        assert capture.failure is None
        assert frames == [None]
    assert {child.pid for child in mp.active_children()} == before


def test_loopback_http_stream_with_real_opencv():
    if not cv2.videoio_registry.hasBackend(cv2.CAP_FFMPEG):
        pytest.skip("OpenCV FFmpeg backend required for network video")
    image = np.full((32, 48, 3), 100, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    part = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + encoded.tobytes() + b"\r\n"

    class Stream(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            self.wfile.write(part * 12)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Stream) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            with reader(f"http://127.0.0.1:{server.server_port}/video", open_timeout=10) as capture:
                assert capture.open()
                frame = capture.read()
                assert frame.frame_id == 0 and frame.image.shape == image.shape
        finally:
            server.shutdown()
            worker.join(5)
