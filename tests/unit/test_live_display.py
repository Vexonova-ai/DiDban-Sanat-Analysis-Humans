"""Exercise GUI controls on the owning thread without requiring a desktop."""

from threading import Event, current_thread
from time import perf_counter, sleep

import cv2
import numpy as np
import pytest

from src.pipeline.live_display import LiveDisplay


def test_live_display_pauses_resumes_and_cancels(monkeypatch):
    cancel = Event()
    owner = current_thread()
    shown = []
    advanced = Event()
    closed = []
    keys = []
    deadline = perf_counter() + 5

    def gui(*args):
        assert current_thread() is owner

    def show(title, image):
        gui()
        shown.append(image)

    def key(_):
        gui()
        assert perf_counter() < deadline
        if len(shown) >= 2 and not keys:
            keys.append("pause")
            return ord(" ")
        if keys == ["pause"]:
            assert not advanced.is_set()
            keys.append("resume")
            return ord(" ")
        if len(shown) >= 5 and keys == ["pause", "resume"]:
            keys.append("exit")
            return ord("q")
        sleep(0.001)
        return -1

    monkeypatch.setattr(cv2, "namedWindow", gui)
    monkeypatch.setattr(cv2, "imshow", show)
    monkeypatch.setattr(cv2, "waitKey", key)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(cv2, "destroyWindow", lambda title: closed.append(title))
    image = np.zeros((64, 64, 3), dtype=np.uint8)

    def process(present):
        assert current_thread() is not owner
        stats = {"frames": 1, "total": 2, "processing_fps": 10, "input_fps": 30, "device": "cpu"}
        first = present(image, stats)
        advanced.set()
        second = present(image, dict(stats, frames=2))
        assert first is not None and second is not None and second >= first
        return {"state": "cancelled" if cancel.is_set() else "completed"}

    assert LiveDisplay(cancel).run(process)["state"] == "cancelled"
    assert keys == ["pause", "resume", "exit"]
    assert len(closed) == 1 and advanced.is_set()
    assert not image.any()  # Display HUD must not mutate the exported image.


@pytest.mark.parametrize("exit_method", ["escape", "window"])
def test_live_display_exit_during_startup(monkeypatch, exit_method):
    cancel = Event()
    monkeypatch.setattr(cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(cv2, "waitKey", lambda _: 27 if exit_method == "escape" else -1)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 0 if exit_method == "window" else 1)
    monkeypatch.setattr(cv2, "destroyWindow", lambda _: None)

    def process(_):
        assert cancel.wait(5)
        return {"state": "cancelled"}

    assert LiveDisplay(cancel).run(process)["state"] == "cancelled"


def test_live_cancel_releases_frame_enqueued_during_gui_wait(monkeypatch):
    cancel, allow_present, queued = Event(), Event(), Event()
    display = LiveDisplay(cancel)
    put = display._frames.put_nowait

    def put_and_signal(frame):
        put(frame)
        queued.set()

    def exit_after_enqueue(_):
        allow_present.set()
        assert queued.wait(5)
        return ord("q")

    monkeypatch.setattr(display._frames, "put_nowait", put_and_signal)
    monkeypatch.setattr(cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(cv2, "waitKey", exit_after_enqueue)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(cv2, "destroyWindow", lambda _: None)

    def process(present):
        assert allow_present.wait(5)
        assert present(np.zeros((64, 64, 3), dtype=np.uint8), {}) is None
        return {"state": "cancelled"}

    assert display.run(process)["state"] == "cancelled"
    assert display._frames.empty()
