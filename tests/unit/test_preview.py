"""Latest-only preview snapshots and bounded JPEG encoding."""

import cv2
import numpy as np
import pytest

from src.pipeline.preview import MAX_PREVIEW_BYTES, MAX_PREVIEW_SIDE, PreviewStore


def test_slow_viewer_gets_only_the_latest_frame() -> None:
    """An obsolete viewer offset must never replay intermediate JPEGs."""
    store = PreviewStore()
    for index in range(4):
        assert store.publish(index, np.zeros((16, 16, 3), dtype=np.uint8))
    assert store.newer_than(0).frame_id == 3


@pytest.mark.parametrize("shape", [(72, 1920), (1920, 72), (64, 32)])
def test_preview_is_bounded_and_snapshots_are_immutable(shape):
    store = PreviewStore()
    assert store.snapshot() is None
    assert not store.publish(0, np.empty((0, 0, 3), dtype=np.uint8))
    image = np.full((*shape, 3), 30, dtype=np.uint8)
    assert store.publish(0, image)
    first = store.snapshot()
    assert first.frame_id == 0 and isinstance(first.jpeg, bytes)
    assert 0 < len(first.jpeg) <= MAX_PREVIEW_BYTES
    decoded = cv2.imdecode(np.frombuffer(first.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert max(decoded.shape[:2]) <= MAX_PREVIEW_SIDE
    assert decoded.mean() == pytest.approx(30, abs=1)

    image[:] = 180
    assert store.publish(5, image)
    latest = store.snapshot()
    assert latest.frame_id == 5 and latest.jpeg != first.jpeg
    assert cv2.imdecode(np.frombuffer(first.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR).mean() == (
        pytest.approx(30, abs=1)
    )


@pytest.mark.parametrize("failure", ["false", "exception", "oversized"])
def test_failed_encode_preserves_previous_snapshot(monkeypatch, failure):
    store = PreviewStore()
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    assert store.publish(0, image)
    first = store.snapshot()

    if failure == "false":
        monkeypatch.setattr(cv2, "imencode", lambda *args: (False, None))
    elif failure == "exception":

        def fail(*args):
            raise cv2.error("Cannot encode preview")

        monkeypatch.setattr(cv2, "imencode", fail)
    else:
        monkeypatch.setattr("src.pipeline.preview.MAX_PREVIEW_BYTES", 1)

    assert not store.publish(1, image)
    assert store.snapshot() is first


def test_preview_interest_and_refresh_rate_use_monotonic_time(monkeypatch):
    now = 100.0
    monkeypatch.setattr("src.pipeline.preview.perf_counter", lambda: now)
    store = PreviewStore(demand_driven=True)
    assert not store.due(2)
    store.request_preview()
    assert store.due(2)
    assert not store.due(2)
    now += 0.5
    assert store.due(2)
    assert not store.due(0)
    now += 3
    assert not store.due(2)
    store.request_preview()
    assert store.due(2)


def test_configured_preview_resolution_is_independent_of_output_width():
    store = PreviewStore()
    store.configure(320)
    assert store.publish(0, np.zeros((720, 1280, 3), dtype=np.uint8))
    decoded = cv2.imdecode(np.frombuffer(store.snapshot().jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[:2] == (180, 320)
