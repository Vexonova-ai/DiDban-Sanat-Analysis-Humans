"""Exercise ordered transport and worker shutdown without inference dependencies."""

from threading import Event, current_thread
from threading import enumerate as threads

import pytest

from src.pipeline.workers import staged_frames


def assert_stopped():
    assert not any(t.name.startswith("didban-") for t in threads())


def test_stages_overlap_and_keep_order():
    consumer_ready = Event()
    names = set()

    def source():
        names.add(current_thread().name)
        yield 0
        assert consumer_ready.wait(3)
        yield from range(1, 30)

    def transform(value):
        names.add(current_thread().name)
        return value * 2

    with staged_frames(source, transform, Event(), capacity=1) as packets:
        assert next(packets) == 0
        consumer_ready.set()
        assert list(packets) == list(range(2, 60, 2))
    assert names == {"didban-detection", "didban-tracking"}
    assert_stopped()


@pytest.mark.parametrize("stage", ["source", "tracking", "consumer"])
def test_failure_propagates_and_joins_workers(stage):
    closed = Event()

    def source():
        try:
            for value in range(1000):
                if stage == "source" and value == 10:
                    raise RuntimeError("source")
                yield value
        finally:
            closed.set()

    def transform(value):
        if stage == "tracking" and value == 10:
            raise RuntimeError("tracking")
        return value

    with pytest.raises(RuntimeError, match=stage):
        with staged_frames(source, transform, Event(), capacity=1) as packets:
            for value in packets:
                if stage == "consumer" and value == 10:
                    raise RuntimeError("consumer")
    assert closed.is_set()
    assert_stopped()


def test_cancel_with_backpressure_and_early_consumer_close():
    cancel = Event()
    with staged_frames(lambda: iter(range(10000)), lambda x: x, cancel, 1) as packets:
        assert next(packets) == 0
        cancel.set()
        assert list(packets) == []
    assert_stopped()
    with staged_frames(lambda: iter(range(10000)), lambda x: x, Event(), 1) as packets:
        assert next(packets) == 0
    assert_stopped()


def test_empty_source_and_pre_cancelled_run():
    for cancel in (Event(), Event()):
        with staged_frames(lambda: iter([]), lambda x: x, cancel) as packets:
            assert list(packets) == []
        cancel.set()
        with staged_frames(lambda: iter(range(10)), lambda x: x, cancel) as packets:
            assert list(packets) == []
    assert_stopped()
