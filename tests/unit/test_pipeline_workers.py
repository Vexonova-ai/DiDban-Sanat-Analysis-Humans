"""Exercise ordered transport and worker shutdown without inference dependencies."""

import gc
import weakref
from threading import Event, Thread, current_thread
from threading import enumerate as threads

import pytest

from src.pipeline.profiling import RunProfiler
from src.pipeline.workers import sequential_frames, staged_frames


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


def test_consumer_failure_interrupts_blocked_source_before_join():
    reading, interrupted = Event(), Event()

    def source():
        yield 0
        reading.set()
        assert interrupted.wait(3)

    with pytest.raises(RuntimeError, match="consumer failed"):
        with staged_frames(source, int, Event(), 1, interrupt_source=interrupted.set) as packets:
            assert next(packets) == 0
            assert reading.wait(3)
            raise RuntimeError("consumer failed")
    assert interrupted.is_set()
    assert_stopped()


def test_empty_source_and_pre_cancelled_run():
    for cancel in (Event(), Event()):
        with staged_frames(lambda: iter([]), lambda x: x, cancel) as packets:
            assert list(packets) == []
        cancel.set()
        with staged_frames(lambda: iter(range(10)), lambda x: x, cancel) as packets:
            assert list(packets) == []
    assert_stopped()


def test_late_source_cleanup_failure_is_reported_on_early_exit():
    def source():
        try:
            yield from range(1000)
        finally:
            raise RuntimeError("reader close failed")

    with pytest.raises(RuntimeError, match="reader close failed"):
        with staged_frames(source, lambda x: x, Event(), 1) as packets:
            assert next(packets) == 0
    assert_stopped()


def test_source_cleanup_completes_before_end_of_stream():
    closed = Event()

    class Source:
        def __iter__(self):
            return self

        def __next__(self):
            raise StopIteration

        def close(self):
            closed.set()
            raise RuntimeError("reader close failed")

    with pytest.raises(RuntimeError, match="reader close failed"):
        with staged_frames(Source, lambda x: x, Event(), 1) as packets:
            list(packets)
    assert closed.is_set()
    assert_stopped()


def test_partial_worker_startup_joins_started_producer(monkeypatch):
    opened, closed = Event(), Event()
    start = Thread.start

    def source():
        opened.set()
        try:
            yield from range(1000)
        finally:
            closed.set()

    def fail_tracking_start(thread):
        if thread.name == "didban-tracking":
            assert opened.wait(3)
            raise RuntimeError("tracking startup failed")
        start(thread)

    monkeypatch.setattr(Thread, "start", fail_tracking_start)
    with pytest.raises(RuntimeError, match="tracking startup failed"):
        with staged_frames(source, lambda x: x, Event(), 1):
            pytest.fail("No consumer should start")
    assert closed.is_set()
    assert_stopped()


def test_backpressure_bounds_objects_and_cancel_releases_queued_references():
    saturated, overproduced = Event(), Event()
    refs = []

    class Packet:
        def __init__(self, value):
            self.value = value

    def source():
        for value in range(100):
            packet = Packet(value)
            refs.append(weakref.ref(packet))
            if value == 4:
                saturated.set()
            elif value > 4:
                overproduced.set()
            yield packet

    cancel = Event()
    profiler = RunProfiler()
    with staged_frames(source, lambda packet: packet, cancel, 1, profiler=profiler) as packets:
        assert next(packets).value == 0
        assert saturated.wait(3)
        assert not overproduced.wait(0.1)
        cancel.set()
        assert list(packets) == []
    gc.collect()
    assert len(refs) == 5
    assert all(ref() is None for ref in refs)
    for queue in profiler.queues.values():
        report = queue.report()
        assert report["enqueued"] == report["dequeued"] + report["drained_on_shutdown"]
        assert report["peak_depth"] == 1 and report["final_depth"] == 0
        assert 0 <= report["utilization_fraction"] <= 1
    assert_stopped()


def test_profiled_transport_excludes_end_tokens_and_counts_all_transfers():
    profiler = RunProfiler()
    with staged_frames(lambda: range(20), lambda x: x, Event(), 2, profiler=profiler) as packets:
        assert list(packets) == list(range(20))
    for queue in profiler.queues.values():
        report = queue.report()
        assert report["enqueued"] == report["dequeued"] == 20
        assert report["drained_on_shutdown"] == report["final_depth"] == 0
        for metric in ("residence_seconds", "producer_wait_seconds", "consumer_wait_seconds"):
            assert report[metric]["count"] == 20 and report[metric]["min"] >= 0
        assert 0 <= report["mean_depth"] <= 2 and 0 <= report["full_fraction"] <= 1


def test_sequential_transport_parity_and_early_close():
    closed = Event()

    def source():
        try:
            yield from range(20)
        finally:
            closed.set()

    with sequential_frames(source, lambda x: x * 2, Event()) as packets:
        assert list(packets) == list(range(0, 40, 2))
    assert closed.is_set()
    closed.clear()
    with sequential_frames(source, lambda x: x, Event()) as packets:
        assert next(packets) == 0
    assert closed.is_set()


def test_sequential_consumer_failure_preserves_primary_error():
    def source():
        try:
            yield 1
        finally:
            raise RuntimeError("reader close failed")

    with pytest.raises(ValueError, match="consumer failed") as failure:
        with sequential_frames(source, lambda x: x, Event()) as packets:
            assert next(packets) == 1
            raise ValueError("consumer failed")
    assert "reader close failed" in failure.value.__notes__[0]
