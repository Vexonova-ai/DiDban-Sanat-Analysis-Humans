"""Ordered, bounded stage transport with cooperative cancellation and error propagation."""

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import perf_counter

from src.pipeline.profiling import QueueProfile, RunProfiler


class _ProfiledQueue(Queue):
    """Record queue mutations under Queue's own mutex, excluding the end token."""

    def __init__(self, capacity: int, end: object, profile: QueueProfile) -> None:
        super().__init__(capacity)
        self.end = end
        self.profile = profile
        self.enqueued_at: deque[float] = deque()
        self.draining = False

    def _put(self, item: object) -> None:
        super()._put(item)
        if item is not self.end:
            now = perf_counter()
            self.enqueued_at.append(now)
            self.profile.push(now)

    def _get(self) -> object:
        item = super()._get()
        if item is not self.end:
            self.profile.pop(perf_counter(), self.enqueued_at.popleft(), discarded=self.draining)
        return item


@contextmanager
def staged_frames[T, U](
    source: Callable[[], Iterable[T]],
    transform: Callable[[T], U],
    cancel: Event,
    capacity: int = 8,
    *,
    profiler: RunProfiler | None = None,
    interrupt_source: Callable[[], None] | None = None,
) -> Iterator[Iterator[U]]:
    """Run two producers while the caller owns the third, consuming stage.

    Each queue retains at most ``capacity`` packets. Arrays transfer ownership;
    producers must not mutate published packets. Closing the context joins both
    workers, including after consumer errors. A live source may supply a nonblocking
    interrupt callback to stop a pending capture read before the join. Native inference waits
    for its current call to return.
    """
    if type(capacity) is not int or capacity < 1:
        raise ValueError("Queue capacity must be positive")
    errors: Queue[BaseException] = Queue()
    stopped = Event()
    end = object()
    incoming: Queue = (
        _ProfiledQueue(capacity, end, profiler.queue("detection_to_tracking", capacity))
        if profiler is not None and profiler.detailed
        else Queue(capacity)
    )
    outgoing: Queue = (
        _ProfiledQueue(capacity, end, profiler.queue("tracking_to_consumer", capacity))
        if profiler is not None and profiler.detailed
        else Queue(capacity)
    )

    def active() -> bool:
        return not (stopped.is_set() or cancel.is_set())

    def put(queue: Queue, value: object) -> None:
        measured = isinstance(queue, _ProfiledQueue) and value is not end
        started = perf_counter() if measured else 0.0
        while active():
            try:
                queue.put(value, timeout=0.05)
                if measured:
                    queue.profile.put_wait.append(perf_counter() - started)
                return
            except Full:
                pass
        if measured:
            queue.profile.aborted_put_wait.append(perf_counter() - started)

    def take(queue: Queue) -> object:
        measured = isinstance(queue, _ProfiledQueue)
        started = perf_counter() if measured else 0.0
        while active():
            try:
                value = queue.get(timeout=0.05)
                if measured and value is not end:
                    queue.profile.get_wait.append(perf_counter() - started)
                return value if active() else end
            except Empty:
                pass
        return end

    def protect(action: Callable[[], None]) -> None:
        try:
            action()
        except BaseException as error:
            errors.put(error)
            stopped.set()

    def detect() -> None:
        if not active():
            return
        iterator = iter(source())
        try:
            while active():
                try:
                    packet = next(iterator)
                except StopIteration:
                    break
                put(incoming, packet)
                del packet
        finally:
            close = getattr(iterator, "close", None)
            if close is not None:
                close()
        # A close failure must be published before downstream sees end-of-stream.
        put(incoming, end)

    def track() -> None:
        while active():
            packet = take(incoming)
            if packet is end:
                break
            result = transform(packet)
            del packet
            put(outgoing, result)
            del result
        put(outgoing, end)

    def consume() -> Iterator[U]:
        while active():
            packet = take(outgoing)
            if packet is end:
                break
            yield packet
        if not errors.empty():
            raise errors.get()

    threads = [
        Thread(target=protect, args=(detect,), name="didban-detection"),
        Thread(target=protect, args=(track,), name="didban-tracking"),
    ]
    started: list[Thread] = []
    packets = consume()
    try:
        for thread in threads:
            thread.start()
            started.append(thread)
        yield packets
    finally:
        stopped.set()
        if interrupt_source is not None:
            interrupt_source()
        for thread in started:
            thread.join()
        packets.close()
        # Release abandoned frame and crop references even if the caller kept the iterator.
        for queue in (incoming, outgoing):
            if isinstance(queue, _ProfiledQueue):
                queue.draining = True
            while not queue.empty():
                queue.get_nowait()
            if isinstance(queue, _ProfiledQueue):
                queue.profile.finish(perf_counter())
    # A worker may have failed while cancellation or early consumer exit was joining it.
    if not errors.empty():
        raise errors.get()


@contextmanager
def sequential_frames[T, U](
    source: Callable[[], Iterable[T]],
    transform: Callable[[T], U],
    cancel: Event,
) -> Iterator[Iterator[U]]:
    """Use the same stages on the calling thread, with no intermediate queue."""

    def consume() -> Iterator[U]:
        if cancel.is_set():
            return
        iterator = iter(source())
        try:
            while not cancel.is_set():
                try:
                    packet = next(iterator)
                except StopIteration:
                    break
                if cancel.is_set():
                    break
                result = transform(packet)
                del packet
                if cancel.is_set():
                    break
                yield result
                del result
        finally:
            close = getattr(iterator, "close", None)
            if close is not None:
                close()

    packets = consume()
    try:
        yield packets
    except BaseException as error:
        try:
            packets.close()
        except BaseException as cleanup_error:
            error.add_note(f"Source cleanup also failed: {cleanup_error}")
        raise
    else:
        packets.close()
