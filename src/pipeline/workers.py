"""Ordered, bounded stage transport with cooperative cancellation and error propagation."""

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from queue import Empty, Full, Queue
from threading import Event, Thread


@contextmanager
def staged_frames[T, U](
    source: Callable[[], Iterable[T]],
    transform: Callable[[T], U],
    cancel: Event,
    capacity: int = 8,
) -> Iterator[Iterator[U]]:
    """Run two producers while the caller owns the third, consuming stage.

    Each queue retains at most ``capacity`` packets. Arrays transfer ownership;
    producers must not mutate published packets. Closing the context joins both
    workers, including after consumer errors. Native inference is not interrupted.
    """
    if type(capacity) is not int or capacity < 1:
        raise ValueError("Queue capacity must be positive")
    incoming: Queue = Queue(capacity)
    outgoing: Queue = Queue(capacity)
    errors: Queue[BaseException] = Queue()
    stopped = Event()
    end = object()

    def active() -> bool:
        return not (stopped.is_set() or cancel.is_set())

    def put(queue: Queue, value: object) -> None:
        while active():
            try:
                queue.put(value, timeout=0.05)
                return
            except Full:
                pass

    def take(queue: Queue) -> object:
        while active():
            try:
                value = queue.get(timeout=0.05)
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
        for thread in started:
            thread.join()
        packets.close()
        # Release abandoned frame and crop references even if the caller kept the iterator.
        for queue in (incoming, outgoing):
            while not queue.empty():
                queue.get_nowait()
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
