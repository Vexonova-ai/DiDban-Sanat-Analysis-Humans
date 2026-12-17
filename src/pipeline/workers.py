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
    if capacity < 1:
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
                return queue.get(timeout=0.05)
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
        iterator = iter(source())
        try:
            while active():
                try:
                    packet = next(iterator)
                except StopIteration:
                    break
                put(incoming, packet)
            put(incoming, end)
        finally:
            close = getattr(iterator, "close", None)
            if close is not None:
                close()

    def track() -> None:
        while active():
            packet = take(incoming)
            if packet is end:
                break
            put(outgoing, transform(packet))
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
    for thread in threads:
        thread.start()
    try:
        yield consume()
    finally:
        stopped.set()
        for thread in threads:
            thread.join()
