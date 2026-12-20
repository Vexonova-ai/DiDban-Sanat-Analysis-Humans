"""Main-thread OpenCV display with cooperative frame-level backpressure."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from queue import Empty, Queue
from threading import Event
from time import perf_counter

import numpy as np


@dataclass
class _DisplayFrame:
    image: np.ndarray
    stats: dict
    acknowledged: Event
    presented_at: float | None = None


class LiveDisplay:
    """Keep GUI events on the calling thread and at most one frame awaiting display."""

    def __init__(self, cancel: Event) -> None:
        self.cancel = cancel
        self._frames: Queue[_DisplayFrame] = Queue(maxsize=1)
        self.title = "DiDban Human Analytics"

    def present(self, image: np.ndarray, stats: dict) -> float | None:
        """Wait for the GUI to show this frame, or for cancellation."""
        if self.cancel.is_set():
            return None
        pending = _DisplayFrame(image, stats, Event())
        self._frames.put_nowait(pending)
        while not self.cancel.is_set() and not pending.acknowledged.wait(0.05):
            pass
        return pending.presented_at

    def _render(self, pending: _DisplayFrame, paused: bool) -> np.ndarray:
        import cv2

        image = pending.image
        height, width = image.shape[:2]
        if width < 640:
            image = cv2.resize(image, (640, max(1, round(height * 640 / width))))
        stats = pending.stats
        total = stats["total"] if stats["total"] is not None else "?"
        text = (
            f"Frame {stats['frames']}/{total} | {stats['processing_fps']:.1f} processing FPS"
            f" | Source {stats['input_fps']:.1f} FPS | {stats['device'].upper()}"
        )
        controls = (
            "PAUSED - Space: resume | Q/Esc: exit" if paused else "Space: pause | Q/Esc: exit"
        )
        image = cv2.copyMakeBorder(image, 48, 0, 0, 0, cv2.BORDER_CONSTANT, value=(22, 22, 22))
        cv2.putText(image, text, (7, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1)
        cv2.putText(image, controls, (7, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 220, 255), 1)
        return image

    def run(self, process: Callable[[Callable[[np.ndarray, dict], float | None]], dict]) -> dict:
        """Run inference off the GUI thread; close and join on every exit path."""
        import cv2

        try:
            cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
        except cv2.error as error:
            raise RuntimeError("OpenCV cannot open a display window; use --headless") from error
        try:
            cv2.imshow(self.title, np.zeros((360, 640, 3), dtype=np.uint8))
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="didban-display") as executor:
                future = executor.submit(process, self.present)
                pending = None
                latest = None
                paused = False
                try:
                    while not future.done() and not self.cancel.is_set():
                        if pending is None:
                            try:
                                pending = self._frames.get_nowait()
                            except Empty:
                                pass
                            else:
                                latest = pending
                                cv2.imshow(self.title, self._render(latest, paused))
                        key = cv2.waitKey(10) & 0xFF
                        if pending is not None and pending.presented_at is None:
                            pending.presented_at = perf_counter()
                        if key in (ord("q"), ord("Q"), 27):
                            self.cancel.set()
                        elif key == ord(" "):
                            paused = not paused
                            if latest is not None:
                                cv2.imshow(self.title, self._render(latest, paused))
                        try:
                            visible = cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE)
                        except cv2.error:
                            visible = 0
                        if visible < 1:
                            self.cancel.set()
                        if pending is not None and not paused:
                            pending.acknowledged.set()
                            pending = None
                    return future.result()
                finally:
                    if not future.done():
                        self.cancel.set()
        finally:
            # The executor has joined; a frame queued during cancellation is no longer needed.
            try:
                self._frames.get_nowait()
            except Empty:
                pass
            try:
                cv2.destroyWindow(self.title)
            except cv2.error:
                pass  # The user may already have closed the native window.
