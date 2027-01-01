"""Pull-based live capture with deadlines independent of native OpenCV calls."""

import math
import multiprocessing as mp
import os
import signal
from collections.abc import Callable
from contextlib import suppress
from ctypes import Array
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from threading import Event
from time import monotonic, monotonic_ns
from typing import Self
from urllib.parse import urlsplit

import numpy as np

from src.core.schemas import FrameData

# A single shared frame, including 4K UHD and DCI. The pipe carries only control data.
MAX_FRAME_BYTES = 4096 * 2160 * 3


@dataclass(frozen=True)
class LiveSource:
    """An explicitly selected camera index or network video URI."""

    target: int | str = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.target) is int:
            if not 0 <= self.target <= 2**31 - 1:
                raise ValueError("Camera index must be a nonnegative OpenCV device index.")
            return
        if not isinstance(self.target, str):
            raise ValueError("Choose a camera index or an RTSP, HTTP, or HTTPS stream URL.")
        try:
            parts = urlsplit(self.target)
            valid = (
                len(self.target) <= 2048
                and not any(char.isspace() or ord(char) < 32 for char in self.target)
                and parts.scheme in {"rtsp", "http", "https"}
                and bool(parts.hostname)
                and (parts.port is None or parts.port > 0)
            )
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("Enter a valid RTSP, HTTP, or HTTPS stream URL.")

    @property
    def kind(self) -> str:
        """Return a public source description without the address or credentials."""
        return "camera" if isinstance(self.target, int) else "stream"


def _capture_worker(
    pipe: Connection, buffer: Array, target: int | str, open_timeout: float, read_timeout: float
) -> None:
    """Own the native capture and deliver one frame per request."""
    # Backend diagnostics can contain the address. Silence native output in this process only.
    os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
    os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
    capture = None
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        with open(os.devnull, "wb") as sink:
            for descriptor in (1, 2):
                with suppress(OSError):
                    os.dup2(sink.fileno(), descriptor)
        import cv2

        set_log_level = getattr(cv2, "setLogLevel", None)
        if set_log_level is not None:
            set_log_level(0)
        if isinstance(target, str):
            capture = cv2.VideoCapture(
                target,
                cv2.CAP_FFMPEG,
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                    round(open_timeout * 1000),
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                    round(read_timeout * 1000),
                ],
            )
        else:
            capture = cv2.VideoCapture(target)
        if not capture.isOpened():
            pipe.send(("open_failed", None))
            return
        pipe.send(("opened", capture.get(cv2.CAP_PROP_FPS)))
        while pipe.recv() == "read":
            ok, image = capture.read()
            captured = monotonic_ns()
            if not ok:
                pipe.send(("disconnected", None))
                return
            if (
                not isinstance(image, np.ndarray)
                or image.dtype != np.uint8
                or image.ndim != 3
                or image.shape[2] != 3
                or not 0 < image.nbytes <= len(buffer)
            ):
                pipe.send(("invalid_frame", None))
                return
            shared = np.frombuffer(buffer, dtype=np.uint8, count=image.size).reshape(image.shape)
            np.copyto(shared, image)
            pipe.send(("frame", (captured, image.shape)))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        # Backends can include the source URI in exceptions. The parent handles EOF.
        pass
    finally:
        try:
            if capture is not None:
                with suppress(Exception):
                    capture.release()
        finally:
            pipe.close()


class LiveVideoReader:
    """Read ordered live frames with a total retry budget and cancelable capture."""

    def __init__(
        self,
        source: LiveSource,
        cancel: Event,
        emit: Callable[[dict], None],
        *,
        open_timeout: float,
        read_timeout: float,
        reconnect_attempts: int,
        fallback_fps: float,
    ) -> None:
        self.source = source
        self._cancel = cancel
        self._interrupt = Event()
        self._emit = emit
        self._open_timeout = open_timeout
        self._read_timeout = read_timeout
        self._retry_budget = reconnect_attempts
        self._retries = 0
        self._context = mp.get_context("spawn")
        self._pipe: Connection | None = None
        self._process: BaseProcess | None = None
        self._buffer: Array | None = None
        self._state = "idle"
        self.failure: str | None = None
        self.failure_code: str | None = None
        self.fps = fallback_fps
        self._fps_estimated = True
        self._frame_clock = (0, 0, 0)

    @property
    def last_capture_ns(self) -> int | None:
        """Monotonic timestamp immediately after the most recent successful native read."""
        count, _, last = self._frame_clock
        return last if count else None

    def status(self) -> dict:
        """Return redacted source state and the rate delivered to the pipeline."""
        count, first, last = self._frame_clock
        return {
            "source_kind": self.source.kind,
            "source_state": self._state,
            "source_error": self.failure,
            "source_reconnects": self._retries,
            "source_fps_estimated": self._fps_estimated,
            "capture_fps": (count - 1) * 1e9 / (last - first)
            if count > 1 and last > first
            else None,
        }

    def _set_state(self, state: str) -> None:
        self._state = state
        self._emit(self.status())

    def _stopping(self) -> bool:
        return self._cancel.is_set() or self._interrupt.is_set()

    def interrupt(self) -> None:
        """Wake a read during worker shutdown, without marking the session cancelled."""
        self._interrupt.set()

    def _receive(self, timeout: float) -> tuple[str, object]:
        deadline = monotonic() + timeout
        while not self._stopping():
            remaining = deadline - monotonic()
            if remaining <= 0:
                return "timeout", None
            try:
                if self._pipe.poll(min(0.05, remaining)):
                    return self._pipe.recv()
            except (EOFError, OSError):
                return "disconnected", None
        return "stopped", None

    def _release_capture(self) -> None:
        if self._pipe is not None:
            self._pipe.close()
            self._pipe = None
        process, self._process = self._process, None
        if process is not None:
            process.join(0.15)
            if process.is_alive():
                process.terminate()
                process.join(0.3)
            if process.is_alive():
                process.kill()
                process.join(0.5)
            process.close()

    def _connect(self) -> tuple[str, object]:
        parent, child = self._context.Pipe()
        process = self._context.Process(
            target=_capture_worker,
            args=(child, self._buffer, self.source.target, self._open_timeout, self._read_timeout),
            name="didban-live-capture",
            daemon=True,
        )
        try:
            process.start()
        except (OSError, RuntimeError):
            parent.close()
            return "open_failed", None
        finally:
            child.close()
        self._pipe, self._process = parent, process
        return self._receive(self._open_timeout)

    def _retry(self) -> bool:
        if self._stopping() or self._retries >= self._retry_budget:
            return False
        self._retries += 1
        self._set_state("reconnecting")
        self._cancel.wait(0.2)
        return not self._stopping()

    def _fail(self, code: str, message: str) -> None:
        if not self._stopping():
            self.failure_code, self.failure = code, message
            self._set_state("failed")

    def open(self) -> bool:
        """Connect before touching the models, retrying within the session budget."""
        if self._state != "idle":
            raise RuntimeError("A live reader can only be opened once.")
        if self._stopping():
            return False
        self._buffer = self._context.RawArray("B", MAX_FRAME_BYTES)
        self._set_state("connecting")
        return self._open_capture(initial=True)

    def _open_capture(self, *, initial: bool) -> bool:
        while not self._stopping():
            outcome, value = self._connect()
            if outcome == "opened":
                if initial and math.isfinite(value) and 0 < value <= 240:
                    self.fps = value
                    self._fps_estimated = False
                self._set_state("connected")
                return True
            self._release_capture()
            if not self._retry():
                if not initial:
                    self._fail("live_disconnected", "Live capture could not reconnect.")
                elif outcome == "timeout":
                    self._fail("live_open_timeout", "Live capture did not open before the timeout.")
                else:
                    self._fail("live_open_failed", "Cannot open the selected live source.")
                break
        return False

    def read(self) -> FrameData | None:
        """Read the next frame and preserve IDs and capture time across reconnects."""
        while not self._stopping() and self._pipe is not None:
            try:
                self._pipe.send("read")
                outcome, payload = self._receive(self._read_timeout)
            except (EOFError, OSError):
                outcome, payload = "disconnected", None
            if self._stopping():
                break
            if outcome == "frame":
                captured, shape = payload
                index, first, last = self._frame_clock
                if index == 0:
                    first = captured
                last = max(captured, last + 1)
                image = np.frombuffer(self._buffer, np.uint8, count=math.prod(shape))
                frame = FrameData(index, (last - first) / 1e9, image.reshape(shape).copy())
                self._frame_clock = (index + 1, first, last)
                return frame
            self._release_capture()
            if outcome == "invalid_frame":
                self._fail(
                    "live_invalid_frame", "Live input must supply BGR frames up to 4K DCI size."
                )
                break
            if not self._retry():
                if outcome == "timeout":
                    self._fail("live_read_timeout", "Live capture did not deliver a frame in time.")
                else:
                    self._fail("live_disconnected", "Live capture stopped delivering frames.")
                break
            if not self._open_capture(initial=False):
                break
        return None

    def close(self) -> None:
        """Release the process and shared frame, even when a native read is stalled."""
        self._release_capture()
        self._buffer = None
        if self._state not in {"failed", "stopped"}:
            self._set_state("stopped")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
