"""Synchronous, verified annotated-video encoders with format-preserving fallback."""

import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from time import perf_counter
from typing import Protocol

import cv2
import numpy as np

from src.core.exceptions import StorageError


@dataclass(frozen=True)
class EncoderSpec:
    """One explicit encoder implementation and its selected settings."""

    name: str
    codec: str
    backend: str
    hardware: bool | None
    arguments: tuple[str, ...] = ()
    api: int = cv2.CAP_FFMPEG
    fourcc: str = ""


class _Writer(Protocol):
    def write(self, image: np.ndarray) -> None: ...

    def close(self) -> None: ...

    def abort(self) -> None: ...


class _OpenCVWriter:
    def __init__(self, path: Path, spec: EncoderSpec, fps: float, size: tuple[int, int]) -> None:
        self.writer = cv2.VideoWriter(
            str(path), spec.api, cv2.VideoWriter_fourcc(*spec.fourcc), fps, size
        )
        if not self.writer.isOpened():
            self.writer.release()
            raise StorageError(f"{spec.name} could not open the video writer")

    def write(self, image: np.ndarray) -> None:
        self.writer.write(image)

    def close(self) -> None:
        self.writer.release()

    def abort(self) -> None:
        self.close()


def _ffmpeg_command(
    executable: str, path: Path, spec: EncoderSpec, fps: float, size: tuple[int, int]
) -> list[str]:
    width, height = size
    return [
        executable,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostats",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-filter_threads",
        "1",
        "-c:v",
        spec.name,
        *spec.arguments,
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]


class _FFmpegWriter:
    """Feed packed BGR frames through a blocking pipe without a Python frame queue."""

    def __init__(
        self, executable: str, path: Path, spec: EncoderSpec, fps: float, size: tuple[int, int]
    ) -> None:
        # A regular temporary log file cannot fill an unread stderr pipe.
        self.log = TemporaryFile(mode="w+b")
        try:
            self.process = subprocess.Popen(
                _ffmpeg_command(executable, path, spec, fps, size),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=self.log,
                bufsize=0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except BaseException:
            self.log.close()
            raise

    def _error(self) -> str:
        self.log.seek(max(0, self.log.seek(0, 2) - 4096))
        return self.log.read().decode("utf-8", errors="replace").strip()

    def write(self, image: np.ndarray) -> None:
        # Raw FileIO can perform a short write. The memoryview retains frame ownership
        # until every byte has been accepted, without allocating a tobytes() copy.
        pending = memoryview(image).cast("B")
        try:
            while pending:
                written = self.process.stdin.write(pending)
                if not written:
                    raise BrokenPipeError("FFmpeg stopped accepting frames")
                pending = pending[written:]
        except OSError as error:
            raise StorageError(
                f"FFmpeg frame submission failed: {self._error() or error}"
            ) from error

    def close(self) -> None:
        try:
            self.process.stdin.close()
            try:
                code = self.process.wait(timeout=30)
            except subprocess.TimeoutExpired as error:
                raise StorageError("FFmpeg did not finalize the video within 30 seconds") from error
            if code:
                raise StorageError(f"FFmpeg exited with code {code}: {self._error()}")
        finally:
            self.abort()

    def abort(self) -> None:
        try:
            if self.process.poll() is None:
                self.process.kill()
            self.process.stdin.close()
            self.process.wait()
        finally:
            self.log.close()


def _candidates(format: str, preference: str, executable: str | None) -> list[EncoderSpec]:
    candidates = []
    if executable and preference != "opencv":
        if format == "mp4":
            if preference in ("auto", "nvenc"):
                candidates.append(
                    EncoderSpec(
                        "h264_nvenc",
                        "h264",
                        "FFmpeg CLI",
                        True,
                        (
                            "-preset",
                            "p4",
                            "-rc",
                            "vbr",
                            "-cq",
                            "23",
                            "-b:v",
                            "0",
                            "-bf",
                            "0",
                            "-movflags",
                            "+faststart",
                        ),
                    )
                )
            if preference != "nvenc":
                candidates.append(
                    EncoderSpec(
                        "libx264",
                        "h264",
                        "FFmpeg CLI",
                        False,
                        (
                            "-preset",
                            "veryfast",
                            "-crf",
                            "20",
                            "-threads",
                            "4",
                            "-movflags",
                            "+faststart",
                        ),
                    )
                )
        elif format == "webm":
            candidates.append(
                EncoderSpec(
                    "libvpx",
                    "vp8",
                    "FFmpeg CLI",
                    False,
                    (
                        "-deadline",
                        "realtime",
                        "-cpu-used",
                        "5",
                        "-threads",
                        "4",
                        "-lag-in-frames",
                        "0",
                        "-crf",
                        "12",
                        "-b:v",
                        "8M",
                    ),
                )
            )
    if preference != "nvenc":
        codec, fourcc = {
            "webm": ("vp8", "VP80"),
            "avi": ("mjpeg", "MJPG"),
            "mp4": ("h264", "avc1"),
        }[format]
        candidates.append(
            EncoderSpec(f"OpenCV {fourcc}", codec, "OpenCV/FFMPEG", False, fourcc=fourcc)
        )
        if format == "avi":
            candidates.append(
                EncoderSpec(
                    "OpenCV MJPEG",
                    codec,
                    "OpenCV/CV_MJPEG",
                    False,
                    api=cv2.CAP_OPENCV_MJPEG,
                    fourcc=fourcc,
                )
            )
        elif format == "mp4" and preference != "software":
            # MSMF can delegate to a platform encoder. OpenCV cannot verify its hardware use.
            candidates.append(
                EncoderSpec(
                    "OpenCV H.264", codec, "OpenCV/MSMF", None, api=cv2.CAP_MSMF, fourcc=fourcc
                )
            )
    return candidates


def _open_writer(
    path: Path, spec: EncoderSpec, executable: str | None, fps: float, size: tuple[int, int]
) -> _Writer:
    if spec.backend == "FFmpeg CLI":
        assert executable is not None
        return _FFmpegWriter(executable, path, spec, fps, size)
    return _OpenCVWriter(path, spec, fps, size)


def _verify(
    path: Path, codec: str, fps: float, size: tuple[int, int], expected_frames: int
) -> dict:
    """Decode every frame before making the file available to other consumers."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise StorageError("Encoded video cannot be opened for playback")
        actual_fps = capture.get(cv2.CAP_PROP_FPS)
        actual_size = (
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        tag = int(capture.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((tag >> (8 * i)) & 255) for i in range(4)).lower()
        codec_tags = {"vp8": {"vp80", "vp8 "}, "mjpeg": {"mjpg", "jpeg"}, "h264": {"h264", "avc1"}}
        if (
            actual_size != size
            or not math.isclose(actual_fps, fps, rel_tol=0.001, abs_tol=0.001)
            or fourcc not in codec_tags[codec]
        ):
            raise StorageError(
                f"Unexpected encoded video metadata: {fourcc}, {actual_size}, {actual_fps} FPS"
            )
        ok, first = capture.read()
        if not ok or first.shape != (size[1], size[0], 3):
            raise StorageError("Encoded video has no readable first frame")
        decoded = 1
        while capture.grab():
            decoded += 1
        if decoded != expected_frames:
            raise StorageError(f"Encoded video decoded {decoded} of {expected_frames} frames")
        return {
            "verified_frames": decoded,
            "playback_fps": actual_fps,
            "file_bytes": path.stat().st_size,
            "fourcc": fourcc,
        }
    finally:
        capture.release()


class VideoEncoder:
    """Own one ordered video stream; publish only a finalized, decodable file."""

    def __init__(
        self,
        path: Path,
        fps: float,
        size: tuple[int, int],
        preference: str = "auto",
        ffmpeg_path: str | None = None,
    ) -> None:
        started = perf_counter()
        self.path = path
        self.partial = path.with_name(f".{path.stem}.partial{path.suffix}")
        if path.exists() or self.partial.exists():
            raise FileExistsError("Annotated video destination already exists")
        if (
            path.suffix not in (".webm", ".avi", ".mp4")
            or preference not in ("auto", "software", "nvenc", "opencv")
            or (preference == "nvenc" and path.suffix != ".mp4")
            or not math.isfinite(fps)
            or fps <= 0
            or len(size) != 2
            or any(dimension <= 0 for dimension in size)
        ):
            raise ValueError("Invalid annotated video format, encoder, FPS or dimensions")
        self.fps = fps
        self.input_size = size
        # Common YUV encoders require even dimensions. Preserve pixels by padding.
        self.size = tuple(dimension + dimension % 2 for dimension in size)
        self.frames = 0
        self.write_seconds = 0.0
        self.fallbacks: list[str] = []
        executable = ffmpeg_path or shutil.which("ffmpeg")
        format = path.suffix[1:]
        if not executable and preference in ("auto", "nvenc", "software") and format != "avi":
            self.fallbacks.append("FFmpeg executable unavailable")
        for spec in _candidates(format, preference, executable):
            try:
                self._probe(spec, executable)
                self.writer = _open_writer(self.partial, spec, executable, fps, self.size)
            except (OSError, StorageError, cv2.error, subprocess.SubprocessError) as error:
                self.partial.unlink(missing_ok=True)
                self.fallbacks.append(f"{spec.name} ({spec.backend}): {error}")
                continue
            self.spec = spec
            break
        else:
            raise StorageError(
                f"No {format.upper()} encoder available: {'; '.join(self.fallbacks)}"
            )
        self.setup_seconds = perf_counter() - started

    def _probe(self, spec: EncoderSpec, executable: str | None) -> None:
        # Test actual encoding, muxing and decoding at the requested dimensions and FPS.
        with TemporaryDirectory(prefix="encoder-probe-", dir=self.path.parent) as temp:
            probe = Path(temp) / self.path.name
            image = np.zeros((self.size[1], self.size[0], 3), dtype=np.uint8)
            if spec.backend == "FFmpeg CLI":
                assert executable is not None
                result = subprocess.run(
                    _ffmpeg_command(executable, probe, spec, self.fps, self.size),
                    input=image.tobytes(),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    timeout=20,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if result.returncode:
                    detail = result.stderr.decode("utf-8", errors="replace").strip()
                    raise StorageError(f"FFmpeg probe failed: {detail}")
            else:
                writer = _open_writer(probe, spec, executable, self.fps, self.size)
                try:
                    writer.write(image)
                finally:
                    writer.close()
            _verify(probe, spec.codec, self.fps, self.size, 1)

    def write(self, image: np.ndarray) -> None:
        """Submit one BGR frame synchronously, with padding only when required."""
        started = perf_counter()
        width, height = self.input_size
        if image.shape != (height, width, 3) or image.dtype != np.uint8:
            raise StorageError("Annotated frame dimensions or pixel type changed during encoding")
        if self.size != self.input_size:
            image = cv2.copyMakeBorder(
                image, 0, self.size[1] - height, 0, self.size[0] - width, cv2.BORDER_CONSTANT
            )
        elif not image.flags.c_contiguous:
            image = np.ascontiguousarray(image)
        self.writer.write(image)
        self.frames += 1
        self.write_seconds += perf_counter() - started

    def finish(self) -> dict:
        """Flush the encoder, check frame count and playback, then publish the file."""
        started = perf_counter()
        try:
            self.writer.close()
            close_seconds = perf_counter() - started
            verification_started = perf_counter()
            verified = _verify(self.partial, self.spec.codec, self.fps, self.size, self.frames)
            verification_seconds = perf_counter() - verification_started
            self.partial.rename(self.path)
        except BaseException:
            self.abort()
            raise
        return {
            "encoder": self.spec.name,
            "codec": self.spec.codec,
            "backend": self.spec.backend,
            "hardware_accelerated": self.spec.hardware,
            "settings": list(self.spec.arguments),
            "width": self.size[0],
            "height": self.size[1],
            "submitted_frames": self.frames,
            "setup_seconds": self.setup_seconds,
            "write_seconds": self.write_seconds,
            "mean_write_ms": self.write_seconds * 1000 / self.frames,
            "close_seconds": close_seconds,
            "verification_seconds": verification_seconds,
            "fallbacks": self.fallbacks,
            **verified,
        }

    def abort(self) -> None:
        """Discard incomplete video output after a failed frame or encoder."""
        try:
            self.writer.abort()
        finally:
            self.partial.unlink(missing_ok=True)
