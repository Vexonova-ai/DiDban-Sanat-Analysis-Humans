"""Verify encoder selection, ordering, playback and failed output cleanup."""

import os
from io import BytesIO
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.core.exceptions import StorageError
from src.storage import video_encoder
from src.storage.video_encoder import VideoEncoder


@pytest.mark.parametrize("extension", ["webm", "avi"])
def test_real_software_output_preserves_frame_order_and_fps(tmp_path, extension):
    path = tmp_path / f"annotated.{extension}"
    encoder = VideoEncoder(path, 25, (65, 47), "opencv")
    values = [20, 50, 80, 110, 140, 170, 200]
    for level in values:
        # A non-contiguous source and odd dimensions require a padded encoder input.
        image = np.full((47, 130, 3), level, np.uint8)[:, ::2]
        encoder.write(image)
    assert not path.exists()
    report = encoder.finish()
    assert report["submitted_frames"] == report["verified_frames"] == len(values)
    assert (report["width"], report["height"]) == (66, 48)
    assert report["playback_fps"] == pytest.approx(25)
    assert report["file_bytes"] == path.stat().st_size
    assert report["hardware_accelerated"] is False
    assert list(tmp_path.iterdir()) == [path]
    capture = cv2.VideoCapture(str(path))
    try:
        for expected in values:
            ok, frame = capture.read()
            assert ok and frame.shape == (48, 66, 3)
            assert np.mean(frame[5:-5, 5:-5]) == pytest.approx(expected, abs=6)
        assert not capture.read()[0]
    finally:
        capture.release()


def test_auto_webm_falls_back_when_ffmpeg_cannot_start(tmp_path):
    path = tmp_path / "annotated.webm"
    encoder = VideoEncoder(path, 30, (64, 48), ffmpeg_path=str(tmp_path / "missing.exe"))
    encoder.write(np.zeros((48, 64, 3), np.uint8))
    report = encoder.finish()
    assert report["backend"] == "OpenCV/FFMPEG"
    assert report["codec"] == "vp8"
    assert "libvpx" in report["fallbacks"][0]


def test_auto_mp4_probes_nvenc_before_software_fallback(tmp_path, monkeypatch):
    attempts = []

    def probe(self, spec, executable):
        attempts.append(spec.name)
        if spec.hardware:
            raise StorageError("GPU encoder initialization rejected")

    class Writer:
        def abort(self):
            pass

    monkeypatch.setattr(VideoEncoder, "_probe", probe)
    monkeypatch.setattr(video_encoder, "_open_writer", lambda *args: Writer())
    encoder = VideoEncoder(tmp_path / "annotated.mp4", 30, (64, 48), ffmpeg_path="ffmpeg")
    assert attempts == ["h264_nvenc", "libx264"]
    assert encoder.spec.name == "libx264" and encoder.spec.hardware is False
    assert "GPU encoder initialization rejected" in encoder.fallbacks[0]
    encoder.abort()


def test_explicit_nvenc_failure_does_not_change_codec_or_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(video_encoder.shutil, "which", lambda _: None)
    with pytest.raises(StorageError, match="FFmpeg executable unavailable"):
        VideoEncoder(tmp_path / "annotated.mp4", 30, (64, 48), "nvenc")
    assert not list(tmp_path.iterdir())


def test_auto_prefers_verified_nvenc(tmp_path, monkeypatch):
    monkeypatch.setattr(VideoEncoder, "_probe", lambda *args: None)
    monkeypatch.setattr(video_encoder, "_open_writer", lambda *args: None)
    encoder = VideoEncoder(tmp_path / "annotated.mp4", 30, (64, 48), ffmpeg_path="ffmpeg")
    assert encoder.spec.name == "h264_nvenc"
    assert encoder.spec.hardware is True
    assert not encoder.fallbacks


def test_missing_frame_is_an_error_and_partial_video_is_removed(tmp_path, monkeypatch):
    path = tmp_path / "annotated.avi"
    encoder = VideoEncoder(path, 30, (64, 48), "opencv")
    image = np.zeros((48, 64, 3), np.uint8)
    encoder.write(image)
    # Simulate OpenCV's void write call silently failing to store one frame.
    monkeypatch.setattr(encoder.writer, "write", lambda _: None)
    encoder.write(image)
    with pytest.raises(StorageError, match="decoded 1 of 2 frames"):
        encoder.finish()
    assert not list(tmp_path.iterdir())


def test_abort_discards_incomplete_output_after_invalid_frame(tmp_path):
    encoder = VideoEncoder(tmp_path / "annotated.avi", 30, (64, 48), "opencv")
    encoder.write(np.zeros((48, 64, 3), np.uint8))
    with pytest.raises(StorageError, match="dimensions or pixel type"):
        encoder.write(np.zeros((48, 63, 3), np.uint8))
    encoder.abort()
    assert not list(tmp_path.iterdir())


def test_existing_destination_is_preserved(tmp_path):
    path = tmp_path / "annotated.avi"
    path.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        VideoEncoder(path, 30, (64, 48))
    assert path.read_bytes() == b"existing"


def test_ffmpeg_submission_retries_short_pipe_writes():
    received = bytearray()

    def short_write(data):
        length = min(7, len(data))
        received.extend(data[:length])
        return length

    writer = video_encoder._FFmpegWriter.__new__(video_encoder._FFmpegWriter)
    writer.process = SimpleNamespace(stdin=SimpleNamespace(write=short_write))
    image = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    writer.write(image)
    assert received == image.tobytes()


def test_ffmpeg_broken_pipe_reports_child_error():
    def broken_pipe(data):
        raise BrokenPipeError("broken pipe")

    writer = video_encoder._FFmpegWriter.__new__(video_encoder._FFmpegWriter)
    writer.process = SimpleNamespace(stdin=SimpleNamespace(write=broken_pipe))
    writer.log = BytesIO(b"device initialization failed")
    with pytest.raises(StorageError, match="device initialization failed"):
        writer.write(np.zeros((4, 5, 3), np.uint8))


@pytest.mark.parametrize("extension", ["mp4", "webm"])
def test_optional_ffmpeg_software_export_is_playable(tmp_path, extension):
    executable = os.environ.get("TEST_FFMPEG_PATH")
    if not executable:
        pytest.skip("Set TEST_FFMPEG_PATH to exercise optional standalone FFmpeg")
    path = tmp_path / f"annotated.{extension}"
    encoder = VideoEncoder(path, 30, (64, 48), "software", executable)
    try:
        assert encoder.spec.backend == "FFmpeg CLI"
        for level in (40, 100, 160):
            encoder.write(np.full((48, 64, 3), level, np.uint8))
        report = encoder.finish()
    finally:
        encoder.abort()
    assert report["verified_frames"] == 3
    assert report["codec"] == ("h264" if extension == "mp4" else "vp8")
    assert path.is_file()


def test_optional_nvenc_export_is_playable(tmp_path):
    executable = os.environ.get("TEST_NVENC_FFMPEG_PATH")
    if not executable:
        pytest.skip("Set TEST_NVENC_FFMPEG_PATH on a supported NVIDIA system")
    path = tmp_path / "annotated.mp4"
    encoder = VideoEncoder(path, 30, (640, 480), "nvenc", executable)
    try:
        for level in (40, 100, 160):
            encoder.write(np.full((480, 640, 3), level, np.uint8))
        report = encoder.finish()
    finally:
        encoder.abort()
    assert report["encoder"] == "h264_nvenc"
    assert report["hardware_accelerated"] is True
    assert report["submitted_frames"] == report["verified_frames"] == 3
