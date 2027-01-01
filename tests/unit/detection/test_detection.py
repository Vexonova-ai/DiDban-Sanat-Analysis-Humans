"""Deterministic detection and real codec tests without pretrained weights."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src.core.exceptions import InvalidFrameError, ModelLoadError
from src.core.schemas import FrameData
from src.detection.person_cropper import PersonCropper
from src.detection.person_detector import PersonDetector
from src.detection.preprocessor import FramePreprocessor
from src.detection.stage import DetectionStage
from src.detection.video_reader import VideoReader


def test_half_failure_reloads_fp32_and_retries_same_frame(monkeypatch, tmp_path: Path) -> None:
    """A failed backend cannot leak half weights into the retry or following frame."""
    weights = tmp_path / "local.pt"
    weights.touch()
    half, full = Mock(), Mock()
    half.predict.side_effect = RuntimeError("unsupported precision")
    full.predict.return_value = [SimpleNamespace(boxes=[])]
    loader = Mock(side_effect=[half, full])
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=loader))
    monkeypatch.setitem(
        sys.modules, "ultralytics.cfg", SimpleNamespace(DEFAULT_CFG_DICT={"quantize": None})
    )
    detector = PersonDetector(weights, device="cuda")
    detector.half = True
    image = np.zeros((8, 10, 3), dtype=np.uint8)
    assert detector.detect(FrameData(0, 0.0, image)) == []
    assert detector.detect(FrameData(1, 0.1, image)) == []
    assert half.predict.call_args.kwargs["quantize"] == 16
    assert full.predict.call_count == 2
    assert full.predict.call_args_list[0].kwargs["source"] is image
    assert not detector.half and "quantize" not in full.predict.call_args.kwargs


def test_validation_and_crop() -> None:
    image = np.zeros((8, 10, 3), dtype=np.uint8)
    frame = FrameData(0, 0.0, image)
    assert FramePreprocessor().process(frame) is frame
    crop = PersonCropper().crop(image, (-1, 2, 20, 7))
    assert crop.shape == (5, 10, 3)
    assert not np.shares_memory(crop, image)
    with pytest.raises(InvalidFrameError):
        PersonCropper().crop(image, (10, 0, 11, 4))
    with pytest.raises(InvalidFrameError):
        FramePreprocessor().process(FrameData(0, 0.0, image.astype(float)))


def test_detector_and_empty_stage() -> None:
    frame = FrameData(4, 0.4, np.zeros((8, 10, 3), dtype=np.uint8))
    box = Mock()
    box.conf.item.return_value = 0.8
    box.cls.item.return_value = 0
    box.xyxy = [Mock()]
    box.xyxy[0].cpu().tolist.return_value = [-1.2, 2.2, 11.1, 7.1]
    model = Mock()
    model.predict.return_value = [SimpleNamespace(boxes=[box])]
    detector = PersonDetector(model=model)
    result = detector.detect(frame)
    assert result[0].bbox == (0, 2, 10, 8)
    assert result[0].crop.shape == (6, 10, 3)
    assert model.predict.call_args.kwargs["classes"] == [0]
    model.predict.return_value = [SimpleNamespace(boxes=[])]
    packet = DetectionStage(detector, FramePreprocessor()).process(frame)
    assert packet.frame is frame and packet.detections == []
    assert model.predict.call_count == 2


def test_detector_transfers_the_complete_box_batch_before_iterating():
    frame = FrameData(0, 0.0, np.zeros((8, 10, 3), dtype=np.uint8))
    box = Mock()
    box.conf.item.return_value = 0.9
    box.cls.item.return_value = 0
    box.xyxy = [Mock()]
    box.xyxy[0].cpu().tolist.return_value = [1, 2, 4, 6]
    boxes = Mock()
    boxes.cpu.return_value = [box, box]
    model = Mock()
    model.predict.return_value = [SimpleNamespace(boxes=boxes)]
    detections = PersonDetector(model=model).detect(frame)
    boxes.cpu.assert_called_once_with()
    assert [det.bbox for det in detections] == [(1, 2, 4, 6), (1, 2, 4, 6)]
    assert not np.shares_memory(detections[0].crop, frame.image)


def test_runtime_info_uses_active_predictor_instead_of_cpu_checkpoint():
    checkpoint = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device="cpu")]))
    network = SimpleNamespace(
        parameters=lambda: iter([SimpleNamespace(device="cuda:0", dtype="torch.float32")])
    )
    model = SimpleNamespace(
        model=checkpoint, predictor=SimpleNamespace(model=SimpleNamespace(model=network))
    )
    detector = PersonDetector(model=model)
    detector._owns_model = True
    assert detector.runtime_info() == {
        "device": "cuda:0",
        "dtype": "torch.float32",
        "checkpoint_device": "cpu",
    }


def test_missing_weights(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError):
        PersonDetector(tmp_path / "missing.pt")


def test_video_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    assert writer.isOpened()
    for level in [0, 60, 120]:
        writer.write(np.full((24, 32, 3), level, dtype=np.uint8))
    writer.release()
    with VideoReader(path) as reader:
        frames = [reader.read() for _ in range(3)]
        assert [f.frame_id for f in frames] == [0, 1, 2]
        assert [f.timestamp for f in frames] == [0, 0.1, 0.2]
        assert reader.read() is None
        assert reader.read() is None
    reader.close()
    with pytest.raises(InvalidFrameError):
        VideoReader(tmp_path / "missing.mp4")


def test_decoder_success_flag_with_empty_image_is_an_error(tmp_path, monkeypatch):
    path = tmp_path / "source.avi"
    path.touch()
    capture = Mock()
    capture.isOpened.return_value = True
    capture.get.return_value = 30.0
    capture.read.return_value = (True, np.empty((0, 0, 3), dtype=np.uint8))
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)
    with VideoReader(path) as reader:
        with pytest.raises(InvalidFrameError, match="nonempty"):
            reader.read()
        assert reader.read() is None
    capture.release.assert_called_once()
