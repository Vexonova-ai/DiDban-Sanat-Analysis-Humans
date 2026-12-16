"""Synthetic codec-to-storage integration; model fakes do not measure accuracy."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

from src.buffer.person_buffer import PersonBuffer
from src.buffer.quality_selector import QualitySelector
from src.detection.person_detector import PersonDetector
from src.detection.preprocessor import FramePreprocessor
from src.detection.stage import DetectionStage
from src.detection.video_reader import VideoReader
from src.fashion.fashion_model import FashionModel
from src.storage.mask_storage import MaskStorage
from src.storage.renderer import VideoRenderer
from src.storage.repository import DataStorage
from src.tracking.identity_manager import IdentityManager
from src.tracking.person_tracker import ByteTrackConfig, PersonTracker
from src.tracking.stage import TrackingStage
from tests.unit.fashion.test_fashion_model import FakeModel, FakeProcessor, install_fake_torch


class SyntheticAppearance:
    """Fixed embedding for the single synthetic object in this fixture."""

    def extract(self, image: np.ndarray) -> np.ndarray:
        return np.array([1.0, 0.0], dtype=np.float32)


def test_decoded_frames_to_confirmation_fashion_storage_and_renderer(tmp_path, monkeypatch):
    path = tmp_path / "input.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (32, 32))
    assert writer.isOpened()
    for _ in range(30):
        writer.write(np.full((32, 32, 3), 100, dtype=np.uint8))
    writer.release()
    box = Mock()
    box.conf.item.return_value, box.cls.item.return_value = 0.9, 0
    box.xyxy = [Mock()]
    box.xyxy[0].cpu().tolist.return_value = [10, 10, 14, 14]
    model = Mock()
    model.predict.return_value = [SimpleNamespace(boxes=[box])]
    detection = DetectionStage(PersonDetector(model=model), FramePreprocessor())
    stage = TrackingStage(
        PersonTracker(ByteTrackConfig(minimum_consecutive_frames=2)),
        SyntheticAppearance(),
        IdentityManager(),
        PersonBuffer(QualitySelector(min_pixels=1)),
    )
    install_fake_torch(monkeypatch)
    logits = np.zeros((1, 3, 4, 4), dtype=np.float32)
    logits[:, 1] = 5
    fashion = FashionModel(model=FakeModel(logits), processor=FakeProcessor(), device="cpu")
    storage = DataStorage(tmp_path / "results", MaskStorage(tmp_path / "results"))
    confirmations = []
    with VideoReader(path) as reader:
        while (frame := reader.read()) is not None:
            tracks, confirmed = stage.process(detection.process(frame))
            rendered = VideoRenderer().render(frame, tracks)
            assert rendered.shape == frame.image.shape
            for person in confirmed:
                result = fashion.predict(person)
                storage.save(result)
                confirmations.append(person)
    assert len(confirmations) == 1 and confirmations[0].confirmed_frames == 15
    record = json.loads(storage.path.read_text())
    assert record["frame_id"] == confirmations[0].frame_id
    assert record["person_id"] == confirmations[0].person_id
    assert record["paths"]
    assert model.predict.call_count == 30
    stage.reset()
    assert stage.identities.last_decision is None and not stage.buffer._sent
