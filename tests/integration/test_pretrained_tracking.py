"""Opt-in real OSNet and cached SegFormer integration on a synthetic crop."""

import json
import os

import numpy as np
import pytest


@pytest.mark.skipif(
    not os.environ.get("RUN_PRETRAINED_INTEGRATION"),
    reason="requires local ReID weights and cached SegFormer; opt in explicitly",
)
def test_real_appearance_confirmation_and_fashion(tmp_path):
    from src.buffer.person_buffer import PersonBuffer
    from src.core.schemas import Detection, DetectionPacket, FrameData
    from src.fashion.fashion_model import FashionModel
    from src.storage.mask_storage import MaskStorage
    from src.storage.repository import DataStorage
    from src.tracking.identity_manager import IdentityManager
    from src.tracking.person_tracker import PersonTracker
    from src.tracking.reid_model import ReIDConfig, ReIDModel
    from src.tracking.stage import TrackingStage

    reid = ReIDModel(ReIDConfig(weights_path=os.environ["REID_WEIGHTS_PATH"], device="cpu"))
    stage = TrackingStage(PersonTracker(), reid, IdentityManager(), PersonBuffer())
    image = np.random.default_rng(42).integers(0, 256, (64, 32, 3), dtype=np.uint8)
    crop = image[4:60, 4:28].copy()
    confirmations = []
    for frame_id in range(25):
        packet = DetectionPacket(
            FrameData(frame_id, frame_id / 30, image),
            [Detection((4, 4, 28, 60), 0.9, crop)],
        )
        _, confirmed = stage.process(packet)
        confirmations.extend(confirmed)
    assert len(confirmations) == 1
    person = confirmations[0]
    result = FashionModel(
        device="cpu",
        local_files_only=True,
        revision="584abc1e1d260e23c0fc627c5217a09b2b461046",
    ).predict(person)
    assert result.person_id == person.person_id and result.frame_id == person.frame_id
    assert all(
        mask.shape == crop.shape[:2] and mask.dtype == bool for mask in result.masks.values()
    )
    storage = DataStorage(tmp_path, MaskStorage(tmp_path))
    storage.save(result)
    assert json.loads(storage.path.read_text())["frame_id"] == person.frame_id
    stage.reset()
