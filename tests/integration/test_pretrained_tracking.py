"""Opt-in local pretrained integration on synthetic and bundled sample inputs."""

import importlib.util
import json
import os
from pathlib import Path
from threading import Event
from zipfile import ZipFile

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


@pytest.mark.skipif(
    not os.environ.get("RUN_PRETRAINED_INTEGRATION")
    or not os.environ.get("YOLO_WEIGHTS_PATH")
    or not os.environ.get("REID_WEIGHTS_PATH"),
    reason="requires opt-in and local YOLO/OSNet checkpoints plus cached SegFormer",
)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_real_pretrained_sample_video(tmp_path, device):
    """Exercise all three pretrained stages and retained artifacts without private video."""
    import cv2
    import torch

    from src.pipeline.video_runner import ModelPaths, RunOptions, VideoRunner

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA runtime is unavailable")
    spec = importlib.util.find_spec("ultralytics")
    if spec is None or spec.origin is None:
        pytest.skip("Ultralytics package is unavailable")
    asset = Path(spec.origin).parent / "assets" / "bus.jpg"
    if not asset.is_file():
        pytest.skip("Bundled Ultralytics sample image is unavailable")
    image = cv2.imread(str(asset))
    assert image is not None
    width = 640
    height = round(image.shape[0] * width / image.shape[1] / 2) * 2
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    source = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 25, (width, height))
    try:
        assert writer.isOpened()
        for frame_id in range(24):
            transform = np.float32([[1, 0, frame_id % 4], [0, 1, frame_id % 3]])
            writer.write(
                cv2.warpAffine(image, transform, (width, height), borderMode=cv2.BORDER_REPLICATE)
            )
    finally:
        writer.release()

    output = tmp_path / "session"
    runner = VideoRunner(
        ModelPaths(Path(os.environ["YOLO_WEIGHTS_PATH"]), Path(os.environ["REID_WEIGHTS_PATH"]))
    )
    report = runner.run(
        source,
        output,
        RunOptions(
            device=device,
            max_frames=24,
            output_width=640,
            video_format="avi" if device == "cpu" else "webm",
            execution_mode="sequential" if device == "cpu" else "threaded",
        ),
        lambda _: None,
        Event(),
    )
    assert report["state"] == "completed" and report["device"] == device
    assert report["frames"] == report["decoded_frames"] == report["tracked_frames"] == 24
    assert report["confirmed"] == len(report["results"]) >= 1
    assert report["aggregates"]["analyzed_people"] == report["confirmed"]
    persons = json.loads((output / "persons.json").read_text(encoding="utf-8"))
    assert persons["session_id"] == report["session_id"]
    assert persons["aggregates"] == report["aggregates"]
    for record in report["results"]:
        assert record["confirmed_frames"] == 15
        assert 0 <= record["frame_id"] <= record["confirmation_frame_id"] < 24
        assert record["timestamp"] == pytest.approx(record["frame_id"] / 25)
        crop = cv2.imread(str(output / record["source_image"]))
        assert crop.shape[:2] == (record["crop_height"], record["crop_width"])
        for category in record["categories"]:
            mask = cv2.imread(str(output / category["mask_path"]), cv2.IMREAD_GRAYSCALE)
            assert mask.shape == crop.shape[:2]
            assert np.count_nonzero(mask) == category["pixels"]
            assert category["coverage"] == pytest.approx(category["pixels"] / mask.size)
    capture = cv2.VideoCapture(str(output / report["video"]))
    try:
        assert capture.isOpened() and capture.get(cv2.CAP_PROP_FPS) == pytest.approx(25)
        frames = 0
        while capture.read()[0]:
            frames += 1
        assert frames == report["frames"]
    finally:
        capture.release()
    with ZipFile(output / "results.zip") as archive:
        assert archive.testzip() is None
        assert archive.read("persons.json") == (output / "persons.json").read_bytes()
        assert source.name not in archive.namelist()
