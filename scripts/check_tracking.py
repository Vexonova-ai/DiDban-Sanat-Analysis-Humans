"""Run an authorized local video through the sequential module integration."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import cv2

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
from src.tracking.identity_manager import IdentityConfig, IdentityManager
from src.tracking.person_tracker import ByteTrackConfig, PersonTracker
from src.tracking.reid_model import ReIDConfig, ReIDModel
from src.tracking.stage import TrackingStage


def main() -> None:
    """Write annotated tracks, confirmed fashion records and a runtime report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--detector-weights", type=Path, required=True)
    parser.add_argument("--reid-weights", type=Path, required=True)
    parser.add_argument("--reid-model", default="osnet_x1_0")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--fashion-model", default=FashionModel.MODEL_ID)
    parser.add_argument("--fashion-revision", default="584abc1e1d260e23c0fc627c5217a09b2b461046")
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--buffer-ttl", type=float, default=30)
    parser.add_argument("--min-sharpness", type=float, default=0)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.max_frames < 1:
        parser.error("--max-frames must be positive")
    for path in (args.video, args.detector_weights, args.reid_weights):
        if not path.is_file():
            parser.error(f"Required local file is missing: {path.name}")
    capture = cv2.VideoCapture(str(args.video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()
    if not math.isfinite(fps) or fps <= 0:
        parser.error("A valid constant video frame rate is required")
    detection = DetectionStage(
        PersonDetector(args.detector_weights, device=args.device), FramePreprocessor()
    )
    tracking = TrackingStage(
        PersonTracker(ByteTrackConfig(frame_rate=fps)),
        ReIDModel(
            ReIDConfig(
                model_name=args.reid_model, weights_path=str(args.reid_weights), device=args.device
            )
        ),
        IdentityManager(IdentityConfig(max_gap_frames=max(2, round(10 * fps)))),
        PersonBuffer(
            QualitySelector(min_sharpness=args.min_sharpness), ttl_seconds=args.buffer_ttl
        ),
    )
    fashion = FashionModel(
        device=args.device,
        model_id=args.fashion_model,
        revision=args.fashion_revision,
        local_files_only=True,
    )
    root = args.output / f"tracking-check-{uuid4().hex}"
    storage = DataStorage(root, MaskStorage(root))
    renderer = VideoRenderer()
    writer = None
    frames, observations, confirmations = 0, 0, []
    started = perf_counter()
    try:
        with VideoReader(args.video) as reader:
            while frames < args.max_frames and (frame := reader.read()) is not None:
                tracks, confirmed = tracking.process(detection.process(frame))
                current_masks = []
                for person in confirmed:
                    result = fashion.predict(person)
                    storage.save(result)
                    confirmations.append(
                        {"person_id": person.person_id, "frame_id": person.frame_id}
                    )
                    if person.frame_id == frame.frame_id:
                        current_masks.append(result)
                image = renderer.render(frame, tracks, current_masks)
                if writer is None:
                    writer = cv2.VideoWriter(
                        str(root / "annotated.avi"),
                        cv2.VideoWriter_fourcc(*"MJPG"),
                        fps,
                        (image.shape[1], image.shape[0]),
                    )
                    if not writer.isOpened():
                        raise RuntimeError("Cannot open the annotated video writer")
                writer.write(image)
                frames += 1
                observations += len(tracks)
    finally:
        if writer is not None:
            writer.release()
        tracking.reset()
    elapsed = perf_counter() - started
    report = {
        "frames": frames,
        "tracked_observations": observations,
        "confirmations": confirmations,
        "input_fps": fps,
        "elapsed_seconds": elapsed,
        "processing_fps": frames / elapsed if elapsed else 0,
        "limitations": "Runtime check only; identity and parsing accuracy need labeled video.",
    }
    (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(root)


if __name__ == "__main__":
    main()
