"""Sequential video execution with progress, cancellation and session artifacts."""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

FASHION_REVISION = "584abc1e1d260e23c0fc627c5217a09b2b461046"
FASHION_MODEL = "mattmdjaga/segformer_b2_clothes"


@dataclass(frozen=True)
class ModelPaths:
    """Explicit local checkpoints; inference never downloads model weights."""

    detector: Path
    reid: Path
    reid_model: str = "osnet_x1_0"


@dataclass(frozen=True)
class RunOptions:
    """Validated per-run settings."""

    max_frames: int = 300
    device: str = "auto"

    def __post_init__(self) -> None:
        if type(self.max_frames) is not int or not 1 <= self.max_frames <= 20000:
            raise ValueError("Frame limit must be between 1 and 20,000")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("Choose Auto, CPU or CUDA")


class VideoRunner:
    """Run each video with independent tracker, gallery, buffer and storage state."""

    def __init__(self, models: ModelPaths) -> None:
        self.models = models

    def run(
        self,
        video: Path,
        root: Path,
        options: RunOptions,
        emit: Callable[[dict], None],
        cancel: Event,
    ) -> dict:
        """Process ordered frames; emit snapshots and always release native resources."""
        import cv2

        from src.buffer.person_buffer import PersonBuffer
        from src.detection.person_detector import PersonDetector
        from src.detection.preprocessor import FramePreprocessor
        from src.detection.stage import DetectionStage
        from src.detection.video_reader import VideoReader
        from src.fashion.attribute_extractor import AttributeExtractor
        from src.fashion.fashion_model import FashionModel
        from src.storage.mask_storage import MaskStorage
        from src.storage.renderer import VideoRenderer
        from src.storage.repository import DataStorage
        from src.tracking.identity_manager import IdentityConfig, IdentityManager
        from src.tracking.person_tracker import ByteTrackConfig, PersonTracker
        from src.tracking.reid_model import ReIDConfig, ReIDModel
        from src.tracking.stage import TrackingStage

        root.mkdir(parents=True, exist_ok=True)
        probe = cv2.VideoCapture(str(video))
        try:
            fps, count = probe.get(cv2.CAP_PROP_FPS), probe.get(cv2.CAP_PROP_FRAME_COUNT)
            if not probe.isOpened() or not math.isfinite(fps) or fps <= 0:
                raise ValueError("Cannot decode this video or determine its frame rate")
        finally:
            probe.release()
        total = min(int(count), options.max_frames) if math.isfinite(count) and count > 0 else None
        emit({"phase": "Loading models", "total": total, "input_fps": fps})
        if cancel.is_set():
            return {"state": "cancelled", "frames": 0, "results": []}
        detection = DetectionStage(
            PersonDetector(self.models.detector, device=options.device), FramePreprocessor()
        )
        tracking = TrackingStage(
            PersonTracker(ByteTrackConfig(frame_rate=fps)),
            ReIDModel(
                ReIDConfig(
                    weights_path=str(self.models.reid),
                    model_name=self.models.reid_model,
                    device=options.device,
                )
            ),
            IdentityManager(IdentityConfig(max_gap_frames=max(2, round(10 * fps)))),
            PersonBuffer(),
        )
        fashion = FashionModel(
            device=options.device,
            local_files_only=True,
            revision=FASHION_REVISION,
            attributes=AttributeExtractor(colors=True),
        )
        storage = DataStorage(root, MaskStorage(root, "records"))
        renderer = VideoRenderer()
        writer = None
        seen, results = set(), []
        frames, started = 0, perf_counter()
        try:
            with VideoReader(video) as reader:
                while frames < options.max_frames and not cancel.is_set():
                    frame = reader.read()
                    if frame is None:
                        break
                    tracks, confirmed = tracking.process(detection.process(frame))
                    seen.update(track.person_id for track in tracks)
                    current_masks = []
                    for person in confirmed:
                        parsed = fashion.predict(person)
                        storage.save(parsed)
                        overlay = person.image.copy()
                        for index, mask in enumerate(parsed.masks.values()):
                            color = ((43 + index * 67) % 256, (190 + index * 31) % 256, 150)
                            overlay[mask] = (overlay[mask] * 0.6 + np.asarray(color) * 0.4).astype(
                                np.uint8
                            )
                        image_name = f"person-{person.person_id}.jpg"
                        if not cv2.imwrite(str(root / image_name), overlay):
                            raise OSError("Cannot save a result preview")
                        results.append(
                            {
                                "person_id": person.person_id,
                                "frame_id": person.frame_id,
                                "timestamp": person.timestamp,
                                "image": image_name,
                                "attributes": parsed.attributes,
                                "labels": list(parsed.masks),
                            }
                        )
                        if person.frame_id == frame.frame_id:
                            current_masks.append(parsed)
                    image = renderer.render(frame, tracks, current_masks)
                    if writer is None:
                        writer = cv2.VideoWriter(
                            str(root / "annotated.webm"),
                            cv2.VideoWriter_fourcc(*"VP80"),
                            fps,
                            (image.shape[1], image.shape[0]),
                        )
                        if not writer.isOpened():
                            raise RuntimeError("The local OpenCV build cannot encode WebM video")
                    writer.write(image)
                    frames += 1
                    if frames == 1 or frames % 5 == 0 or confirmed:
                        preview = root / "preview-next.jpg"
                        scale = min(1.0, 960 / image.shape[1])
                        preview_image = cv2.resize(image, None, fx=scale, fy=scale)
                        if not cv2.imwrite(str(preview), preview_image):
                            raise OSError("Cannot save the live preview")
                        preview.replace(root / "preview.jpg")
                        elapsed = perf_counter() - started
                        emit(
                            {
                                "phase": "Analyzing video",
                                "frames": frames,
                                "people": len(seen),
                                "results": list(results),
                                "elapsed": elapsed,
                                "processing_fps": frames / elapsed,
                                "preview": "preview.jpg",
                            }
                        )
            if frames == 0 and not cancel.is_set():
                raise ValueError("The video contains no decodable frames")
        finally:
            if writer is not None:
                writer.release()
            tracking.reset()
        elapsed = perf_counter() - started
        report = {
            "state": "cancelled" if cancel.is_set() else "completed",
            "phase": "Stopped" if cancel.is_set() else "Analysis complete",
            "frames": frames,
            "total": total,
            "people": len(seen),
            "results": results,
            "input_fps": fps,
            "elapsed": elapsed,
            "processing_fps": frames / elapsed if elapsed else 0,
            "video": "annotated.webm" if frames else None,
            "limitations": "Anonymous IDs and heuristic colors; accuracy needs labeled video.",
        }
        (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        with ZipFile(root / "results.zip", "w", ZIP_DEFLATED) as archive:
            for path in root.rglob("*"):
                if path.is_file() and path.name not in {"results.zip", "preview-next.jpg"}:
                    archive.write(path, path.relative_to(root))
        report["download"] = "results.zip"
        return report
