"""Threaded video execution with progress, cancellation and session artifacts."""

import json
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile
from zlib import crc32

import numpy as np

from src.core.schemas import ConfirmedPerson, DetectionPacket, FrameData, TrackedPerson
from src.pipeline.preview import PreviewStore
from src.pipeline.workers import staged_frames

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
    output_width: int = 1280

    def __post_init__(self) -> None:
        if type(self.max_frames) is not int or not 1 <= self.max_frames <= 20000:
            raise ValueError("Frame limit must be between 1 and 20,000")
        if type(self.output_width) is not int or self.output_width not in {0, 640, 1280, 1920}:
            raise ValueError("Output width must be 0, 640, 1280 or 1920")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("Choose Auto, CPU or CUDA")


class VideoRunner:
    """Run each video with independent tracker, gallery, buffer and storage state."""

    def __init__(self, models: ModelPaths) -> None:
        self.models = models
        self._inference: tuple | None = None
        self._device: str | None = None

    def run(
        self,
        video: Path,
        root: Path,
        options: RunOptions,
        emit: Callable[[dict], None],
        cancel: Event,
        *,
        preview_store: PreviewStore | None = None,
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
        if preview_store is None:
            preview_store = PreviewStore()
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
        # JobManager serializes runs. Cache inference only, never per-video identity state.
        if self._inference is None or self._device != options.device:
            self._inference = None
            detection = DetectionStage(
                PersonDetector(self.models.detector, device=options.device), FramePreprocessor()
            )
            reid = ReIDModel(
                ReIDConfig(
                    weights_path=str(self.models.reid),
                    model_name=self.models.reid_model,
                    device=options.device,
                )
            )
            fashion = FashionModel(
                device=options.device,
                local_files_only=True,
                revision=FASHION_REVISION,
                attributes=AttributeExtractor(colors=True),
            )
            self._inference = detection, reid, fashion
            self._device = options.device
        detection, reid, fashion = self._inference
        tracking = TrackingStage(
            PersonTracker(ByteTrackConfig(frame_rate=fps)),
            reid,
            IdentityManager(IdentityConfig(max_gap_frames=max(2, round(10 * fps)))),
            PersonBuffer(),
        )
        storage = DataStorage(root, MaskStorage(root, "records"))
        renderer = VideoRenderer()
        writer = None
        seen, results = set(), []
        frames, started = 0, perf_counter()
        preview_warning = None
        timings = {"detection": 0.0, "tracking": 0.0, "fashion_storage_render": 0.0}

        def detect_frames() -> Iterator[DetectionPacket]:
            with VideoReader(video) as reader:
                for _ in range(options.max_frames):
                    if cancel.is_set():
                        break
                    frame = reader.read()
                    if frame is None:
                        break
                    step = perf_counter()
                    packet = detection.process(frame)
                    timings["detection"] += perf_counter() - step
                    yield packet

        def track_frame(
            packet: DetectionPacket,
        ) -> tuple[FrameData, list[TrackedPerson], list[ConfirmedPerson]]:
            step = perf_counter()
            tracks, confirmed = tracking.process(packet)
            timings["tracking"] += perf_counter() - step
            return packet.frame, tracks, confirmed

        try:
            with staged_frames(detect_frames, track_frame, cancel) as packets:
                for frame, tracks, confirmed in packets:
                    step = perf_counter()
                    seen.update(track.person_id for track in tracks)
                    current_masks = []
                    for person in confirmed:
                        parsed = fashion.predict(person)
                        storage.save(parsed)
                        overlay = person.image.copy()
                        mask_colors = {}
                        for label, mask in parsed.masks.items():
                            seed = crc32(label.encode("utf-8"))
                            color = tuple(
                                60 + ((seed >> shift) & 255) % 160 for shift in (0, 8, 16)
                            )
                            mask_colors[label] = list(reversed(color))
                            overlay[mask] = (overlay[mask] * 0.6 + np.asarray(color) * 0.4).astype(
                                np.uint8
                            )
                        source_name = f"person-{person.person_id}-source.jpg"
                        if not cv2.imwrite(str(root / source_name), person.image):
                            raise OSError("Cannot save the selected source crop")
                        image_name = f"person-{person.person_id}.jpg"
                        if not cv2.imwrite(str(root / image_name), overlay):
                            raise OSError("Cannot save a result preview")
                        results.append(
                            {
                                "person_id": person.person_id,
                                "frame_id": person.frame_id,
                                "timestamp": person.timestamp,
                                "image": image_name,
                                "source_image": source_name,
                                "mask_colors": mask_colors,
                                "attributes": parsed.attributes,
                                "labels": list(parsed.masks),
                            }
                        )
                        if person.frame_id == frame.frame_id:
                            current_masks.append(parsed)
                    image = renderer.render(frame, tracks, current_masks)
                    if options.output_width and image.shape[1] > options.output_width:
                        height = max(
                            2, round(image.shape[0] * options.output_width / image.shape[1])
                        )
                        height -= height % 2
                        image = cv2.resize(image, (options.output_width, height))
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
                    timings["fashion_storage_render"] += perf_counter() - step
                    frames += 1
                    if frames == 1 or frames % 5 == 0 or confirmed:
                        if preview_store.publish(frame.frame_id, image):
                            preview_warning = None
                        else:
                            preview_warning = (
                                "Live preview encoding failed; analysis is continuing."
                            )
                        elapsed = perf_counter() - started
                        emit(
                            {
                                "phase": "Analyzing video",
                                "frames": frames,
                                "people": len(seen),
                                "results": list(results),
                                "elapsed": elapsed,
                                "processing_fps": frames / elapsed,
                                "preview_warning": preview_warning,
                            }
                        )
            if frames == 0 and not cancel.is_set():
                raise ValueError("The video contains no decodable frames")
        finally:
            if writer is not None:
                writer.release()
            tracking.reset()
        elapsed = perf_counter() - started
        latest = preview_store.snapshot()
        report = {
            "state": "cancelled" if cancel.is_set() else "completed",
            "execution": "Three stages: detection, tracking, fashion/storage",
            "queue_capacity": 8,
            "stage_seconds": timings,
            "output_width_limit": options.output_width,
            "phase": "Stopped" if cancel.is_set() else "Analysis complete",
            "frames": frames,
            "total": total,
            "people": len(seen),
            "results": results,
            "input_fps": fps,
            "elapsed": elapsed,
            "processing_fps": frames / elapsed if elapsed else 0,
            "video": "annotated.webm" if frames else None,
            "preview_frame": latest.frame_id if latest is not None else None,
            "preview_warning": preview_warning,
            "limitations": "Anonymous IDs and heuristic colors; accuracy needs labeled video.",
        }
        (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        with ZipFile(root / "results.zip", "w", ZIP_DEFLATED) as archive:
            for path in root.rglob("*"):
                if path.is_file() and path.name != "results.zip":
                    archive.write(path, path.relative_to(root))
            if latest is not None:
                archive.writestr("preview.jpg", latest.jpeg)
        report["download"] = "results.zip"
        return report
