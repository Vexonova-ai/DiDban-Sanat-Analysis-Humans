"""Threaded video execution with progress, cancellation and session artifacts."""

import json
import math
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event, Lock
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile
from zlib import crc32

import numpy as np

from src.core.exceptions import PipelineError
from src.core.schemas import ConfirmedPerson, DetectionPacket, FrameData, TrackedPerson
from src.pipeline.configuration import RunOptions, resolve_device
from src.pipeline.preview import PreviewStore
from src.pipeline.profiling import RunProfiler
from src.pipeline.workers import sequential_frames, staged_frames

FASHION_REVISION = "584abc1e1d260e23c0fc627c5217a09b2b461046"
FASHION_MODEL = "mattmdjaga/segformer_b2_clothes"


@dataclass(frozen=True)
class ModelPaths:
    """Explicit local checkpoints; inference never downloads model weights."""

    detector: Path
    reid: Path
    reid_model: str = "osnet_x1_0"
    fashion_model: str = FASHION_MODEL
    fashion_revision: str = FASHION_REVISION


class VideoRunner:
    """Run each video with independent tracker, gallery, buffer and storage state."""

    def __init__(self, models: ModelPaths) -> None:
        self.models = models
        self._inference: tuple | None = None
        self._inference_key: tuple | None = None
        self._run_lock = Lock()

    def run(
        self,
        video: Path,
        root: Path,
        options: RunOptions,
        emit: Callable[[dict], None],
        cancel: Event,
        *,
        preview_store: PreviewStore | None = None,
        frame_sink: Callable[[np.ndarray, dict], float | None] | None = None,
        profiler: RunProfiler | None = None,
    ) -> dict:
        """Process ordered frames; a synchronous frame sink receives read-only annotated images."""
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("This inference runtime is already processing a video")
        try:
            if profiler is not None:
                profiler.begin()
            try:
                return self._run(
                    video,
                    root,
                    options,
                    emit,
                    cancel,
                    preview_store=preview_store,
                    frame_sink=frame_sink,
                    profiler=profiler,
                )
            finally:
                if profiler is not None:
                    profiler.finish()
        finally:
            self._run_lock.release()

    def _run(
        self,
        video: Path,
        root: Path,
        options: RunOptions,
        emit: Callable[[dict], None],
        cancel: Event,
        *,
        preview_store: PreviewStore | None,
        frame_sink: Callable[[np.ndarray, dict], float | None] | None,
        profiler: RunProfiler | None,
    ) -> dict:
        import cv2

        from src.buffer.person_buffer import PersonBuffer
        from src.buffer.quality_selector import QualitySelector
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
                if profiler is not None:
                    profiler.fail("source_probe")
                raise ValueError("Cannot decode this video or determine its frame rate")
        finally:
            probe.release()
        source_count = int(count) if math.isfinite(count) and count > 0 else None
        total = source_count
        if total is not None and options.max_frames is not None:
            total = min(total, options.max_frames)
        excluded = source_count - total if source_count is not None and total is not None else None
        cancelled_before_processing = {
            "state": "cancelled",
            "phase": "Stopped",
            "frames": 0,
            "decoded_frames": 0,
            "detected_frames": 0,
            "tracked_frames": 0,
            "abandoned_frames": 0,
            "skipped_frames": 0,
            "confirmed": 0,
            "people": 0,
            "results": [],
            "options": asdict(options),
            "total": total,
            "input_fps": fps,
            "source_reported_frames": source_count,
            "source_limit_excluded_frames": excluded,
            "termination_reason": "cancelled",
        }
        if cancel.is_set():
            return cancelled_before_processing
        device = resolve_device(options.device)
        tracking_mode = "ByteTrack + OSNet" if options.use_reid else "ByteTrack only"
        settings_status = {
            "device": device,
            "requested_device": options.device,
            "precision": "fp32",
            "tracking_mode": tracking_mode,
            "confirmation_frames": options.confirmation_frames,
            "fashion_enabled": options.fashion_enabled,
            "execution_mode": options.execution_mode,
        }
        cancelled_before_processing.update(settings_status)
        emit({"phase": "Loading models", "total": total, "input_fps": fps, **settings_status})
        # Cache inference only, keyed by effective settings, never per-video identity state.
        inference_key = (
            self.models,
            device,
            options.detector_confidence,
            options.detector_image_size,
            options.use_reid,
            options.fashion_enabled,
        )
        settings_status["model_cache_reused"] = (
            self._inference is not None and self._inference_key == inference_key
        )
        if self._inference is None or self._inference_key != inference_key:
            self._inference = None
            self._inference_key = None
            if cancel.is_set():
                return cancelled_before_processing
            detection = DetectionStage(
                PersonDetector(
                    self.models.detector,
                    conf=options.detector_confidence,
                    image_size=options.detector_image_size,
                    device=device,
                ),
                FramePreprocessor(),
            )
            if cancel.is_set():
                return cancelled_before_processing
            reid = None
            if options.use_reid:
                reid = ReIDModel(
                    ReIDConfig(
                        weights_path=str(self.models.reid),
                        model_name=self.models.reid_model,
                        device=device,
                    )
                )
            if cancel.is_set():
                return cancelled_before_processing
            fashion = None
            if options.fashion_enabled:
                fashion = FashionModel(
                    device=device,
                    model_id=self.models.fashion_model,
                    local_files_only=True,
                    revision=self.models.fashion_revision,
                    attributes=AttributeExtractor(colors=True),
                )
            self._inference = detection, reid, fashion
            self._inference_key = inference_key
        if cancel.is_set():
            return cancelled_before_processing
        detection, reid, fashion = self._inference
        tracking = TrackingStage(
            PersonTracker(ByteTrackConfig(frame_rate=fps)),
            reid,
            IdentityManager(
                IdentityConfig(
                    max_gap_frames=max(2, round(10 * fps)),
                    gallery_update_interval=options.reid_refresh_frames,
                )
            ),
            PersonBuffer(
                QualitySelector(options.min_crop_pixels, options.min_sharpness),
                required=options.confirmation_frames,
                ttl_seconds=options.buffer_ttl_seconds,
                max_pending=options.buffer_max_pending,
            ),
        )
        storage = DataStorage(root, MaskStorage(root, "records"))
        renderer = VideoRenderer()
        writer = None
        video_name = f"annotated.{options.video_format}"
        seen, results = set(), []
        confirmations = []
        tracked_observations = 0
        display_wait_seconds = 0.0
        displayed_frames = 0
        first_display = last_display = None
        if profiler is not None:
            profiler.begin_processing(device)
        frames, started = 0, perf_counter()
        decoded_frames, detected_frames, tracked_frames, confirmed_count = 0, 0, 0, 0
        preview_warning = None
        timings = {"detection": 0.0, "tracking": 0.0, "fashion_storage_render": 0.0}

        def detect_frames() -> Iterator[DetectionPacket]:
            nonlocal decoded_frames, detected_frames
            with VideoReader(video) as reader:
                while options.max_frames is None or decoded_frames < options.max_frames:
                    if cancel.is_set():
                        break
                    decode_started = perf_counter() if profiler is not None else 0.0
                    try:
                        frame = reader.read()
                    except BaseException:
                        if profiler is not None:
                            profiler.fail("decode")
                        raise
                    if frame is None:
                        break
                    if frame.frame_id != decoded_frames:
                        raise PipelineError("Video frames must be contiguous and ordered")
                    if profiler is not None:
                        profiler.decoded(frame.frame_id, decode_started)
                    decoded_frames += 1
                    if cancel.is_set():
                        break
                    step = perf_counter()
                    with (
                        profiler.measure("detection", inference=True) if profiler else nullcontext()
                    ):
                        packet = detection.process(frame)
                    timings["detection"] += perf_counter() - step
                    detected_frames += 1
                    yield packet
                    del packet, frame

        def track_frame(
            packet: DetectionPacket,
        ) -> tuple[FrameData, list[TrackedPerson], list[ConfirmedPerson]]:
            nonlocal tracked_frames
            if packet.frame.frame_id != tracked_frames:
                raise PipelineError("Detection packets must be contiguous and ordered")
            step = perf_counter()
            with (
                profiler.measure("tracking", inference=options.use_reid)
                if profiler
                else nullcontext()
            ):
                tracks, confirmed = tracking.process(packet)
            timings["tracking"] += perf_counter() - step
            tracked_frames += 1
            return packet.frame, tracks, confirmed

        threaded = options.execution_mode == "threaded"
        transport = (
            staged_frames(detect_frames, track_frame, cancel, options.queue_size, profiler=profiler)
            if threaded
            else sequential_frames(detect_frames, track_frame, cancel)
        )
        try:
            with transport as packets:
                for frame, tracks, confirmed in packets:
                    if frame.frame_id != frames:
                        raise PipelineError("Tracked frames must be contiguous and ordered")
                    step = perf_counter()
                    seen.update(track.person_id for track in tracks)
                    tracked_observations += len(tracks)
                    confirmed_count += len(confirmed)
                    confirmations.extend(
                        {"person_id": person.person_id, "frame_id": person.frame_id}
                        for person in confirmed
                    )
                    current_masks = []
                    for person in confirmed:
                        if fashion is None:
                            break
                        with (
                            profiler.measure("fashion", inference=True)
                            if profiler
                            else nullcontext()
                        ):
                            parsed = fashion.predict(person)
                        with profiler.measure("storage") if profiler else nullcontext():
                            storage.save(parsed)
                            overlay = person.image.copy()
                            mask_colors = {}
                            for label, mask in parsed.masks.items():
                                seed = crc32(label.encode("utf-8"))
                                color = tuple(
                                    60 + ((seed >> shift) & 255) % 160 for shift in (0, 8, 16)
                                )
                                mask_colors[label] = list(reversed(color))
                                overlay[mask] = (
                                    overlay[mask] * 0.6 + np.asarray(color) * 0.4
                                ).astype(np.uint8)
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
                    with profiler.measure("render") if profiler else nullcontext():
                        image = renderer.render(frame, tracks, current_masks)
                        if options.output_width and image.shape[1] > options.output_width:
                            height = max(
                                2, round(image.shape[0] * options.output_width / image.shape[1])
                            )
                            height -= height % 2
                            image = cv2.resize(image, (options.output_width, height))
                    if options.export_video:
                        with profiler.measure("encode") if profiler else nullcontext():
                            if writer is None:
                                codec = "VP80" if options.video_format == "webm" else "MJPG"
                                writer = cv2.VideoWriter(
                                    str(root / video_name),
                                    cv2.VideoWriter_fourcc(*codec),
                                    fps,
                                    (image.shape[1], image.shape[0]),
                                )
                                if not writer.isOpened():
                                    raise RuntimeError(
                                        f"Cannot encode {options.video_format.upper()} video at "
                                        f"{root / video_name}; check the output path or choose "
                                        "another format"
                                    )
                            writer.write(image)
                    timings["fashion_storage_render"] += perf_counter() - step
                    frames += 1
                    if frame_sink is not None and not cancel.is_set():
                        display_started = perf_counter()
                        elapsed = display_started - started
                        with profiler.measure("display_wait") if profiler else nullcontext():
                            presented_at = frame_sink(
                                image,
                                {
                                    "frames": frames,
                                    "total": total,
                                    "input_fps": fps,
                                    "processing_fps": frames / elapsed if elapsed else 0,
                                    "device": device,
                                    "people": len(seen),
                                },
                            )
                        if isinstance(presented_at, float) and math.isfinite(presented_at):
                            displayed_frames += 1
                            if first_display is None:
                                first_display = presented_at
                            last_display = presented_at
                        display_wait_seconds += perf_counter() - display_started
                    if frames == 1 or frames % 5 == 0 or confirmed:
                        with profiler.measure("preview") if profiler else nullcontext():
                            if preview_store.publish(frame.frame_id, image):
                                preview_warning = None
                            else:
                                preview_warning = (
                                    "Live preview encoding failed; analysis is continuing."
                                )
                        elapsed = perf_counter() - started
                        with profiler.measure("progress") if profiler else nullcontext():
                            emit(
                                {
                                    "phase": "Analyzing video",
                                    "frames": frames,
                                    "total": total,
                                    "people": len(seen),
                                    "confirmed": confirmed_count,
                                    "results": list(results),
                                    "elapsed": elapsed,
                                    "processing_fps": frames / elapsed,
                                    "preview_warning": preview_warning,
                                }
                            )
                    if profiler is not None:
                        profiler.completed(frame.frame_id)
            if frames == 0 and not cancel.is_set():
                if profiler is not None:
                    profiler.fail("decode")
                raise ValueError("The video contains no decodable frames")
            if profiler is not None:
                profiler.end_processing()
        except BaseException:
            # A failed inference may leave a cached native model in an unusable state.
            self._inference = None
            self._inference_key = None
            raise
        finally:
            try:
                if writer is not None:
                    writer.release()
            finally:
                tracking.reset()
        elapsed = perf_counter() - started
        latest = preview_store.snapshot()
        if cancel.is_set():
            termination = "cancelled"
        elif options.max_frames is not None and decoded_frames >= options.max_frames:
            termination = "frame_limit"
        elif source_count is not None and decoded_frames < source_count:
            termination = "decoder_ended_before_reported_count"
        else:
            termination = "decoder_end"
        display_fps = None
        if displayed_frames > 1 and last_display > first_display:
            display_fps = (displayed_frames - 1) / (last_display - first_display)
        report = {
            "state": "cancelled" if cancel.is_set() else "completed",
            "execution": (
                "Three stages: detection, tracking, fashion/storage" if threaded else "Sequential"
            ),
            "queue_capacity": options.queue_size if threaded else 0,
            "stage_seconds": timings,
            "output_width_limit": options.output_width,
            "phase": "Stopped" if cancel.is_set() else "Analysis complete",
            "frames": frames,
            "decoded_frames": decoded_frames,
            "detected_frames": detected_frames,
            "tracked_frames": tracked_frames,
            "abandoned_frames": decoded_frames - frames,
            "skipped_frames": 0,
            "source_reported_frames": source_count,
            "source_limit_excluded_frames": excluded,
            "termination_reason": termination,
            "total": total,
            "people": len(seen),
            "tracked_observations": tracked_observations,
            "confirmed": confirmed_count,
            "confirmations": confirmations,
            "results": results,
            "input_fps": fps,
            "elapsed": elapsed,
            "elapsed_seconds": elapsed,
            "display_wait_seconds": display_wait_seconds,
            "displayed_frames": displayed_frames,
            "display_fps": display_fps,
            "output_playback_fps": fps if options.export_video and frames else None,
            "processing_fps": frames / elapsed if elapsed else 0,
            "video": video_name if options.export_video and frames else None,
            "preview_frame": latest.frame_id if latest is not None else None,
            "preview_warning": preview_warning,
            "limitations": "Anonymous IDs and heuristic colors; accuracy needs labeled video.",
            "options": asdict(options),
            **settings_status,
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
