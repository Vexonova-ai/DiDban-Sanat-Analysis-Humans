"""Threaded video execution with progress, cancellation and session artifacts."""

import json
import math
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event, Lock
from time import perf_counter
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from src.core.exceptions import PipelineError
from src.core.schemas import (
    ConfirmedPerson,
    DetectionPacket,
    FashionResult,
    FrameData,
    TrackedPerson,
)
from src.detection.live_video_reader import LiveSource, LiveVideoReader
from src.pipeline.configuration import RunOptions, resolve_device
from src.pipeline.preview import PreviewStore
from src.pipeline.profiling import RunProfiler
from src.pipeline.workers import sequential_frames, staged_frames

FASHION_REVISION = "584abc1e1d260e23c0fc627c5217a09b2b461046"
FASHION_MODEL = "mattmdjaga/segformer_b2_clothes"


def failure_termination_reason(profiler: RunProfiler | None) -> str:
    """Classify exceptions consistently for CLI, benchmark and dashboard callers."""
    stage = profiler.failure_stage if profiler is not None else None
    return {"source_probe": "source_probe_failed", "decode": "decoder_failure"}.get(
        stage, "processing_failure"
    )


@dataclass(frozen=True)
class ModelPaths:
    """Explicit local checkpoints; inference never downloads model weights."""

    detector: Path
    reid: Path
    reid_model: str = "osnet_x1_0"
    fashion_model: str = FASHION_MODEL
    fashion_revision: str = FASHION_REVISION


def _cuda_startup_failure(error: BaseException) -> bool:
    """Recognize CUDA runtime failures without swallowing model or checkpoint errors."""
    errors = (
        "cuda out of memory",
        "no kernel image is available",
        "invalid device function",
        "cublas_status_alloc_failed",
        "cudnn_status_alloc_failed",
        "cuda driver version is insufficient",
        "cuda error: initialization error",
        "cuda-capable device(s) is/are busy",
    )
    current: BaseException | None = error
    while current is not None:
        if any(message in str(current).lower() for message in errors):
            return True
        current = current.__cause__
    return False


class VideoRunner:
    """Run each video with independent tracker, gallery, buffer and storage state."""

    def __init__(self, models: ModelPaths) -> None:
        self.models = models
        self._inference: tuple | None = None
        self._inference_key: tuple | None = None
        self._inference_warmed = False
        self._run_lock = Lock()

    def run(
        self,
        video: Path | LiveSource,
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
        live = None
        try:
            if preview_store is None:
                if options.save_preview:
                    preview_store = PreviewStore(demand_driven=True)
            else:
                preview_store.clear()
            if preview_store is not None:
                preview_store.configure(options.preview_max_side)
            if profiler is not None:
                profiler.begin()
            try:
                if isinstance(video, LiveSource):
                    live = LiveVideoReader(
                        video,
                        cancel,
                        emit,
                        open_timeout=options.live_open_timeout,
                        read_timeout=options.live_read_timeout,
                        reconnect_attempts=options.live_reconnect_attempts,
                        fallback_fps=options.live_fallback_fps,
                    )
                result = self._run(
                    live if live is not None else video,
                    root,
                    options,
                    emit,
                    cancel,
                    preview_store=preview_store,
                    frame_sink=frame_sink,
                    profiler=profiler,
                )
            finally:
                try:
                    if live is not None:
                        live.close()
                finally:
                    if profiler is not None:
                        profiler.finish()
            if live is not None:
                result.update(live.status())
            return result
        finally:
            try:
                if preview_store is not None and not options.save_preview:
                    preview_store.clear()
            finally:
                self._run_lock.release()

    def _run(
        self,
        video: Path | LiveVideoReader,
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
        from src.storage.session_results import SessionResults
        from src.storage.video_encoder import VideoEncoder
        from src.tracking.identity_manager import IdentityConfig, IdentityManager
        from src.tracking.person_tracker import ByteTrackConfig, PersonTracker
        from src.tracking.reid_model import ReIDConfig, ReIDModel
        from src.tracking.stage import TrackingStage

        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise FileExistsError("Session output directory must be empty")
        live = video if isinstance(video, LiveVideoReader) else None
        if live is not None:
            opened = live.open()
            fps, source_count, source_size = live.fps, None, (0, 0)
        else:
            probe = cv2.VideoCapture(str(video))
            try:
                fps, count = probe.get(cv2.CAP_PROP_FPS), probe.get(cv2.CAP_PROP_FRAME_COUNT)
                source_size = (
                    probe.get(cv2.CAP_PROP_FRAME_WIDTH),
                    probe.get(cv2.CAP_PROP_FRAME_HEIGHT),
                )
                if not probe.isOpened() or not math.isfinite(fps) or fps <= 0:
                    if profiler is not None:
                        profiler.fail("source_probe")
                    raise ValueError("Cannot decode this video or determine its frame rate")
            finally:
                probe.release()
            source_count = (
                int(count) if math.isfinite(count) and count >= 1 and count == int(count) else None
            )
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
            "active_tracks": 0,
            "pending_tracks": 0,
            "analyzed": 0,
            "results": [],
            "options": asdict(options),
            "total": total,
            "input_fps": fps,
            "source_reported_frames": source_count,
            "source_limit_excluded_frames": excluded,
            "source_frame_count_status": "unavailable" if source_count is None else "not_verified",
            "termination_reason": "cancelled",
            "output_playback_fps": None,
            "encoding": None,
            "video": None,
        }
        if cancel.is_set():
            return cancelled_before_processing
        if live is not None and not opened:
            if profiler is not None:
                profiler.fail("source_probe")
            return cancelled_before_processing | {
                "state": "failed",
                "phase": "Live connection failed",
                "termination_reason": live.failure_code,
                "error": live.failure,
            }

        def prepare_models(
            device: str,
        ) -> (
            "tuple[dict, DetectionStage, ReIDModel | None, "
            "FashionModel | None, bool, float, float] | None"
        ):
            """Prepare the chosen runtime before any frames or artifacts are committed."""
            half = False
            if options.detector_precision == "fp16" and device == "cuda":
                import torch

                half = torch.cuda.get_device_capability() >= (7, 0)
            tracking_mode = "ByteTrack + OSNet" if options.use_reid else "ByteTrack only"
            settings_status = {
                "device": device,
                "requested_device": options.device,
                "precision": "fp16" if half else "fp32",
                "requested_detector_precision": options.detector_precision,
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
                half,
                options.detector_confidence,
                options.detector_image_size,
                options.use_reid,
                options.fashion_enabled,
            )
            settings_status["model_cache_reused"] = (
                self._inference is not None and self._inference_key == inference_key
            )
            load_seconds = warmup_seconds = 0.0
            if self._inference is None or self._inference_key != inference_key:
                self._inference = None
                self._inference_key = None
                self._inference_warmed = False
                load_started = perf_counter()
                if cancel.is_set():
                    return None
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
                    return None
                if half:
                    detection.detector.half = True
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
                    return None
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
                load_seconds = perf_counter() - load_started
                if profiler is not None:
                    profiler.model_load_seconds = load_seconds
            if cancel.is_set():
                return None
            detection, reid, fashion = self._inference
            if options.warmup_models and not self._inference_warmed:
                emit({"phase": "Warming models"})
                warmup_started = perf_counter()
                size = (
                    tuple(int(value) for value in source_size)
                    if all(math.isfinite(value) and value >= 1 for value in source_size)
                    else (options.detector_image_size, options.detector_image_size)
                )
                try:
                    warmed_any = False
                    for model, arguments in (
                        (detection.detector, (size,)),
                        (reid, ()),
                        (fashion, ()),
                    ):
                        if cancel.is_set():
                            return None
                        warmup = getattr(model, "warmup", None)
                        if callable(warmup):
                            warmup(*arguments)
                            warmed_any = True
                    if device == "cuda" and warmed_any:
                        import torch

                        torch.cuda.synchronize()
                    self._inference_warmed = True
                except BaseException as error:
                    self._inference = None
                    self._inference_key = None
                    self._inference_warmed = False
                    if profiler is not None and not (
                        options.device == "auto"
                        and device == "cuda"
                        and _cuda_startup_failure(error)
                    ):
                        profiler.fail("model_warmup")
                    raise
                finally:
                    warmup_seconds = perf_counter() - warmup_started
                    if profiler is not None:
                        profiler.model_warmup_seconds = warmup_seconds
            return settings_status, detection, reid, fashion, half, load_seconds, warmup_seconds

        device = resolve_device(options.device)
        use_cpu = False
        try:
            prepared = prepare_models(device)
        except Exception as error:
            if options.device != "auto" or device != "cuda" or not _cuda_startup_failure(error):
                raise
            use_cpu = True
        if use_cpu:
            # Drop the failed cache before retrying with the same models on CPU.
            self._inference = None
            self._inference_key = None
            self._inference_warmed = False
            device = "cpu"
            emit({"hardware_fallback": "CUDA startup failed; using CPU."})
            prepared = prepare_models(device)
        if prepared is None:
            return cancelled_before_processing
        settings_status, detection, reid, fashion, half, load_seconds, warmup_seconds = prepared

        def update_precision() -> None:
            if half and not detection.detector.half and settings_status["precision"] == "fp16":
                settings_status["precision"] = "fp32"
                emit({"precision": "fp32"})

        update_precision()
        settings_status["model_cache_warmed"] = self._inference_warmed
        if cancel.is_set():
            return cancelled_before_processing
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
        session = SessionResults(root)
        storage = DataStorage(
            root,
            MaskStorage(root, "records", retain=options.save_masks),
            session_id=session.session_id,
        )
        renderer = VideoRenderer(
            draw_boxes=options.draw_boxes,
            draw_masks=options.draw_masks,
            mask_opacity=options.mask_opacity,
        )
        writer = None
        encoding = None
        video_name = f"annotated.{options.video_format}"
        seen, results, gallery = set(), [], []
        aggregate_people = -1
        confirmations = []
        confirmed_ids: set[int] = set()
        active_tracks = pending_tracks = 0
        tracked_observations = 0
        display_wait_seconds = 0.0
        displayed_frames = 0
        first_display = last_display = None
        if profiler is not None:
            profiler.begin_processing(device)
        frames, started = 0, perf_counter()
        decoded_frames, detected_frames, tracked_frames, confirmed_count = 0, 0, 0, 0
        preview_warning = None
        preview_attempts = preview_published = 0
        last_preview_attempt = -1
        timings = {"detection": 0.0, "tracking": 0.0, "fashion_storage_render": 0.0}

        def publish_preview(frame_id: int, image: np.ndarray) -> None:
            nonlocal preview_warning, preview_attempts, preview_published, last_preview_attempt
            if preview_store is None:
                return
            last_preview_attempt = frame_id
            preview_attempts += 1
            with profiler.measure("preview") if profiler else nullcontext():
                if preview_store.publish(frame_id, image):
                    preview_warning = None
                    preview_published += 1
                else:
                    preview_warning = "Live preview encoding failed; analysis is continuing."

        def detect_frames() -> Iterator[DetectionPacket]:
            nonlocal decoded_frames, detected_frames
            try:
                reader = live if live is not None else VideoReader(video)
            except BaseException:
                if profiler is not None:
                    profiler.fail("decode")
                raise
            with reader:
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
                        if profiler is not None:
                            profiler.fail("decode")
                        raise PipelineError("Video frames must be contiguous and ordered")
                    if profiler is not None:
                        profiler.decoded(frame.frame_id, decode_started)
                        if live is not None and live.last_capture_ns is not None:
                            profiler.captured(frame.frame_id, live.last_capture_ns)
                    decoded_frames += 1
                    if cancel.is_set():
                        break
                    step = perf_counter()
                    with (
                        profiler.measure("detection", inference=True) if profiler else nullcontext()
                    ):
                        packet = detection.process(frame)
                        update_precision()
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

        def save_observation(
            person: ConfirmedPerson, frame_id: int, parsed: FashionResult | None
        ) -> dict:
            with profiler.measure("storage") if profiler else nullcontext():
                result = storage.save_person(
                    parsed,
                    person,
                    frame_id,
                    save_crop=options.save_crops,
                    save_overlay=options.save_overlays,
                    mask_opacity=options.mask_opacity,
                )
                if parsed is None:
                    session.record_artifacts(result)
                else:
                    session.analyze(result)
                return result

        threaded = options.execution_mode == "threaded"
        capacity = min(options.queue_size, options.live_queue_size) if live else options.queue_size
        transport = (
            staged_frames(
                detect_frames,
                track_frame,
                cancel,
                capacity,
                profiler=profiler,
                interrupt_source=live.interrupt if live is not None else None,
            )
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
                    session.observe(frame, tracks)
                    tracked_observations += len(tracks)
                    confirmed_count += len(confirmed)
                    confirmed_ids.update(person.person_id for person in confirmed)
                    active_tracks = len(tracks)
                    pending_tracks = sum(track.person_id not in confirmed_ids for track in tracks)
                    confirmations.extend(
                        {"person_id": person.person_id, "frame_id": person.frame_id}
                        for person in confirmed
                    )
                    current_masks = []
                    for person in confirmed:
                        session.confirm(person, frame, tracks)
                        parsed = None
                        try:
                            if fashion is not None:
                                with (
                                    profiler.measure("fashion", inference=True)
                                    if profiler
                                    else nullcontext()
                                ):
                                    parsed = fashion.predict(person)
                        except Exception as error:
                            try:
                                save_observation(person, frame.frame_id, None)
                            except Exception as storage_error:
                                error.add_note(f"Could not save the selected crop: {storage_error}")
                            raise
                        result = save_observation(person, frame.frame_id, parsed)
                        gallery.append(result)
                        if parsed is not None:
                            results.append(result)
                            if person.frame_id == frame.frame_id:
                                current_masks.append(parsed)
                    preview_due = preview_store is not None and preview_store.due(
                        options.preview_fps
                    )
                    rendered = image = None
                    if options.export_video or frame_sink is not None or preview_due:
                        with profiler.measure("render") if profiler else nullcontext():
                            rendered = renderer.render(
                                frame, tracks, current_masks, confirmed_ids=confirmed_ids
                            )
                            if options.export_video or frame_sink is not None:
                                image = rendered
                                if options.output_width and image.shape[1] > options.output_width:
                                    height = max(
                                        2,
                                        round(
                                            image.shape[0] * options.output_width / image.shape[1]
                                        ),
                                    )
                                    height -= height % 2
                                    image = cv2.resize(image, (options.output_width, height))
                    if options.export_video:
                        if writer is None:
                            try:
                                writer = VideoEncoder(
                                    root / video_name,
                                    fps,
                                    (image.shape[1], image.shape[0]),
                                    options.video_encoder,
                                    options.ffmpeg_path,
                                )
                            except BaseException:
                                if profiler is not None:
                                    profiler.fail("encode")
                                raise
                        with profiler.measure("encode") if profiler else nullcontext():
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
                                    "total": total
                                    if total is not None and frames <= total
                                    else None,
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
                    if preview_due:
                        publish_preview(frame.frame_id, rendered)
                    if frames == 1 or frames % 5 == 0 or confirmed:
                        elapsed = perf_counter() - started
                        with profiler.measure("progress") if profiler else nullcontext():
                            emit(
                                {
                                    "phase": "Analyzing video",
                                    "frames": frames,
                                    "total": total,
                                    "people": len(seen),
                                    "confirmed": confirmed_count,
                                    "active_tracks": active_tracks,
                                    "pending_tracks": pending_tracks,
                                    "analyzed": len(results),
                                    "results": list(results),
                                    **(
                                        {
                                            "gallery": list(gallery),
                                            "aggregates": session.aggregates(),
                                        }
                                        if confirmed or len(seen) != aggregate_people
                                        else {}
                                    ),
                                    "elapsed": elapsed,
                                    "processing_fps": frames / elapsed,
                                    "preview_warning": preview_warning,
                                    **(live.status() if live is not None else {}),
                                }
                            )
                        aggregate_people = len(seen)
                    if profiler is not None:
                        profiler.completed(frame.frame_id)
            # Retaining a final preview is independent of live demand and refresh cadence.
            if frames and options.save_preview and last_preview_attempt != frame.frame_id:
                if rendered is None:
                    with profiler.measure("render") if profiler else nullcontext():
                        rendered = renderer.render(
                            frame, tracks, current_masks, confirmed_ids=confirmed_ids
                        )
                publish_preview(frame.frame_id, rendered)
            if profiler is not None:
                profiler.end_processing()
            elapsed = perf_counter() - started
            if writer is not None:
                try:
                    encoding = writer.finish()
                except BaseException:
                    if profiler is not None:
                        profiler.fail("encode")
                    raise
        except BaseException as error:
            # A failed inference may leave a cached native model in an unusable state.
            self._inference = None
            self._inference_key = None
            self._inference_warmed = False
            if writer is not None:
                try:
                    writer.abort()
                except Exception as cleanup_error:
                    error.add_note(f"Could not discard incomplete video: {cleanup_error}")
            try:
                session.export("failed", frames)
            except Exception as export_error:
                error.add_note(f"Could not export partial metadata: {export_error}")
            raise
        finally:
            try:
                tracking.reset()
            finally:
                for adapter in (detection.detector, reid):
                    release_session = getattr(adapter, "release_session", None)
                    if callable(release_session):
                        release_session()
        latest = preview_store.snapshot() if preview_store is not None else None
        state = "completed"
        error = None
        count_status = "unavailable" if source_count is None else "not_verified"
        count_warning = None
        cancelled = cancel.is_set()
        if source_count is not None and decoded_frames > source_count:
            count_status = "underreported"
            count_warning = (
                f"The decoder delivered {decoded_frames} frames, exceeding the reported "
                f"source count of {source_count}. Source frame-count metadata is inaccurate."
            )
            total = options.max_frames if cancelled else decoded_frames
            excluded = None
        if cancelled:
            termination = "cancelled"
            state = "cancelled"
        elif options.max_frames is not None and decoded_frames >= options.max_frames:
            termination = "frame_limit"
        elif live is not None:
            termination = live.failure_code or "live_disconnected"
            state = "failed"
            error = live.failure or "Live capture ended unexpectedly."
        elif source_count is not None and decoded_frames < source_count:
            termination = "decoder_ended_before_reported_count"
            state = "failed"
            count_status = "overreported_or_incomplete"
            error = (
                f"The decoder stopped after {decoded_frames} frames, before the reported "
                f"source count of {source_count}. The video may be incomplete or its frame-count "
                "metadata may be inaccurate. Any retained results cover only the processed prefix."
            )
        elif frames == 0:
            termination = "no_decodable_frames"
            state = "failed"
            error = "The video contains no decodable frames."
        else:
            termination = "decoder_end"
            total = decoded_frames
            if source_count == decoded_frames:
                count_status = "matched"
            elif source_count is None:
                count_warning = (
                    "Source frame count is unavailable. Decoder EOF cannot be verified "
                    "against metadata."
                )
        if state == "failed" and profiler is not None:
            profiler.fail("decode")
        display_fps = None
        if displayed_frames > 1 and last_display > first_display:
            display_fps = (displayed_frames - 1) / (last_display - first_display)
        runtime = {}
        for name, model in (
            ("detection", detection.detector),
            ("reid", reid),
            ("fashion", fashion),
        ):
            describe = getattr(model, "runtime_info", None)
            if callable(describe):
                runtime[name] = describe()
        report = {
            "state": state,
            "execution": (
                "Three stages: detection, tracking, fashion/storage" if threaded else "Sequential"
            ),
            "queue_capacity": capacity if threaded else 0,
            "stage_seconds": timings,
            "output_width_limit": options.output_width,
            "phase": {
                "cancelled": "Stopped",
                "completed": "Analysis complete",
                "failed": "Analysis failed",
            }[state],
            "frames": frames,
            "decoded_frames": decoded_frames,
            "detected_frames": detected_frames,
            "tracked_frames": tracked_frames,
            "abandoned_frames": decoded_frames - frames,
            "skipped_frames": 0,
            "source_reported_frames": source_count,
            "source_limit_excluded_frames": excluded,
            "source_frame_count_status": count_status,
            "source_metadata_warning": count_warning,
            "termination_reason": termination,
            "error": error,
            "total": total,
            "people": len(seen),
            "tracked_observations": tracked_observations,
            "confirmed": confirmed_count,
            "active_tracks": active_tracks,
            "pending_tracks": pending_tracks,
            "analyzed": len(results),
            "confirmations": confirmations,
            "results": results,
            "gallery": gallery,
            "session_id": session.session_id,
            "aggregates": session.aggregates(),
            "input_fps": fps,
            "elapsed": elapsed,
            "elapsed_seconds": elapsed,
            "display_wait_seconds": display_wait_seconds,
            "displayed_frames": displayed_frames,
            "display_fps": display_fps,
            "output_playback_fps": encoding["playback_fps"] if encoding is not None else None,
            "processing_fps": frames / elapsed if elapsed else 0,
            "video": video_name if encoding is not None else None,
            "encoding": encoding,
            "preview_frame": latest.frame_id if latest is not None else None,
            "preview_saved": options.save_preview and latest is not None,
            "preview_warning": preview_warning,
            "preview_metrics": {
                "max_side": options.preview_max_side,
                "target_fps": options.preview_fps,
                "attempted_frames": preview_attempts,
                "published_frames": preview_published,
                "skipped_frames": frames - preview_attempts,
            },
            "runtime": {
                "model_load_seconds": load_seconds,
                "model_warmup_seconds": warmup_seconds,
                "models": runtime,
            },
            "limitations": (
                "Anonymous session IDs may include reflections and fragmented tracks. "
                "Garment colors are heuristic; accuracy needs labeled video."
            ),
            "options": asdict(options),
            **settings_status,
            **(live.status() if live is not None else {}),
        }
        if profiler is not None:
            report["telemetry"] = profiler.live()
        emit(
            {
                "phase": "Finalizing session artifacts",
                "frames": frames,
                "total": total,
                "people": len(seen),
                "confirmed": confirmed_count,
                "active_tracks": active_tracks,
                "pending_tracks": pending_tracks,
                "analyzed": len(results),
                "results": list(results),
                "gallery": list(gallery),
                "aggregates": report["aggregates"],
                "elapsed": elapsed,
                "processing_fps": report["processing_fps"],
                "preview_warning": preview_warning,
            }
        )
        report_path = root / "report.json"
        archive_path = root / "results.zip"
        temporary_archive = root / f"results-{uuid4().hex}.tmp"
        report_created = False
        archive_created = False
        try:
            report["exports"] = session.export(report["state"], frames)
            if archive_path.exists():
                raise FileExistsError("Session results archive already exists")
            with report_path.open("x", encoding="utf-8") as stream:
                report_created = True
                json.dump(report, stream, indent=2, allow_nan=False)
            with ZipFile(temporary_archive, "x", ZIP_DEFLATED) as archive:
                archive_created = True
                for path in root.rglob("*"):
                    if path.is_file() and path != temporary_archive:
                        archive.write(
                            path,
                            path.relative_to(root),
                            compress_type=ZIP_STORED if path.name == video_name else ZIP_DEFLATED,
                        )
                if latest is not None and options.save_preview:
                    archive.writestr("preview.jpg", latest.jpeg)
            temporary_archive.rename(archive_path)
        except BaseException:
            if archive_created:
                temporary_archive.unlink(missing_ok=True)
            if report_created:
                report_path.unlink(missing_ok=True)
            raise
        report["download"] = "results.zip"
        return report
