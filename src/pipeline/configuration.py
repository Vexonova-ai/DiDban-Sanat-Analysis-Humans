"""Validated runtime settings shared by programmatic and dashboard callers."""

import math
import os
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import yaml

LIVE_RETENTION_OFF = {
    "export_video": False,
    "save_masks": False,
    "save_crops": False,
    "save_overlays": False,
    "save_preview": False,
    "retain_uploads": False,
}


@dataclass(frozen=True)
class RunOptions:
    """Per-run settings; the first three positional arguments remain compatible."""

    max_frames: int | None = None
    device: str = "auto"
    output_width: int = 1280
    queue_size: int = 8
    detector_image_size: int = 640
    detector_confidence: float = 0.1
    confirmation_frames: int = 15
    buffer_ttl_seconds: float = 30.0
    buffer_max_pending: int = 256
    min_crop_pixels: int = 64
    min_sharpness: float = 0.0
    reid_refresh_frames: int = 15
    use_reid: bool = True
    fashion_enabled: bool = True
    execution_mode: str = "threaded"
    export_video: bool = True
    video_format: str = "webm"
    save_masks: bool = True
    save_crops: bool = True
    save_overlays: bool = True
    save_preview: bool = True
    retain_uploads: bool = True
    video_encoder: str = "auto"
    ffmpeg_path: str | None = None
    preview_max_side: int = 960
    preview_fps: float = 2.0
    resource_sample_interval: float = 2.0
    warmup_models: bool = True
    draw_boxes: bool = True
    draw_masks: bool = True
    mask_opacity: float = 0.55
    live_open_timeout: float = 8.0
    live_read_timeout: float = 5.0
    live_reconnect_attempts: int = 2
    live_fallback_fps: float = 30.0
    detector_precision: str = "fp32"
    live_queue_size: int = 1

    def __post_init__(self) -> None:
        if self.detector_precision not in ("fp32", "fp16"):
            raise ValueError("Detector precision must be fp32 or fp16")
        if type(self.live_queue_size) is not int or self.live_queue_size < 1:
            raise ValueError("Live queue size must be positive")
        for value in (self.live_open_timeout, self.live_read_timeout):
            if type(value) not in (int, float) or not 0.1 <= value <= 60:
                raise ValueError("Live open and read timeouts must be between 0.1 and 60 seconds.")
        if (
            type(self.live_reconnect_attempts) is not int
            or not 0 <= self.live_reconnect_attempts <= 10
        ):
            raise ValueError("Live reconnect attempts must be an integer between 0 and 10.")
        if (
            type(self.live_fallback_fps) not in (int, float)
            or not 1 <= self.live_fallback_fps <= 120
        ):
            raise ValueError("Live fallback FPS must be between 1 and 120.")
        if self.max_frames is not None and (
            type(self.max_frames) is not int or not 1 <= self.max_frames <= 20000
        ):
            raise ValueError("Frame limit must be between 1 and 20,000")
        if type(self.output_width) is not int or self.output_width not in {0, 640, 1280, 1920}:
            raise ValueError("Output width must be 0, 640, 1280 or 1920")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("Choose Auto, CPU or CUDA")
        for name in (
            "queue_size",
            "detector_image_size",
            "confirmation_frames",
            "buffer_max_pending",
            "min_crop_pixels",
            "reid_refresh_frames",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("detector_confidence", "buffer_ttl_seconds", "min_sharpness"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if not 0 <= self.detector_confidence <= 1:
            raise ValueError("detector_confidence must be between 0 and 1")
        if self.buffer_ttl_seconds <= 0 or self.min_sharpness < 0:
            raise ValueError("Buffer TTL must be positive and minimum sharpness nonnegative")
        if type(self.use_reid) is not bool or type(self.fashion_enabled) is not bool:
            raise ValueError("use_reid and fashion_enabled must be Boolean")
        if self.execution_mode not in ("threaded", "sequential"):
            raise ValueError("execution_mode must be threaded or sequential")
        if type(self.export_video) is not bool or self.video_format not in ("webm", "avi", "mp4"):
            raise ValueError("Choose a Boolean export option and WebM, AVI or MP4 format")
        if self.video_encoder not in ("auto", "software", "nvenc", "opencv"):
            raise ValueError("Choose auto, software, nvenc or opencv video encoding")
        if self.export_video and self.video_encoder == "nvenc" and self.video_format != "mp4":
            raise ValueError("NVENC H.264 requires MP4 output")
        if self.ffmpeg_path is not None and (
            not isinstance(self.ffmpeg_path, str) or not self.ffmpeg_path.strip()
        ):
            raise ValueError("ffmpeg_path must be a nonempty executable path or null")
        for name in ("save_masks", "save_crops", "save_overlays", "save_preview", "retain_uploads"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be Boolean")
        if type(self.preview_max_side) is not int or not 160 <= self.preview_max_side <= 1920:
            raise ValueError("preview_max_side must be between 160 and 1920 pixels")
        if (
            type(self.preview_fps) not in (int, float)
            or not math.isfinite(self.preview_fps)
            or not 0 <= self.preview_fps <= 30
        ):
            raise ValueError("preview_fps must be between 0 and 30")
        if (
            type(self.resource_sample_interval) not in (int, float)
            or not math.isfinite(self.resource_sample_interval)
            or self.resource_sample_interval <= 0
        ):
            raise ValueError("resource_sample_interval must be finite and positive")
        if type(self.warmup_models) is not bool:
            raise ValueError("warmup_models must be Boolean")
        if type(self.draw_boxes) is not bool or type(self.draw_masks) is not bool:
            raise ValueError("Overlay switches must be Boolean")
        if (
            type(self.mask_opacity) not in (int, float)
            or not math.isfinite(self.mask_opacity)
            or not 0 <= self.mask_opacity <= 1
        ):
            raise ValueError("Mask opacity must be between 0 and 1")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RunOptions":
        """Load supported stage settings from the project YAML configuration."""
        try:
            with Path(path).open(encoding="utf-8") as stream:
                config = yaml.safe_load(stream)
        except yaml.YAMLError as error:
            raise ValueError("Invalid pipeline YAML configuration") from error
        if not isinstance(config, dict):
            raise ValueError("Pipeline configuration must be a mapping")
        defaults = cls()
        sections: dict[str, dict] = {}
        for name in ("detection", "tracking", "buffer", "fashion", "pipeline", "storage", "live"):
            section = config.get(name, {})
            if not isinstance(section, dict):
                raise ValueError(f"Configuration section {name} must be a mapping")
            sections[name] = section
        detection, tracking = sections["detection"], sections["tracking"]
        buffer, fashion, pipeline = sections["buffer"], sections["fashion"], sections["pipeline"]
        storage = sections["storage"]
        live = sections["live"]
        if type(pipeline.get("workers", 3)) is not int or pipeline.get("workers", 3) != 3:
            raise ValueError("The threaded pipeline requires three workers")
        if tracking.get("algorithm", "bytetrack") != "bytetrack":
            raise ValueError("Only the ByteTrack tracking algorithm is supported")
        device = detection.get("device", defaults.device)
        fashion_device = fashion.get("device", defaults.device)
        if device == "auto":
            device = fashion_device
        elif fashion_device not in ("auto", device):
            raise ValueError("Detection and fashion must use the same device")
        return cls(
            device=device,
            detector_precision=detection.get("precision", defaults.detector_precision),
            live_queue_size=live.get("queue_size", defaults.live_queue_size),
            queue_size=pipeline.get("queue_size", defaults.queue_size),
            detector_image_size=detection.get("image_size", defaults.detector_image_size),
            detector_confidence=detection.get("confidence", defaults.detector_confidence),
            confirmation_frames=buffer.get("confirmation_frames", defaults.confirmation_frames),
            buffer_ttl_seconds=buffer.get("ttl_seconds", defaults.buffer_ttl_seconds),
            buffer_max_pending=buffer.get("max_pending", defaults.buffer_max_pending),
            min_crop_pixels=buffer.get("min_crop_pixels", defaults.min_crop_pixels),
            min_sharpness=buffer.get("min_sharpness", defaults.min_sharpness),
            reid_refresh_frames=tracking.get("reid_refresh_frames", defaults.reid_refresh_frames),
            use_reid=tracking.get("use_reid", defaults.use_reid),
            fashion_enabled=fashion.get("enabled", defaults.fashion_enabled),
            execution_mode=pipeline.get("execution_mode", defaults.execution_mode),
            export_video=storage.get("save_video", defaults.export_video),
            video_format=storage.get("video_format", defaults.video_format),
            video_encoder=storage.get("video_encoder", defaults.video_encoder),
            ffmpeg_path=storage.get("ffmpeg_path", defaults.ffmpeg_path),
            save_masks=storage.get("save_masks", defaults.save_masks),
            save_crops=storage.get("save_crops", defaults.save_crops),
            save_overlays=storage.get("save_overlays", defaults.save_overlays),
            save_preview=storage.get("save_preview", defaults.save_preview),
            retain_uploads=storage.get("retain_uploads", defaults.retain_uploads),
            preview_max_side=pipeline.get("preview_max_side", defaults.preview_max_side),
            preview_fps=pipeline.get("preview_fps", defaults.preview_fps),
            resource_sample_interval=pipeline.get(
                "resource_sample_interval", defaults.resource_sample_interval
            ),
            warmup_models=pipeline.get("warmup_models", defaults.warmup_models),
            draw_boxes=pipeline.get("draw_boxes", defaults.draw_boxes),
            draw_masks=pipeline.get("draw_masks", defaults.draw_masks),
            mask_opacity=pipeline.get("mask_opacity", defaults.mask_opacity),
            live_open_timeout=live.get("open_timeout", defaults.live_open_timeout),
            live_read_timeout=live.get("read_timeout", defaults.live_read_timeout),
            live_reconnect_attempts=live.get(
                "reconnect_attempts", defaults.live_reconnect_attempts
            ),
            live_fallback_fps=live.get("fallback_fps", defaults.live_fallback_fps),
        )


def resolve_device(requested: str) -> str:
    """Resolve one compute device for all active stages before model setup."""
    if requested == "cpu":
        return "cpu"
    try:
        import torch

        cuda_available = torch.cuda.is_available()
        if requested == "auto" and cuda_available:
            # Verify a real FP32 operation. Enumeration alone can succeed with an
            # incompatible driver, unsupported device, or exhausted allocator.
            torch.ones(1, dtype=torch.float32, device="cuda").add_(1).item()
    except (ImportError, OSError, RuntimeError, AssertionError):
        cuda_available = False
    if requested == "cuda" and not cuda_available:
        raise ValueError("CUDA was requested but is unavailable in the local PyTorch runtime")
    return "cuda" if cuda_available else "cpu"


def runtime_hardware() -> dict:
    """Describe CPU capacity and CUDA-visible devices without loading models."""
    cpu_threads = os.cpu_count()
    try:
        import psutil
    except ImportError:
        pass
    else:
        with suppress(psutil.Error, OSError, AttributeError, NotImplementedError):
            cpu_threads = len(psutil.Process().cpu_affinity()) or cpu_threads
    hardware = {"cpu_threads": cpu_threads, "cuda_devices": [], "precision": "fp32"}
    try:
        import torch

        if not torch.cuda.is_available():
            return hardware
        for index in range(torch.cuda.device_count()):
            try:
                props = torch.cuda.get_device_properties(index)
            except (RuntimeError, AssertionError):
                continue
            hardware["cuda_devices"].append(
                {
                    "index": index,
                    "name": props.name,
                    "memory_bytes": props.total_memory,
                    "capability": [props.major, props.minor],
                }
            )
    except (ImportError, OSError, RuntimeError, AssertionError):
        pass
    return hardware
