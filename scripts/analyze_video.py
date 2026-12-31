"""Process a file, camera, or stream through the shared DiDban pipeline."""

import argparse
import signal
import sys
from collections.abc import Callable
from dataclasses import replace
from getpass import getpass
from pathlib import Path
from threading import Event
from time import perf_counter
from uuid import uuid4

import numpy as np

from src.detection.live_video_reader import LiveSource
from src.pipeline.configuration import LIVE_RETENTION_OFF
from src.pipeline.profiling import RunProfiler
from src.pipeline.video_runner import (
    FASHION_MODEL,
    FASHION_REVISION,
    ModelPaths,
    RunOptions,
    VideoRunner,
    failure_termination_reason,
)


def build_parser(*, legacy: bool = False, benchmark: bool = False) -> argparse.ArgumentParser:
    """Share local model and pipeline options across CLI and benchmark entry points."""
    description = "Compare sequential and threaded video processing" if benchmark else __doc__
    parser = argparse.ArgumentParser(description=description)
    if legacy or benchmark:
        parser.add_argument("video", type=Path, help="Local input video")
    else:
        sources = parser.add_mutually_exclusive_group(required=True)
        sources.add_argument("video", nargs="?", type=Path, help="Local input video")
        sources.add_argument("--camera", type=int, help="Local OpenCV camera index")
        sources.add_argument(
            "--stream",
            nargs="?",
            const="",
            help="RTSP, HTTP, or HTTPS URL (omit to enter privately)",
        )
        parser.add_argument("--open-timeout", type=float, help="Live connection timeout in seconds")
        parser.add_argument("--read-timeout", type=float, help="Live frame timeout in seconds")
        parser.add_argument(
            "--reconnect-attempts", type=int, help="Total additional live connections"
        )
        parser.add_argument(
            "--fallback-fps", type=float, help="Nominal rate if capture reports none"
        )
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    parser.add_argument("--detector-weights", type=Path, default=Path("weights/yolov8n.pt"))
    parser.add_argument("--reid-weights", type=Path, default=Path("weights/osnet_x1_0_msmt17.pth"))
    parser.add_argument("--reid-model", default="osnet_x1_0")
    parser.add_argument("--fashion-model", default=FASHION_MODEL)
    parser.add_argument("--fashion-revision", default=FASHION_REVISION)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument(
        "--max-frames",
        type=int,
        default=300 if legacy or benchmark else None,
        help="Limit processed frames (default: 300)"
        if legacy or benchmark
        else "Limit processed frames (default: entire file or 300 live frames)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/benchmarks" if benchmark else "outputs" if legacy else "outputs/cli"),
        help="Directory for the benchmark JSON report"
        if benchmark
        else "Parent directory for a new processing session",
    )
    if not benchmark:
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument("--live", action="store_true", help="Show annotated frames in OpenCV")
        mode.add_argument(
            "--headless",
            dest="live",
            action="store_false",
            help="Process without a window (default)",
        )
    parser.set_defaults(live=False)
    parser.add_argument(
        "--export",
        action=argparse.BooleanOptionalAction,
        default=legacy,
        help="Include video encoding in each trial (temporary artifacts)"
        if benchmark
        else "Write an annotated video into the session directory",
    )
    parser.add_argument(
        "--format", choices=("webm", "avi", "mp4"), default="avi" if legacy else None
    )
    parser.add_argument(
        "--encoder",
        choices=("auto", "software", "nvenc", "opencv"),
        help="Encoder preference; nvenc requires MP4 and a successful hardware probe",
    )
    parser.add_argument("--ffmpeg-path", help="Optional path to an FFmpeg executable")
    parser.add_argument(
        "--output-width",
        type=int,
        choices=(0, 640, 1280, 1920),
        default=0 if legacy else 1280,
        help="Maximum rendered width; 0 preserves size",
    )
    if not benchmark:
        parser.add_argument(
            "--execution-mode",
            choices=("threaded", "sequential"),
            default="sequential" if legacy else None,
        )
    else:
        parser.set_defaults(execution_mode=None)
    parser.add_argument("--queue-size", type=int)
    parser.add_argument("--detector-precision", choices=("fp32", "fp16"))
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--confidence", type=float)
    parser.add_argument("--confirmation-frames", type=int)
    parser.add_argument("--buffer-ttl", type=float)
    parser.add_argument("--min-sharpness", type=float)
    parser.add_argument("--reid-refresh-frames", type=int)
    parser.add_argument("--preview-max-side", type=int, help="Longest JPEG preview side in pixels")
    parser.add_argument(
        "--preview-fps", type=float, help="Maximum live preview publications per second"
    )
    parser.add_argument(
        "--warmup-models",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Warm a newly loaded inference runtime on synthetic inputs before processing",
    )
    parser.add_argument("--no-reid", action="store_true", help="Use ByteTrack-only session IDs")
    parser.add_argument("--no-fashion", action="store_true", help="Disable clothing inference")
    for name in ("masks", "crops", "overlays", "preview"):
        parser.add_argument(f"--save-{name}", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--metadata-only", action="store_true", help="Disable all retained image/video artifacts"
    )
    return parser


def load_run_options(args: argparse.Namespace) -> tuple[ModelPaths, RunOptions]:
    """Merge validated YAML settings and explicit CLI overrides; verify local inputs."""
    defaults = RunOptions.from_yaml(args.config)
    live = args.video is None
    if live:
        defaults = replace(defaults, **LIVE_RETENTION_OFF)
    overrides = {
        "device": args.device,
        "detector_precision": args.detector_precision,
        "execution_mode": args.execution_mode,
        "queue_size": args.queue_size,
        "detector_image_size": args.image_size,
        "detector_confidence": args.confidence,
        "confirmation_frames": args.confirmation_frames,
        "buffer_ttl_seconds": args.buffer_ttl,
        "min_sharpness": args.min_sharpness,
        "reid_refresh_frames": args.reid_refresh_frames,
        "save_masks": args.save_masks,
        "save_crops": args.save_crops,
        "save_overlays": args.save_overlays,
        "save_preview": args.save_preview,
        "video_encoder": args.encoder,
        "ffmpeg_path": args.ffmpeg_path,
        "preview_max_side": args.preview_max_side,
        "preview_fps": args.preview_fps,
        "warmup_models": args.warmup_models,
        "live_open_timeout": getattr(args, "open_timeout", None),
        "live_read_timeout": getattr(args, "read_timeout", None),
        "live_reconnect_attempts": getattr(args, "reconnect_attempts", None),
        "live_fallback_fps": getattr(args, "fallback_fps", None),
    }
    options = replace(
        defaults,
        **{key: value for key, value in overrides.items() if value is not None},
        max_frames=defaults.max_frames if live and args.max_frames is None else args.max_frames,
        output_width=args.output_width,
        export_video=args.export,
        video_format=args.format or defaults.video_format,
        use_reid=defaults.use_reid and not args.no_reid,
        fashion_enabled=defaults.fashion_enabled and not args.no_fashion,
    )
    if args.metadata_only:
        options = replace(
            options,
            export_video=False,
            save_masks=False,
            save_crops=False,
            save_overlays=False,
            save_preview=False,
        )
    required = [args.detector_weights] if live else [args.video, args.detector_weights]
    if options.use_reid:
        required.append(args.reid_weights)
    for path in required:
        if not path.is_file():
            raise ValueError(f"Required local file is missing: {path}")
    if not args.fashion_model.strip() or not args.fashion_revision.strip():
        raise ValueError("Fashion model and revision must be nonempty")
    models = ModelPaths(
        args.detector_weights,
        args.reid_weights,
        args.reid_model,
        args.fashion_model,
        args.fashion_revision,
    )
    return models, options


def main(argv: list[str] | None = None, *, legacy: bool = False) -> int:
    """Validate settings, run the shared runtime and print measured progress and outputs."""
    parser = build_parser(legacy=legacy)
    args = parser.parse_args(argv)
    try:
        video = args.video
        if video is None and args.camera is not None:
            video = LiveSource(args.camera)
        elif video is None:
            stream = args.stream
            if not stream:
                if not sys.stdin.isatty():
                    raise ValueError(
                        "An interactive terminal is required to enter a stream URL privately."
                    )
                stream = getpass("Stream URL: ")
            video = LiveSource(stream)
        models, options = load_run_options(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    prefix = "tracking-check" if legacy else "session"
    root = args.output / f"{prefix}-{uuid4().hex}"
    runner = VideoRunner(models)
    cancel = Event()
    # Keep aggregate service timings without retaining per-frame samples for long CLI runs.
    profiler = RunProfiler(detailed=False)
    last_progress = -1.0
    source_state = None

    def emit(values: dict) -> None:
        nonlocal last_progress, source_state
        now = perf_counter()
        if "source_state" in values and source_state != values["source_state"]:
            source_state = values["source_state"]
            print(f"Live {values['source_kind']}: {source_state}", flush=True)
        if values.get("phase") == "Loading models":
            print(
                f"Loading models on {values['device'].upper()} "
                f"(source {values['input_fps']:.2f} FPS)",
                flush=True,
            )
        elif values.get("phase") == "Warming models":
            print("Warming inference models", flush=True)
        elif "frames" in values and (last_progress < 0 or now - last_progress >= 1):
            print(
                f"Processed {values['frames']}/{values.get('total') or '?'} frames | "
                f"{values['processing_fps']:.2f} FPS"
                f" | {values['people']} anonymous IDs",
                flush=True,
            )
            last_progress = now

    def process(frame_sink: Callable[[np.ndarray, dict], float | None] | None = None) -> dict:
        return runner.run(
            video, root, options, emit, cancel, frame_sink=frame_sink, profiler=profiler
        )

    previous_handler = signal.signal(signal.SIGINT, lambda *_: cancel.set())
    started = perf_counter()
    try:
        if args.live:
            from src.pipeline.live_display import LiveDisplay

            report = LiveDisplay(cancel).run(process)
        else:
            report = process()
    except Exception as error:
        reason = failure_termination_reason(profiler)
        print(f"Analysis failed ({reason}): {error}", file=sys.stderr, flush=True)
        return 1
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    print(
        f"{report['state'].capitalize()}: {report['frames']} frames | "
        f"{report.get('processing_fps', 0):.2f} processing FPS | "
        f"{report.get('elapsed', 0):.2f} s processing time | "
        f"{report.get('display_wait_seconds', 0):.2f} s display wait"
    )
    print(f"Termination: {report['termination_reason']}")
    if report.get("capture_fps") is not None:
        print(
            f"Live frames delivered: {report['capture_fps']:.2f} FPS | "
            f"{report['source_reconnects']} reconnect attempts"
        )
    if report.get("error"):
        print(report["error"], file=sys.stderr, flush=True)
    if report.get("source_metadata_warning"):
        print(report["source_metadata_warning"], file=sys.stderr, flush=True)
    if report.get("download"):
        print(f"Session results: {root}")
    if report.get("encoding"):
        encoding = report["encoding"]
        print(
            f"Video: {encoding['encoder']} ({encoding['backend']}) | "
            f"{encoding['verified_frames']} verified frames | "
            f"{encoding['mean_write_ms']:.2f} ms/frame submission | "
            f"{encoding['file_bytes'] / 1024**2:.2f} MiB",
        )
        for fallback in encoding["fallbacks"]:
            print(f"Encoder selection: {fallback}")
    total_seconds = perf_counter() - started
    print(f"End to end: {total_seconds:.2f} s | {report['frames'] / total_seconds:.2f} FPS")
    profile = profiler.report()
    timing = profile["timing_seconds"]
    if timing["processing"] is not None:
        print(
            f"Startup {timing['startup']:.2f} s "
            f"(model load {timing['model_load']:.2f} s, warm-up {timing['model_warmup']:.2f} s) | "
            f"Finalization {timing['finalization']:.2f} s"
        )
        stages = profile["stage_seconds"]
        print(
            "Stage service time: "
            + " | ".join(
                f"{name} {stages[name]['total']:.2f} s"
                for name in ("detection", "tracking", "fashion", "render", "preview", "encode")
            )
        )
    if report.get("display_fps") is not None:
        print(
            f"Display: {report['displayed_frames']} frames | "
            f"{report['display_fps']:.2f} display FPS"
        )
    return {"completed": 0, "cancelled": 130, "failed": 1}[report["state"]]


if __name__ == "__main__":
    raise SystemExit(main())
