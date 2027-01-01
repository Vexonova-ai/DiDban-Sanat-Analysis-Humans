"""Repeated, paired comparisons of the shared sequential and threaded runner."""

import gc
import math
import platform
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter

from src.pipeline.configuration import RunOptions, resolve_device
from src.pipeline.profiling import RunProfiler, distribution
from src.pipeline.resources import ResourceSampler
from src.pipeline.video_runner import ModelPaths, VideoRunner, failure_termination_reason

REPORT_FIELDS = (
    "state",
    "termination_reason",
    "error",
    "source_frame_count_status",
    "source_metadata_warning",
    "frames",
    "decoded_frames",
    "detected_frames",
    "tracked_frames",
    "abandoned_frames",
    "skipped_frames",
    "source_reported_frames",
    "source_limit_excluded_frames",
    "total",
    "input_fps",
    "output_playback_fps",
    "encoding",
    "displayed_frames",
    "display_fps",
    "display_wait_seconds",
    "people",
    "confirmed",
    "tracked_observations",
    "device",
    "precision",
    "tracking_mode",
    "model_cache_reused",
    "model_cache_warmed",
    "runtime",
    "preview_metrics",
)
WORKLOAD_FIELDS = (
    "precision",
    "frames",
    "decoded_frames",
    "detected_frames",
    "tracked_frames",
    "abandoned_frames",
    "skipped_frames",
    "people",
    "confirmed",
    "tracked_observations",
    "input_fps",
    "source_reported_frames",
    "termination_reason",
    "fashion_warmed",
)


@dataclass(frozen=True)
class BenchmarkOptions:
    """A positive warm-up prefix and repeated comparable measured runs."""

    repeats: int = 3
    warmup_frames: int = 30
    sample_interval: float = 1.0
    synchronize_cuda: bool = False

    def __post_init__(self) -> None:
        if type(self.repeats) is not int or self.repeats < 1:
            raise ValueError("Benchmark repeats must be a positive integer")
        if type(self.warmup_frames) is not int or not 1 <= self.warmup_frames <= 20000:
            raise ValueError("Warm-up frames must be between 1 and 20,000")
        if (
            type(self.sample_interval) not in (int, float)
            or not math.isfinite(self.sample_interval)
            or self.sample_interval <= 0
        ):
            raise ValueError("Resource sample interval must be positive and finite")
        if type(self.synchronize_cuda) is not bool:
            raise ValueError("CUDA synchronization must be Boolean")


def summarize_comparison(
    trials: list[dict],
    expected_repeats: int,
    source_unchanged: bool,
    *,
    models_unchanged: bool = True,
) -> dict:
    """Compare only complete, equivalent workloads; retain measured rates for diagnostics."""
    modes = {}
    completed = [
        trial["measurement"]
        for trial in trials
        if trial.get("measurement") and trial["measurement"]["state"] == "completed"
    ]
    for mode in ("sequential", "threaded"):
        measurements = [
            trial["measurement"]
            for trial in trials
            if trial["mode"] == mode
            and trial.get("measurement")
            and trial["measurement"]["state"] == "completed"
        ]
        rates = [
            measurement["profile"]["throughput"]["processing_fps"]
            for measurement in measurements
            if measurement["profile"]["throughput"]["processing_fps"] is not None
        ]
        total_rates = [
            measurement["profile"]["throughput"]["total_fps"]
            for measurement in measurements
            if measurement["profile"]["throughput"]["total_fps"] is not None
        ]
        p95 = [
            measurement["profile"]["latency_seconds"]["p95"]
            for measurement in measurements
            if measurement["profile"]["latency_seconds"]["p95"] is not None
        ]
        modes[mode] = {
            "completed_trials": len(measurements),
            "processing_fps": distribution(rates),
            "total_fps": distribution(total_rates),
            "trial_p95_latency_seconds": distribution(p95),
        }
    signatures = {
        tuple(measurement.get(field) for field in WORKLOAD_FIELDS) for measurement in completed
    }
    reasons = []
    graph_modes = {
        tuple(
            (measurement.get("runtime") or {}).get("models", {}).get(name, {}).get("cuda_graph")
            for name in ("detection", "reid")
        )
        for measurement in completed
    }
    if len(graph_modes) > 1:
        reasons.append("Measured trials used different CUDA graph settings")
    if not source_unchanged:
        reasons.append("Input file metadata changed during benchmarking")
    if not models_unchanged:
        reasons.append("Local checkpoint metadata changed during benchmarking")
    if any(modes[mode]["completed_trials"] != expected_repeats for mode in modes):
        reasons.append("One or more requested trials did not complete")
    if any(modes[mode]["processing_fps"]["count"] != expected_repeats for mode in modes):
        reasons.append("A completed trial has no processing rate")
    if any(measurement.get("model_cache_reused") is False for measurement in completed):
        reasons.append("A measured trial did not reuse its warmed model runtime")
    if any(trial.get("cleanup_warning") for trial in trials):
        reasons.append("Runtime cleanup failed during a trial")
    if len(signatures) != 1:
        reasons.append("Measured frame or tracking workload counts differ or are unavailable")
    if any(m.get("termination_reason") == "decoder_ended_before_reported_count" for m in completed):
        reasons.append("Decoder stopped before the reported source frame count")
    count_fields = {
        "decoded": "decoded_frames",
        "detected": "detected_frames",
        "tracked": "tracked_frames",
        "processed": "frames",
        "abandoned": "abandoned_frames",
    }
    if any(
        measurement["profile"]["frame_counts"].get(metric) != measurement.get(field)
        for measurement in completed
        for metric, field in count_fields.items()
    ):
        reasons.append("Profiler and runner frame counts differ")
    sequential = modes["sequential"]["processing_fps"]["p50"]
    threaded = modes["threaded"]["processing_fps"]["p50"]
    if sequential is None or sequential <= 0 or threaded is None or threaded <= 0:
        reasons.append("Positive median processing rates are unavailable")
    return {
        "modes": modes,
        "eligible": not reasons,
        "ineligibility_reasons": reasons,
        "threaded_speedup_ratio": threaded / sequential if not reasons else None,
    }


def _runtime_info(device: str) -> dict:
    packages = {}
    for name in (
        "torch",
        "torchvision",
        "opencv-python",
        "ultralytics",
        "trackers",
        "torchreid",
        "transformers",
        "numpy",
        "psutil",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    info = {
        "python": platform.python_version(),
        "platform": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "packages": packages,
        "device": device,
        "cuda_build": None,
        "cuda_device_name": None,
    }
    if device == "cuda":
        import torch

        info["cuda_build"] = torch.version.cuda
        if torch.cuda.is_initialized():
            info["cuda_device_name"] = torch.cuda.get_device_name()
    return info


def _file_info(path: Path) -> dict:
    stat = path.stat()
    return {"name": path.name, "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


class BenchmarkRunner:
    """Run alternating pairs with a fresh runtime and equal warm-up for each trial."""

    def __init__(
        self, models: ModelPaths, options: RunOptions, benchmark: BenchmarkOptions
    ) -> None:
        self.models, self.options, self.benchmark = models, options, benchmark

    def _execute(
        self,
        runner: VideoRunner,
        video: Path,
        root: Path,
        options: RunOptions,
        cancel: Event,
    ) -> dict:
        profiler = RunProfiler(synchronize_cuda=self.benchmark.synchronize_cuda)
        try:
            result = runner.run(video, root, options, lambda _: None, cancel, profiler=profiler)
            summary = {field: result.get(field) for field in REPORT_FIELDS}
            summary["dropped_frames"] = result["abandoned_frames"]
            summary["export_video"] = options.export_video
        except Exception as error:
            summary = {
                "state": "failed",
                "termination_reason": failure_termination_reason(profiler),
                "error": f"{type(error).__name__}: {error}",
            }
        summary["profile"] = profiler.report()
        return summary

    def run(self, video: Path, output: Path, cancel: Event, emit: Callable[[str], None]) -> dict:
        """Return a versioned report; temporary run artifacts are removed after the trials."""
        benchmark_started = perf_counter()
        device = resolve_device(self.options.device)
        effective = replace(self.options, device=device)
        warmup_limit = min(
            self.benchmark.warmup_frames, effective.max_frames or self.benchmark.warmup_frames
        )
        initial = video.stat()
        detector_info = _file_info(self.models.detector)
        reid_info = _file_info(self.models.reid) if effective.use_reid else None
        unchanged = True
        output.mkdir(parents=True, exist_ok=True)
        trials = []
        state = "completed"
        with TemporaryDirectory(prefix="benchmark-work-", dir=output) as temp:
            workspace = Path(temp)
            for repetition in range(1, self.benchmark.repeats + 1):
                order = ("sequential", "threaded") if repetition % 2 else ("threaded", "sequential")
                for mode in order:
                    if cancel.is_set() or state != "completed":
                        break
                    trial_options = replace(effective, execution_mode=mode)
                    runner = VideoRunner(self.models)
                    trial_root = workspace / f"{repetition}-{mode}"
                    trial = {
                        "repetition": repetition,
                        "mode": mode,
                        "warmup": None,
                        "measurement": None,
                    }
                    try:
                        emit(f"Trial {repetition}/{self.benchmark.repeats} {mode}: warm-up")
                        warmup = self._execute(
                            runner,
                            video,
                            trial_root / "warmup",
                            replace(trial_options, max_frames=warmup_limit),
                            cancel,
                        )
                        trial["warmup"] = warmup
                        if warmup["state"] != "completed" or cancel.is_set():
                            state = "cancelled" if cancel.is_set() else warmup["state"]
                        else:
                            emit(f"Trial {repetition}/{self.benchmark.repeats} {mode}: measuring")
                            with ResourceSampler(device, self.benchmark.sample_interval) as sampler:
                                measured = self._execute(
                                    runner,
                                    video,
                                    trial_root / "measured",
                                    trial_options,
                                    cancel,
                                )
                            measured["resources"] = sampler.report()
                            measured["fashion_warmed"] = (
                                warmup["profile"]["stage_seconds"]["fashion"]["count"] > 0
                                if trial_options.fashion_enabled
                                else None
                            )
                            trial["measurement"] = measured
                            state = measured["state"]
                    except Exception as error:
                        trial["error"] = f"{type(error).__name__}: {error}"
                        state = "failed"
                    finally:
                        trials.append(trial)
                        # Do not keep two model runtimes resident during comparisons.
                        del runner
                        gc.collect()
                        if device == "cuda":
                            import torch

                            try:
                                if torch.cuda.is_initialized():
                                    torch.cuda.empty_cache()
                            except Exception as error:
                                trial["cleanup_warning"] = f"CUDA cache cleanup failed: {error}"
                                state = "failed"
                    try:
                        current = video.stat()
                        unchanged = (current.st_size, current.st_mtime_ns) == (
                            initial.st_size,
                            initial.st_mtime_ns,
                        )
                    except OSError:
                        unchanged = False
                    if not unchanged:
                        state = "failed"
                        break
                if state != "completed" or cancel.is_set():
                    break
        try:
            final = video.stat()
            unchanged = unchanged and (initial.st_size, initial.st_mtime_ns) == (
                final.st_size,
                final.st_mtime_ns,
            )
        except OSError:
            unchanged = False
        if not unchanged:
            state = "failed"
        try:
            models_unchanged = detector_info == _file_info(self.models.detector) and (
                not effective.use_reid or reid_info == _file_info(self.models.reid)
            )
        except OSError:
            models_unchanged = False
        if not models_unchanged:
            state = "failed"
        if cancel.is_set() and state == "completed":
            state = "cancelled"
        return {
            "schema_version": 1,
            "created_utc": datetime.now(UTC).isoformat(),
            "state": state,
            "source": {
                "name": video.name,
                "size_bytes": initial.st_size,
                "mtime_ns": initial.st_mtime_ns,
                "metadata_unchanged": unchanged,
            },
            "requested_options": asdict(self.options),
            "resolved_device": device,
            "benchmark_options": asdict(self.benchmark),
            "effective_warmup_frames": warmup_limit,
            "models": {
                "detector_checkpoint": detector_info,
                "reid_checkpoint": reid_info,
                "local_metadata_unchanged": models_unchanged,
                "reid_architecture": self.models.reid_model if effective.use_reid else None,
                "fashion_model": self.models.fashion_model if effective.fashion_enabled else None,
                "fashion_revision": self.models.fashion_revision
                if effective.fashion_enabled
                else None,
            },
            "runtime": _runtime_info(device),
            "benchmark_wall_seconds": perf_counter() - benchmark_started,
            "trials": trials,
            "comparison": summarize_comparison(
                trials,
                self.benchmark.repeats,
                unchanged,
                models_unchanged=models_unchanged,
            ),
            "limitations": [
                "Fresh runtime and warm-up per trial; process and OS caches can persist.",
                "Measurement can include lazy fashion loading if warm-up has no confirmations.",
                "Stage service times can overlap; their sum is not concurrent wall time.",
                "Physical GPU metrics include other processes; CPU/RAM/GPU averages are sampled.",
                "An early decoder end may reflect inaccurate source metadata or decode failure.",
                "No ground truth was supplied; the benchmark does not measure model accuracy.",
            ],
        }
