"""Optional monotonic timing and queue statistics for the shared video runner."""

from collections import deque
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from threading import Lock
from time import monotonic_ns, perf_counter

import numpy as np

STAGES = (
    "decode",
    "detection",
    "tracking",
    "fashion",
    "storage",
    "render",
    "encode",
    "preview",
    "progress",
    "display_wait",
)


def distribution(samples: Sequence[float]) -> dict:
    """Summarize actual samples using linear percentiles; empty fields are unavailable."""
    if not samples:
        return {
            "count": 0,
            "total": 0.0,
            "mean": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "min": None,
            "max": None,
        }
    values = np.asarray(samples, dtype=np.float64)
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return {
        "count": len(values),
        "total": float(values.sum()),
        "mean": float(values.mean()),
        "p50": float(p50),
        "p95": float(p95),
        "p99": float(p99),
        "min": float(values.min()),
        "max": float(values.max()),
    }


class QueueProfile:
    """Integrate data-packet occupancy at exact queue mutation timestamps."""

    def __init__(self, capacity: int, started: float) -> None:
        self.capacity = capacity
        self.started = self._last = started
        self.depth = self.peak = self.enqueued = self.dequeued = self.discarded = 0
        self._area = self._full_seconds = 0.0
        self.ended: float | None = None
        self.residency: list[float] = []
        self.put_wait: list[float] = []
        self.get_wait: list[float] = []
        self.aborted_put_wait: list[float] = []
        self._live_depth = (0, 0)

    def _integrate(self, now: float) -> None:
        elapsed = now - self._last
        self._area += self.depth * elapsed
        if self.depth == self.capacity:
            self._full_seconds += elapsed
        self._last = now

    def push(self, now: float) -> None:
        """Record an enqueue while the transport queue mutex is held."""
        self._integrate(now)
        self.depth += 1
        self.enqueued += 1
        self.peak = max(self.peak, self.depth)
        self._live_depth = (self.depth, self.peak)

    def pop(self, now: float, enqueued_at: float, *, discarded: bool = False) -> None:
        """Record a dequeue or shutdown drain under the queue mutex."""
        self._integrate(now)
        self.depth -= 1
        if discarded:
            self.discarded += 1
        else:
            self.dequeued += 1
            self.residency.append(now - enqueued_at)
        self._live_depth = (self.depth, self.peak)

    def live(self) -> dict:
        """Return the latest published occupancy without locking the transport."""
        depth, peak = self._live_depth
        return {"depth": depth, "peak_depth": peak, "capacity": self.capacity}

    def finish(self, now: float) -> None:
        """Close the occupancy integration after both worker threads and drains finish."""
        self._integrate(now)
        self.ended = now

    def report(self) -> dict:
        """Return time-weighted utilization and per-packet waits after transport shutdown."""
        duration = self.ended - self.started if self.ended is not None else 0.0
        mean = self._area / duration if duration > 0 else None
        return {
            "capacity": self.capacity,
            "observed_seconds": duration,
            "peak_depth": self.peak,
            "mean_depth": mean,
            "utilization_fraction": mean / self.capacity if mean is not None else None,
            "full_fraction": self._full_seconds / duration if duration > 0 else None,
            "final_depth": self.depth,
            "enqueued": self.enqueued,
            "dequeued": self.dequeued,
            "drained_on_shutdown": self.discarded,
            "residence_seconds": distribution(self.residency),
            "producer_wait_seconds": distribution(self.put_wait),
            "consumer_wait_seconds": distribution(self.get_wait),
            "aborted_producer_wait_seconds": distribution(self.aborted_put_wait),
        }


class RunProfiler:
    """Collect per-stage service times and decode-to-completion latency for one run."""

    def __init__(self, *, synchronize_cuda: bool = False, detailed: bool = True) -> None:
        self.synchronize_cuda = synchronize_cuda
        self.detailed = detailed
        self.device: str | None = None
        self.started: float | None = None
        self.processing_started: float | None = None
        self.processing_ended: float | None = None
        self.ended: float | None = None
        self.failure_stage: str | None = None
        self.model_load_seconds = 0.0
        self.model_warmup_seconds = 0.0
        self._lock = Lock()
        self._samples: dict[str, list[float]] = {stage: [] for stage in STAGES}
        self._counts = dict.fromkeys(STAGES, 0)
        self._totals = dict.fromkeys(STAGES, 0.0)
        self._latency_total = 0.0
        self._latency_count = 0
        self._latency_last = 0.0
        self._inflight: dict[int, float] = {}
        self._captures: dict[int, int] = {}
        self._recent_results: deque[float] = deque(maxlen=1024)
        self._latencies: list[float] = []
        self.queues: dict[str, QueueProfile] = {}

    def begin(self) -> None:
        """Start trial wall time before runner setup."""
        if self.started is not None:
            raise RuntimeError("A profiler belongs to a single processing run")
        self.started = perf_counter()

    def _synchronize(self) -> None:
        if self.device == "cuda":
            import torch

            torch.cuda.synchronize()

    def begin_processing(self, device: str) -> None:
        """Start the processing clock after setup and outstanding setup GPU work."""
        self.device = device
        self._synchronize()
        self.processing_started = perf_counter()

    def end_processing(self) -> None:
        """Stop processing time after all stages have joined and CUDA work completes."""
        self._synchronize()
        self.processing_ended = perf_counter()

    def finish(self) -> None:
        """Record total wall time, including cleanup and artifact finalization."""
        self.ended = perf_counter()

    def fail(self, stage: str) -> None:
        """Preserve the first measured stage that raised an exception."""
        with self._lock:
            if self.failure_stage is None:
                self.failure_stage = stage

    @contextmanager
    def measure(self, stage: str, *, inference: bool = False) -> Iterator[None]:
        """Record successful calls; optionally synchronize CUDA around inference calls."""
        sync = inference and self.synchronize_cuda
        try:
            if sync:
                self._synchronize()
            start = perf_counter()
            yield
            if sync:
                self._synchronize()
        except BaseException:
            self.fail(stage)
            raise
        else:
            elapsed = perf_counter() - start
            with self._lock:
                if self.detailed:
                    self._samples[stage].append(elapsed)
                self._counts[stage] += 1
                self._totals[stage] += elapsed

    def decoded(self, frame_id: int, started: float) -> None:
        """Start frame latency at the beginning of a successful decode call."""
        now = perf_counter()
        with self._lock:
            if self.detailed:
                self._samples["decode"].append(now - started)
            self._counts["decode"] += 1
            self._totals["decode"] += now - started
            self._inflight[frame_id] = started

    def captured(self, frame_id: int, timestamp_ns: int) -> None:
        """Associate native read completion with an in-flight live packet."""
        with self._lock:
            self._captures[frame_id] = timestamp_ns

    def completed(self, frame_id: int) -> None:
        """Match a completed frame with its own decode timestamp, regardless of thread."""
        now = perf_counter()
        with self._lock:
            elapsed = now - self._inflight.pop(frame_id)
            captured = self._captures.pop(frame_id, None)
            if captured is not None:
                self._recent_results.append((monotonic_ns() - captured) / 1e9)
            if self.detailed:
                self._latencies.append(elapsed)
            self._latency_count += 1
            self._latency_last = elapsed
            self._latency_total += elapsed

    def queue(self, name: str, capacity: int) -> QueueProfile:
        """Create a queue profile before its worker threads start."""
        profile = QueueProfile(capacity, perf_counter())
        with self._lock:
            self.queues[name] = profile
        return profile

    def live(self) -> dict:
        """Read constant-size host timings and queue occupancy during processing."""
        with self._lock:
            stages = {
                name: {
                    "calls": count,
                    "mean_ms": self._totals[name] * 1000 / count if count else None,
                }
                for name, count in self._counts.items()
            }
            count = self._latency_count
            return {
                "wall_seconds": (self.ended or perf_counter()) - self.started
                if self.started is not None
                else None,
                "latency_mean_ms": self._latency_total * 1000 / count if count else None,
                "latency_last_ms": self._latency_last * 1000 if count else None,
                "latency_frames": count,
                "capture_to_result_last_ms": (
                    self._recent_results[-1] * 1000 if self._recent_results else None
                ),
                "failure_stage": self.failure_stage,
                "stages": stages,
                "queues": {name: queue.live() for name, queue in self.queues.items()},
                "cuda_synchronized": self.device == "cuda" and self.synchronize_cuda,
            }

    def report(self) -> dict:
        """Return run metrics after finish; incomplete phase durations remain unavailable."""
        total = (
            self.ended - self.started
            if self.started is not None and self.ended is not None
            else None
        )
        startup = (
            self.processing_started - self.started if self.processing_started is not None else total
        )
        processing = (
            self.processing_ended - self.processing_started
            if self.processing_ended is not None
            else None
        )
        finalization = (
            self.ended - self.processing_ended
            if self.ended is not None and self.processing_ended is not None
            else None
        )
        frames = self._latency_count

        def summarize(values: list[float], count: int, total: float) -> dict:
            if self.detailed:
                return distribution(values)
            return {
                **distribution([]),
                "count": count,
                "total": total,
                "mean": total / count if count else None,
            }

        rendered = summarize(
            self._samples["render"], self._counts["render"], self._totals["render"]
        )
        return {
            "timing_seconds": {
                "startup": startup,
                "model_load": self.model_load_seconds,
                "model_warmup": self.model_warmup_seconds,
                "processing": processing,
                "finalization": finalization,
                "total": total,
            },
            "throughput": {
                "processing_fps": frames / processing if processing else None,
                "total_fps": frames / total if total else None,
                "render_service_fps": rendered["count"] / rendered["total"]
                if rendered["total"]
                else None,
            },
            "latency_seconds": summarize(self._latencies, frames, self._latency_total),
            "recent_capture_to_result_seconds": distribution(list(self._recent_results)),
            "stage_seconds": {
                name: summarize(values, self._counts[name], self._totals[name])
                for name, values in self._samples.items()
            },
            "queues": {name: queue.report() for name, queue in self.queues.items()},
            "frame_counts": {
                "decoded": self._counts["decode"],
                "detected": self._counts["detection"],
                "tracked": self._counts["tracking"],
                "processed": frames,
                "abandoned": len(self._inflight),
            },
            "cuda_stage_synchronization": self.device == "cuda" and self.synchronize_cuda,
            "detailed_samples": self.detailed,
            "failure_stage": self.failure_stage,
        }
