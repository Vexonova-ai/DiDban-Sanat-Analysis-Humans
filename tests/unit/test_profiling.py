"""Deterministic timing summaries, occupancy integration, and optional resource metrics."""

import sys

import pytest

from src.pipeline.benchmark import summarize_comparison
from src.pipeline.profiling import QueueProfile, RunProfiler, distribution
from src.pipeline.resources import ResourceSampler, parse_gpu_sample


def test_live_latency_matches_capture_by_frame_and_bounds_history(monkeypatch):
    profiler = RunProfiler(detailed=False)
    monkeypatch.setattr("src.pipeline.profiling.monotonic_ns", lambda: 2_000_000_000)
    assert profiler.live()["capture_to_result_last_ms"] is None
    profiler.captured(0, 0)
    for index in range(1, 1030):
        profiler.decoded(index, 0.0)
        profiler.captured(index, 1_950_000_000)
        profiler.completed(index)
    # A pending frame at cancellation must not appear in the completed window.
    assert profiler.live()["capture_to_result_last_ms"] == 50
    recent = profiler.report()["recent_capture_to_result_seconds"]
    assert recent["count"] == 1024 and recent["p99"] == 0.05


def test_distribution_linear_percentiles_and_empty_samples():
    values = distribution([1.0, 2.0, 3.0, 4.0])
    assert values["count"] == 4 and values["total"] == 10
    assert values["mean"] == values["p50"] == 2.5
    assert values["p95"] == pytest.approx(3.85)
    assert values["p99"] == pytest.approx(3.97)
    assert distribution([])["p50"] is None and distribution([])["count"] == 0


def test_summary_profiler_keeps_real_counts_and_totals_without_frame_samples():
    from time import perf_counter

    profiler = RunProfiler(detailed=False)
    profiler.begin()
    profiler.begin_processing("cpu")
    for frame_id in range(3):
        profiler.decoded(frame_id, perf_counter())
        with profiler.measure("detection"):
            pass
        profiler.completed(frame_id)
    profiler.end_processing()
    profiler.finish()
    report = profiler.report()
    assert report["frame_counts"]["decoded"] == report["frame_counts"]["processed"] == 3
    assert report["stage_seconds"]["detection"]["count"] == 3
    assert report["stage_seconds"]["detection"]["mean"] is not None
    assert report["stage_seconds"]["detection"]["p95"] is None
    assert report["latency_seconds"]["count"] == 3
    assert profiler.live()["latency_frames"] == 3
    assert not profiler._latencies and all(not samples for samples in profiler._samples.values())


def test_queue_time_weighted_occupancy_and_shutdown_drain():
    queue = QueueProfile(2, 0.0)
    queue.push(1.0)
    queue.push(2.0)
    assert queue.live() == {"depth": 2, "peak_depth": 2, "capacity": 2}
    queue.pop(4.0, 1.0)
    queue.pop(5.0, 2.0, discarded=True)
    queue.finish(6.0)
    assert queue.live() == {"depth": 0, "peak_depth": 2, "capacity": 2}
    report = queue.report()
    assert report["peak_depth"] == 2 and report["final_depth"] == 0
    assert report["mean_depth"] == 1 and report["utilization_fraction"] == 0.5
    assert report["full_fraction"] == pytest.approx(2 / 6)
    assert report["enqueued"] == 2 and report["dequeued"] == report["drained_on_shutdown"] == 1
    assert report["residence_seconds"]["count"] == 1
    assert report["residence_seconds"]["mean"] == 3


def test_gpu_sample_parser_preserves_unavailable_driver_fields():
    devices = parse_gpu_sample("0, GPU A, 75, 512, 8192\n1, GPU B, N/A, [N/A], 4096\n")
    assert devices[0]["utilization_percent"] == 75
    assert devices[0]["vram_used_bytes"] == 512 * 1024**2
    assert devices[1]["utilization_percent"] is None
    assert devices[1]["vram_used_bytes"] is None
    assert devices[1]["vram_total_bytes"] == 4096 * 1024**2


def test_resource_sampler_gracefully_reports_missing_optional_providers(monkeypatch):
    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setattr("src.pipeline.resources.shutil.which", lambda _: None)
    with ResourceSampler("cpu", 0.01) as sampler:
        pass
    info = sampler.report()
    assert sampler.latest()["metrics"]["process_rss_bytes"] is None
    assert sampler.latest()["physical_gpus"] == []
    assert info["sample_count"] >= 2 and not info["psutil_available"]
    assert info["metrics"]["process_rss_bytes"]["mean"] is None
    assert info["metrics"]["system_cpu_percent"]["count"] == 0
    assert info["physical_gpus"] == {} and info["physical_gpu_source"] is None
    assert info["torch_cuda_allocator"]["peak_allocated_bytes"] is None


def test_dashboard_sampling_bounds_timing_history_but_preserves_lifetime_metrics(monkeypatch):
    sampler = ResourceSampler("auto", wait_for_first=False)
    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setattr(sampler, "_smi", "nvidia-smi")
    from types import SimpleNamespace

    def gpu(*args, **kwargs):
        percent = 100 if sampler._count == 1 else 0
        return SimpleNamespace(stdout=f"0, GPU, {percent}, 512, 4096\n")

    monkeypatch.setattr("src.pipeline.resources.subprocess.run", gpu)
    monkeypatch.setattr(sampler._stop, "wait", lambda _: sampler._count >= 1100)
    sampler._sample_loop()
    report = sampler.report()
    assert sampler.latest()["sample_count"] == report["sample_count"] == 1100
    assert report["sample_gap_seconds"]["count"] == 1024
    assert report["sample_service_seconds"]["count"] == 1024
    assert report["physical_gpus"]["0"]["metrics"]["utilization_percent"] == {
        "count": 1100,
        "mean": 100 / 1100,
        "peak": 100,
    }


def _trial(mode, rate, frames=10):
    counts = dict(
        frames=frames,
        decoded_frames=frames,
        detected_frames=frames,
        tracked_frames=frames,
        abandoned_frames=0,
        skipped_frames=0,
        people=0,
        confirmed=0,
        tracked_observations=0,
        input_fps=30,
    )
    return {
        "mode": mode,
        "measurement": {
            "state": "completed",
            "termination_reason": "frame_limit",
            **counts,
            "profile": {
                "frame_counts": {
                    "decoded": frames,
                    "detected": frames,
                    "tracked": frames,
                    "processed": frames,
                    "abandoned": 0,
                },
                "throughput": {"processing_fps": rate, "total_fps": rate / 2},
                "latency_seconds": {"p95": 0.2},
            },
        },
    }


def test_comparison_withholds_ratio_for_mixed_graph_and_eager_trials():
    trials = [_trial("sequential", 10), _trial("threaded", 20)]
    for trial in trials:
        trial["measurement"]["runtime"] = {"models": {"detection": {"cuda_graph": True}}}
    assert summarize_comparison(trials, 1, True)["eligible"]
    trials[1]["measurement"]["runtime"]["models"]["detection"]["cuda_graph"] = False
    assert not summarize_comparison(trials, 1, True)["eligible"]


def test_comparison_uses_medians_and_rejects_mismatched_workloads():
    trials = [
        _trial("sequential", 10),
        _trial("threaded", 20),
        _trial("threaded", 24),
        _trial("sequential", 12),
    ]
    report = summarize_comparison(trials, 2, True)
    assert report["eligible"] and report["threaded_speedup_ratio"] == 2
    trials[-1] = _trial("sequential", 12, frames=9)
    report = summarize_comparison(trials, 2, True)
    assert not report["eligible"] and report["threaded_speedup_ratio"] is None
    assert not summarize_comparison(trials[:2], 2, True)["eligible"]
    assert not summarize_comparison(trials[:2], 1, False)["eligible"]
    assert not summarize_comparison(trials[:2], 1, True, models_unchanged=False)["eligible"]
