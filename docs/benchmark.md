# Benchmarking and profiling

The benchmark runs the same `VideoRunner`, model adapters, tracking, fashion, rendering,
preview and storage code as the dashboard and standalone CLI. Each comparison uses
the same input prefix, resolved device, model checkpoints, detector and tracking
settings, output settings and warm-up policy. No accuracy metric is inferred from
runtime performance.

## Commands

Run from the repository root with the documented local inference environment and
authorized input/model files. Replace `data/authorized-video.mp4` with your own input.

```powershell
# All options.
uv run --no-sync python -m scripts.benchmark --help

# Three paired trials, each with a fresh runtime and 30-frame warm-up prefix.
uv run --no-sync python -m scripts.benchmark data/authorized-video.mp4 --device auto --max-frames 300 --repeats 3

# Compare CUDA with the same output encoder on both modes.
uv run --no-sync python -m scripts.benchmark data/authorized-video.mp4 --device cuda --max-frames 300 --export --format avi --repeats 3

# Controlled synchronized stage measurements. This may change concurrent throughput.
uv run --no-sync python -m scripts.benchmark data/authorized-video.mp4 --device cuda --synchronize-cuda --warmup-frames 30 --max-frames 300 --repeats 3

# CPU, a smaller queue, and explicit ByteTrack-only processing.
uv run --no-sync python -m scripts.benchmark data/authorized-video.mp4 --device cpu --queue-size 2 --no-reid --no-fashion --image-size 320 --sample-interval 0.5
```

The benchmark accepts the shared model/configuration arguments listed in the
[CLI guide](cli.md#argument-reference). It always runs headless and compares both
execution modes. Additional options are `--repeats` (default 3 per mode),
`--warmup-frames` (default 30), `--sample-interval` (default 1 second), and
`--synchronize-cuda` (disabled by default). `--max-frames` defaults to 300 and
limits each measured run. `--export` includes video encoding in both modes.

## Comparison policy

- Trials alternate mode order across repetitions (sequential/threaded, then
  threaded/sequential). Each trial has a fresh runtime, a separate warm-up session
  on the same initial input frames up to the warm-up/measurement limit, then a
  measured session using its warmed model cache. Tracker and buffer state reset for
  each session. The runner is released and unused CUDA allocator cache is cleared
  between trials. Process imports, OS file caches, driver and thermal state can persist;
  cold startup refers to a fresh model runtime in the same process.
- Warm-up startup, processing and finalization are recorded separately. YOLO or other
  lazy initialization can occur at first inference. If clothing analysis never runs
  during warm-up, a measured trial may include lazy SegFormer loading; the report
  flags `fashion_warmed`. Confirmations and stage sample counts reveal when no fashion
  inference actually happened.
- Comparison uses median actual processing FPS per mode. A threaded/sequential speed
  ratio is provided only if all requested trials complete, their measured workload
  counts match, and input/local checkpoint file metadata has remained stable. The
  report identifies an early decoder end or an unequal workload rather than reporting
  a misleading speed comparison. File metadata checks use size and modification time;
  they do not establish a cryptographic content identity.
- `--synchronize-cuda` adds device-wide synchronization before and after detection,
  ReID-enabled tracking and fashion calls. Stage timings remain wall-clock call durations, including
  synchronization after the call. Concurrent GPU work and these barriers can affect
  the sampled timing and throughput. Both modes use the same setting. CUDA is also
  synchronized at processing start and finish to delimit wall throughput. Keep this
  setting identical when comparing reports.

## Metric definitions

| Metric | Definition |
| --- | --- |
| `timing_seconds.startup` | Runner entry to processing start, including source probe, setup and model initialization that occurs before processing. |
| `timing_seconds.model_load` / `model_warmup` | Subcomponents of startup for model construction and synthetic inference warm-up. Compatible cached runs report zero for completed setup work. |
| `timing_seconds.processing` | Wall time from before frame transport starts to after worker joins and completion of outstanding CUDA work. |
| `timing_seconds.finalization` | Encoder close and playback verification, tracking reset, report/ZIP creation and runner return after the processing clock stops. |
| `timing_seconds.total` | Startup, processing and finalization wall time. Trial orchestration, temporary-directory removal and sampler startup/shutdown are outside this clock. |
| `throughput.processing_fps` | Completed frames divided by processing wall seconds. |
| `throughput.total_fps` | Completed frames divided by total runner wall seconds (including setup/finalization). |
| `throughput.render_service_fps` | Render call count divided by summed render call duration; a rendering service rate. |
| `input_fps` | Source video's FPS metadata. |
| `output_playback_fps` | Verified encoded playback rate when exporting; otherwise null. |
| `encoding` | Selected encoder, codec/backend, hardware status, settings, submitted/verified frames, file size, setup, synchronous submission, close and playback verification durations, and fallback diagnostics. Null without export. |
| `displayed_frames` / `display_fps` | Actual OpenCV presentations reported by a live sink and interval-based display rate. These are zero/null in headless benchmarks. |
| `latency_seconds` | Per completed frame, monotonic time from the start of successful decode to completion of processing, including queues, fashion work, encode, and preview/progress/display when applicable. Writer flush and final ZIP creation are separate. |
| `stage_seconds` | Service times per successful stage call. Decode, detection and tracking (including ReID) have frame-level samples. Rendering, encoding and display are measured when required. Fashion and storage have one sample per analyzed confirmed person. Storage includes crop overlay preparation and persistence. Preview counts actual JPEG publications and progress measures progress callbacks. |
| `runtime` / `preview_metrics` | Model construction/warm-up time, active network device/dtype, preview settings and attempted/published/skipped preview frame counts. |

Timing distributions report actual sample `count`, `total`, `mean`, `p50`, `p95`,
`p99`, `min` and `max` using linear interpolation. An empty stage has count and total
zero with null mean/percentiles. Stages run concurrently, so stage totals cannot be
summed into overall wall time. Per-mode rate and trial-P95 summaries describe the
distribution across trials, rather than a pooled distribution of all frame latencies.
The dashboard/CLI processing clock includes encoder selection and submission during
processing, and ends after the pipeline workers join. Encoder close, full playback
verification and archive creation contribute to end-to-end time. The benchmark also
synchronizes outstanding CUDA work at the processing clock boundaries. The encode
stage measures frame submission service time. For standalone FFmpeg this includes
blocking pipe writes and may overlap native encoding, so it is distinct from the
codec's internal per-frame service time.

The standalone CLI uses aggregate profiling for potentially long videos.
Its stage counts, totals, means and frame latency mean are measured without
retaining individual timings or queue wait samples. Detailed percentile and
queue distributions remain available in the benchmark and dashboard terminal
`runtime_profile`. A final retained JPEG is generated even without live demand.

Frame counts are `decoded_frames`, `detected_frames` (successful detector calls),
`tracked_frames`, `frames` (processed annotated frames), `abandoned_frames` (decoded
minus completed), and `skipped_frames` (deliberate frame skips, currently zero).
`dropped_frames` aliases abandoned frames in benchmark reports. An intentional frame
limit is separate from skipping/dropping decoded frames; `source_limit_excluded_frames`
is the estimated unrequested tail from source metadata, or null when unavailable.
`termination_reason` distinguishes a frame limit, cancellation, decoder end, premature
decoder end, no decodable frames, and raised source/decoder/processing failures.
OpenCV can signal either EOF or a decode problem via the same false return. An early
end before the reported count and requested limit fails the trial and prevents a speedup
comparison. `source_frame_count_status` and `source_metadata_warning` describe the
evidence available from the source metadata. A failed trial retains available timing
and count evidence without claiming successful throughput.

### Queue utilization

Each threaded FIFO has a configured packet capacity. Mutation timestamps are recorded
under the queue mutex, so `mean_depth`, `utilization_fraction` (mean depth/capacity),
`full_fraction` and `peak_depth` measure data packet occupancy over the transport's
wall lifetime. Control/end tokens are excluded. Queue residence is enqueue-to-dequeue
time; producer and consumer wait distributions measure elapsed queue-call time over
successful data transfers, including backpressure and lock/scheduling wait. Aborted
producer calls and packets drained during shutdown are counted separately. A sequential
run has no intermediate FIFO metrics.

### Resource measurements

The sampler uses installed `psutil` when present for process CPU use (100% equals one
logical core), system CPU use, process RSS, system RAM used/available/total. For CUDA
trials with an initialized PyTorch runtime, it samples process allocator allocated and
reserved bytes and resets allocator peak counters before measurement. Exact allocator
peaks are distinct from sampled process/system memory values. `nvidia-smi`, when
available, supplies utilization and VRAM used/total for each physical GPU, including
other processes. Physical GPU indices are not assumed to be PyTorch CUDA indices.

Resources report sample counts, arithmetic means and sampled peaks, the requested
interval and actual sample gaps. The sampling thread and GPU driver queries can add
overhead while a trial is running. CPU readings are primed before measurement;
unavailable providers/fields have zero valid samples and null mean/peak, with relevant
warnings. Device-wide utilization is driver-sampled, not an instantaneous per-kernel
or process-specific utilization measurement. Short runs have few samples and limited
precision; increase the input and repetitions for a dependable comparison.

## Report and artifact lifecycle

`--output` defaults to `outputs/benchmarks`. A completed, cancelled or failed benchmark
run produces a versioned `benchmark-<id>.json` report containing settings, input and local
checkpoint metadata, resolved device, installed runtime versions, warm-up/measurement
records per trial, resource statistics, and the comparison summary.
`benchmark_wall_seconds` includes trial orchestration, warm-up, sampling and temporary
session cleanup, and excludes the final benchmark JSON write. Optional video
export is encoded into temporary session directories under the output directory;
benchmark temporary sessions, videos, crop images and masks are removed at the end.
The benchmark report contains no person crop or embedding data. Keep benchmark input
and reports outside Git. Ctrl+C requests cooperative cancellation and retains the
available trial report. Exit codes are 0 for completion, 130 for cancellation, 2 for
invalid arguments, and 1 for runtime failure.
