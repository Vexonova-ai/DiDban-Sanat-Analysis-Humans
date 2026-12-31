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

## Live preview and detector precision qualification

Issue #30 uses the consolidated candidate at `bb91ebc` as the baseline. All
measurements used the same local RTX 4050 Laptop GPU, CUDA PyTorch 2.9.0,
YOLOv8n at 640, OSNet and cached SegFormer weights, and three ordered stages.
The dashboard and pipeline ran on Windows with Python 3.12.

### Method

Use the same local video and camera for each build. Start the dashboard with
`uv run --no-sync python -m scripts.dashboard`. Use an isolated output directory.
For each configuration run a 60-frame warm-up, then three successive trials
on the same server. Exclude the warm-up. The local comparison harness in
ignored outputs timed the existing runner and captured its detailed profiler
report at return. No user media or run outputs are tracked.

- For file trials select CUDA, Full Export, AVI, 1280 output width, preview at
  960 and 2 FPS, 300 frames, crops, masks, overlays and final preview enabled.
  Use the same 2560 by 1440 source with 401 frames at 30 FPS. The limit covers
  ten seconds of a 13.37-second video and excludes 101 frames by request.
  Repeat with FP16 selected for detection only. The remaining stages use FP32.
- For live trials select local camera 0, CUDA, 180 frames, 640 preview side,
  all media retention off, and a 2 FPS ceiling. Repeat on the candidate with
  a 30 FPS ceiling. The camera scene and device clocks vary between trials.
  The three live groups saw 0–1 confirmed people per trial. One preliminary
  camera open timed out. The benchmark harness subsequently confined its
  heavy model imports to the parent process on Windows.
- Record load events on the Chrome preview image and match the returned
  source frame ID to the capture worker's monotonic timestamp immediately
  after OpenCV read. Convert to the local wall clock in the reader and
  sample the browser clock on the second animation callback after image load.
  This estimates read completion to a browser paint opportunity. Camera
  exposure, driver buffering and physical panel delay are outside this metric.
  Preview FPS uses the intervals between these callbacks. Inspect the resource
  timing entries for JSON and JPEG requests. Sample dashboard resource
  snapshots every 500 ms and deduplicate by sampler sequence number.
- Values below are medians of three trial statistics. Pipeline latency spans
  the start of decode through consumer completion. Queue time sums the two
  mean packet residence times per trial. Processing FPS excludes startup and
  finalization. All measured file exports played at 30 FPS. All 15 measured
  runs completed with zero application skips or abandoned frames.

| Workload | Processing FPS | Chrome FPS | Mean display age ms | Pipeline mean / P50 / P95 / P99 ms | Queue ms |
| --- | ---: | ---: | ---: | --- | ---: |
| Baseline file | 11.33 | 1.43 | — | 546 / 499 / 1330 / 2033 | 357.83 |
| FP32 file | 12.49 | 1.54 | — | 572 / 518 / 1467 / 1999 | 395.75 |
| FP16 detector file | 13.23 | 1.46 | — | 531 / 459 / 1512 / 2221 | 359.71 |
| Baseline camera, 2 FPS cap | 27.67 | 1.79 | 194 | 38 / 21 / 104 / 117 | 0.28 |
| FP32 camera, 2 FPS cap | 21.22 | 1.85 | 120 | 59 / 43 / 135 / 382 | 3.17 |
| FP32 camera, 30 FPS cap | 20.36 | 18.26 | 76 | 52 / 48 / 90 / 275 | 1.46 |

| Workload | Mean system CPU | Mean physical GPU | Peak physical VRAM MiB | Peak process RSS MiB |
| --- | ---: | ---: | ---: | ---: |
| Baseline file | 34.6% | 19.1% | 1950 | 1883 |
| FP32 file | 31.6% | 25.2% | 1952 | 1963 |
| FP16 detector file | 35.4% | 22.2% | 1966 | 1314 |
| Baseline camera | 23.9% | 10.4% | 1950 | 941 |
| FP32 camera, 2 FPS cap | 35.1% | 22.4% | 1985 | 678 |
| FP32 camera, 30 FPS cap | 28.7% | 24.0% | 1954 | 1537 |

### Findings and decisions

- The old viewer fetched JPEGs after status polls at 500 ms intervals.
  Physical webcam JPEG generation took about 1 ms at baseline. With the new
  one-request-at-a-time wait for a newer frame, the fast runs delivered
  109–179 previews per 180 frames, averaging roughly 33 KB per JPEG in
  the median trial. The browser reached 15.58–21.67 FPS and mean display
  age ranged from 68 to 85 ms. Measured live processing throughput decreased.
  Host-observed camera YOLO inference rose from 7.7 to 31.4 ms per call.
  The timing variation prevents attributing that change to one code change.
  The cap of one waiting packet per live queue limits backlog during stalls.
  The existing pull-based shared capture slot and ordered tracker remain intact.
- Offline baseline decode averaged 16.7 ms and detection 68.4 ms per frame,
  including 4.8 ms predictor preprocessing and 38.9 ms host-observed forward
  calls. The 50.3 ms tracking stage included 5.5 ms ByteTrack updates and
  110 OSNet calls at 111.7 ms per call across 300 frames. There were six
  SegFormer calls at 206 ms each. Overlapping stage durations cannot be added
  to infer throughput. Queue residency dominates file latency. Removing an
  unnecessary owned-model frame copy saved a measured 1.9–2.0 ms of isolated
  copy work per frame. Injected adapters still receive independent images.
- A separate instrumented diagnostic used 15 warm-up frames and three windows
  of 30 detections and 10 OSNet calls. Each window recorded 180 Ultralytics
  synchronization calls (8–28 ms total), 40 observed host-to-device calls
  (18–30 ms) and 40 device-to-host calls (5–10 ms). These are host call times
  including waits. The application already transfers boxes in one batch and
  uses inference mode for ReID and parsing. Model warm-up is cached by
  device and precision. No global CUDA synchronization was added.
- Rendering averaged 15.3 ms, AVI submission 20.5 ms and preview JPEG work
  41.2 ms per publication at baseline. Six storage calls at about 107 ms each
  consumed around 2.4% of baseline processing time. The archive is assembled
  once during finalization. Retain synchronous observation commits and existing
  rollback guarantees. No sustained disk backlog was established.
- All FP32 trials reproduced six person records, 1,617 tracked observations
  and all 124 retained JPG/PNG files byte for byte. ZIP integrity and manifest
  entries passed. FP16 preserved IDs and selected source frames, with mean
  source-aligned box IoU 0.991 and mean class-mask IoU 0.880 over 53 masks
  (minimum 0.254). Two shoe attributes changed. Keep FP32 for reference
  outputs. These are agreement checks on unlabeled footage.
- The offline 30 FPS target remains open. Further work needs a longer
  controlled soak, comparable camera content, GPU kernel traces and labeled
  accuracy evaluation. This run did not qualify external RTSP or HTTPS sources.
