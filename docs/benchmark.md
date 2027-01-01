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

## FP32 CUDA graph qualification

### Reproduction and scope

Issue #30, PR #31. The fresh reference used commit `7a43e86` and the local artifact
viewer on the same checkout. Windows, i7-13620H (10 cores, 16 logical processors),
16 GB installed RAM, RTX 4050 Laptop GPU (6 GiB), driver 621.14, local PyTorch
2.9.0+cu128. Other GPU classes have no measured results here.

Use the same local checkpoints, FP32, 640 detector size, three ordered workers,
15-frame confirmation and embedding refresh, color attributes, parsing and all file
artifacts. The file tests use AVI/MJPEG at the normal 1280 export width, 960 preview
side and 2 FPS file preview ceiling. The physical webcam uses the dashboard's 30 FPS
preview ceiling and live privacy defaults (metadata retained, images and video off).
Tests run in local headless Chrome with the dashboard visible. Use these three settings
in separate processes for a headless scheduling comparison on the same inputs:

```powershell
$env:DIDBAN_CUDA_GRAPHS = 'off'
uv run --no-sync python -m scripts.benchmark data/video2.mp4 --device cuda --queue-size 8 --max-frames 401 --export --format avi --repeats 3
$env:DIDBAN_CUDA_GRAPHS = 'auto'
uv run --no-sync python -m scripts.benchmark data/video2.mp4 --device cuda --queue-size 8 --max-frames 401 --export --format avi --repeats 3
uv run --no-sync python -m scripts.benchmark data/video2.mp4 --device cuda --queue-size 1 --max-frames 401 --export --format avi --repeats 3
```

For the 720p source use video1.mp4 and 1932 frames. The CLI measures sequential
and threaded runs with warm-up. To reproduce the browser workload, run the dashboard
with the corresponding YAML queue capacity, select AVI and submit each file to EOF
three times. Stop each camera trial after the first poll showing at least 180 frames.
The camera is a changing scene. File order per server was 1440p, webcam, 720p,
with the additional eight-packet graph trials before the optimized series. Thermal
conditions, other processes and clocks were uncontrolled. The baseline and optimized
server each loaded models on the first short trial. No startup or finalization time
is included in processing FPS. Use the runner's monotonic profiler, sample physical
GPU and system metrics at the default two-second interval, deduplicate by sample
number, and follow the Chrome timestamp method above. Record capture timestamps by
frame ID in the benchmark harness only. The display estimate ends on the second
animation callback after JPEG load. Driver buffering and monitor latency are unknown.
A waiting preview request includes the time until a new preview is published.

### Why graph replay

- In a separate PyTorch CPU/CUDA profiler window with three YOLO and three OSNet
  calls, CUDA runtime kernel launches took 126.18 ms of self CPU time (2,232 calls)
  and driver launches 19.48 ms (303 calls). Total self CUDA time was 11.14 ms.
  Device and stream synchronizations consumed 1.66 and 0.60 ms host time.
  CUDA H2D, D2H and D2D copies took 0.217, 0.020 and 0.007 ms device time.
  The 1,173 `aten::empty` calls accounted for 15.66 ms CPU and 98.44 MiB cumulative
  allocations. Allocation volume is distinct from peak resident memory.
- Three isolated ten-input windows measured FP32 eager versus graph forward plus
  host readback. YOLO median wall time fell from 23.84 to 2.18 ms and OSNet from
  55.87 to 1.60 ms. Median CUDA event intervals were 23.85 to 2.20 ms and
  55.89 to 1.62 ms. These intervals include launch gaps. Calling-thread CPU
  time dropped from 20.31 to 3.13 ms and 54.69 to 1.56 ms respectively, with
  coarse Windows thread accounting. All ten input results per model matched
  exactly. CUDA allocator peak across the isolated probes was 135.2 MiB.
- Three additional windows of 30 detections and ten OSNet calls each recorded
  180 Ultralytics synchronizations per window (9.5-42.8 ms host time in total),
  40 H2D calls (17.9-25.5 ms) and 40 D2H calls (8.1-12.8 ms). Host-call
  intervals include waiting for other GPU work. Avoid changing library profiling
  internals for this fraction of overall runtime.
- A 1440p frame copy measured 7.46 ms, and resize plus JPEG at quality 85
  measured 9.64 ms in an isolated ten-frame probe using linear resize. The
  production preview uses area resize. Keep independent render buffers and crop
  ownership. Pinned staging, asynchronous copies and concurrent model streams
  were not justified by the measured transfer times. The existing synchronous
  box and embedding reads are dependencies of ordered CPU decisions.
- The detector runs on every delivered frame. OSNet already gates valid crops
  through the appearance gallery. The short and long sources required 125 and
  496 OSNet calls per run excluding warm-up. ByteTrack and confirmation stay
  ordered. Best crops are copied only on a qualifying score improvement or first
  acceptance. SegFormer and observation storage run once per confirmed person.
  Bursts still block the consumer. Tracking uses the existing crop eligibility and refresh policy. The worker
  count and immediate artifact commits are unchanged. Output verification decodes the entire
  export before publication and ZIP finalization remains synchronous.

### Runtime policy

Only the owned YOLOv8n detector and OSNet x1.0 in FP32 can use replay. Keep a
single shape per adapter. Require at least 4 GiB total and 2 GiB free CUDA memory,
exact equality on three probe tensors and a median replay time below 90% of
eager. These memory thresholds are conservative eligibility checks, not
qualifications of smaller GPUs. Graph setup and comparison synchronize during
preparation. New source geometry can require preparation on the first packet
before downstream work. A mid-session shape change falls back to eager execution.
The input buffer is overwritten and replayed with zeros between sessions.
Use `runtime.models.<adapter>.cuda_graph` to check activation. Set
`DIDBAN_CUDA_GRAPHS=off` before process startup to restore eager inference.
CPU, unsupported graphs and low headroom retain PyTorch eager execution. FP16
remains explicit. ONNX Runtime, TensorRT and OpenVINO were absent and unqualified.

Each default FIFO now holds one waiting packet. Explicit capacities remain
supported. Offline backpressure preserves all frames. Live capture retains the
single pull-based shared slot, ordered timestamps, retry limits and cancellation.
The live report includes `recent_capture_to_result_seconds` for up to 1,024
completed frames, from the capture worker's post-read timestamp to consumer
completion. The Windows monotonic clock here had 15.625 ms resolution.
Live telemetry also reports the latest value in milliseconds. The dashboard
retains lifetime resource means and peaks and up to 1,024 sampling intervals
and service times. Dedicated benchmark timing distributions remain complete.

### End-to-end measurements

The tables give the median of three trial statistics per row. Processing FPS
excludes setup and finalization. Total FPS includes them. Queue time sums mean
residence in the two FIFOs. Latency spans decode start through consumer completion.
Numbers are specific to the tested inputs and system.

| File and configuration | Processing FPS (range) | Total FPS | Chrome FPS | Mean / P50 / P95 / P99 ms | Queue ms | Startup / finish s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1440p30, eager, 8 | 12.83 (11.80-12.94) | 11.46 | 1.63 | 483 / 419 / 1029 / 2185 | 312 | 0.12 / 3.92 |
| 1440p30, replay, 8 | 19.19 (16.42-19.90) | 16.35 | 1.77 | 432 / 236 / 865 / 1924 | 305 | 0.11 / 3.66 |
| 1440p30, replay, 1 | 17.06 (15.43-22.33) | 14.68 | 1.76 | 189 / 161 / 332 / 1804 | 48 | 0.11 / 3.51 |
| 720p25, eager, 8 | 16.54 (16.47-23.72) | 13.98 | 1.81 | 200 / 176 / 495 / 650 | 67 | 0.04 / 22.59 |
| 720p25, replay, 1 | 30.21 (28.29-32.02) | 24.02 | 1.89 | 153 / 146 / 353 / 515 | 58 | 0.05 / 20.05 |

| Configuration | Mean system CPU / GPU | Peak process RSS / physical VRAM MiB | Mean system RAM GiB |
| --- | ---: | ---: | ---: |
| 1440p eager | 35.1% / 21.7% | 1786 / 1840 | 14.60 |
| 1440p replay, 8 | 34.3% / 22.5% | 2015 / 1896 | 13.83 |
| 1440p replay, 1 | 35.0% / 15.9% | 1834 / 1896 | 13.98 |
| 720p eager | 31.7% / 17.4% | 556 / 1840 | 14.37 |
| 720p replay, 1 | 30.2% / 21.1% | 528 / 1904 | 14.14 |
| Webcam eager | 26.0% / 15.0% | 1142 / 1840 | 14.46 |
| Webcam replay | 35.1% / 25.5% | 1123 / 1904 | 13.87 |

- The 1440p ablation gained 49.6% processing FPS from replay at equal queue depth.
  Moving to one waiting packet cost 11.1% of that median rate but lowered P95
  by 61.6% versus replay with eight. Producer blocking increased from 18 to
  27 ms/frame. The smaller queue is the latency and memory tradeoff selected
  here. Use the existing queue override for throughput-oriented deployments.
  The 720p test compared the combined changes only. The first short-file
  startups took 52.8 s eager and 16.8 s replay. These single cold observations
  depend on import and filesystem caches. The resource figures include other
  system load. Peak PyTorch allocation in optimized file trials was about 645 MiB.
- On 1440p the main remaining per-frame costs were detection (58.5 to 32.4 ms,
  including 4.9 ms preprocessing), decoding (18.5 to 21.1), encoding (19.7 to
  20.6), rendering (15.8 to 16.7) and tracking (40.5 to 15.4). OSNet fell
  from 102.2 to 15.3 ms per crop. ByteTrack took 5.3 to 6.5 ms per frame.
  Preview publication cost 40.8 to 42.2 ms per published JPEG. On 720p the
  encoder became the largest regular stage at 21.0 ms, ahead of detection
  at 17.6 ms. Stages overlap. Summing these durations overstates wall time.
- Confirmations cause bursts. On 1440p, six parsing calls averaged 187 ms each
  and storage averaged 102 ms per person with replay. On 720p, 44 parsing calls
  averaged 138 ms and storage took 49 ms per person. Retain the current atomic
  per-person commits. Long export verification and archive work still prevent
  25 FPS total throughput even when the processing loop exceeds 25 FPS.
- All 15 file runs decoded, detected, tracked, processed and verified the full
  source counts with no application skips or abandoned packets. The 401-frame
  input produced 1,827 observations and six confirmed people. The 1,932-frame
  input produced 6,927 observations, 47 anonymous identities and 44 confirmations.
  Normalized person manifests agreed after replacing only the session identifier.
  Selected source frames, boxes, track IDs, confirmation records, clothing
  attributes and all 124 and 800 retained JPG/PNG files respectively matched.
  ZIP CRCs, archived person files, manifest paths and encoded counts passed.
  This measures agreement with FP32 on unlabeled videos. Labeled accuracy,
  generalization and per-frame ID-switch ground truth remain unverified.

### Live measurements

| Chrome workload | Source / captured / analyzed / display FPS | Mean read-to-display ms | Skips / abandoned on stop |
| --- | ---: | ---: | ---: |
| Webcam reference, desktop | 30 / 29.58 / 27.20 / 15.48 | 48.7 | 0 / 3 across three stops |
| Webcam replay, desktop | 30 / 27.88 / 25.67 / 16.13 | 55.4 | 0 / 1 across three stops |
| Loopback RTSP, mobile viewport | 25 / 24.78 / 24.26 / 17.18 | unavailable | 0 / 4 across three stops |
| Webcam, mobile viewport, single longer run | 30 / 29.59 / 29.43 / 16.53 | unavailable | 0 / 1 |

The desktop camera trials varied in content (zero or one confirmed person).
Analyzed throughput regressed 5.6% in that comparison. Mean display age increased
6.7 ms. Median preview request time fell from 64 to 55 ms. The optimized
desktop runs used detailed profiling for short trials. Their decode-to-consumer
P50/P95/P99 were 31/82/104 ms, queue time 0.59 ms and post-read-to-result
P50/P95/P99 were 16/32/64 ms. The reference retained summary timings only.
Camera finalization took 0.10 s before and 0.08 s after. No driver drop
count is available. Application skips exclude work abandoned on explicit stop.

The normal dashboard at 390 x 844 had no horizontal overflow. Three loopback
RTSP sessions processed 154, 155 and 163 frames with three people analyzed
each. Median post-read-to-result P50/P95/P99 were 31/77/577 ms, with 0.21 s
finalization. The physical camera ran 136.5 seconds of processing, 4,018
frames and 2,240 displayed previews, with no people confirmed. The final
1,024 results had 16/32/32 ms P50/P95/P99. Process RSS peaked at 1,504 MiB
and ended at 899 MiB. Finalization took 88 ms. This short stability check
does not establish multi-hour behavior with a growing person gallery.
External RTSP, hardware diversity and sustained crowded live scenes remain open.

A separate populated desktop loopback test streamed the 720p source on repeat
as H.264 at 25 FPS. Over 90.23 s the dashboard captured 24.56 FPS, processed
2,210 frames at 24.49 FPS and displayed 1,593 previews at 17.77 FPS. It recorded
6,583 observations, 58 session identities, 51 analyses, zero application skips
and one abandoned frame on stop. Post-read-to-result mean/P50/P95/P99 for
the last 1,024 frames were 77/47/250/375 ms. Peak process RSS was 1,522 MiB
and the last sample was 1,229 MiB. Cold startup took 27.38 s and finalization
took 1.08 s. The timestamps start after native read. The sender, transport
and receiver may buffer frames before that point. This is a single stability
check, separate from the three short RTSP trials.

### CPU and codec checks

Forced CPU testing on the same laptop used the shared runner, 1440p file,
first 32 frames, full analysis, one-packet queues and AVI export. This is a
benchmark prefix with an unusually dense confirmation burst. After one warm-up
run, set PyTorch intra-op threads to 8, 4, 4, 8, 8, 4 between runs of the
same loaded runtime. All six trials reproduced one another's 168 tracked
observations, six confirmations, normalized manifests and 124 retained images.

| CPU threads | Processing FPS (range) | P50 / P95 / P99 seconds | Queue seconds | CPU / peak RSS MiB |
| --- | ---: | ---: | ---: | ---: |
| 8 | 0.495 (0.491-0.626) | 0.259 / 40.658 / 41.066 | 1.791 | 32.7% / 1543 |
| 4 | 0.527 (0.517-0.581) | 0.260 / 35.751 / 36.022 | 1.767 | 31.3% / 1581 |

The burst cost 5.84 seconds per parser call at four threads, with 1.66 seconds
of tracking per frame. There is no real-time CPU claim. The overlapping ranges
do not justify a process-wide thread override. A separate CUDA probe using the six
actual source crops and three repeats measured 36.78 ms for SegFormer input
preparation and transfer and 74.89 ms for the forward CUDA event interval.
The full parsing stage also resizes logits and extracts masks, colors and attributes.
Low-memory eligibility and fallback are exercised with tests. Physical low-memory
systems, entry-level GPUs and higher-end CUDA devices still require qualification.

A separate FFmpeg 7.1 check decoded the 401-frame input to BGR24, including
host output, conversion and SHA-256 hashing. The three software runs took
37.68, 36.90 and 36.23 s. Three CUDA runs took 34.48, 38.14 and 35.77 s.
The hashes were stable within each backend but differed across backends.
The timing includes hashing 4.4 GB per trial. The difference does not
establish an isolated decoder speedup or equivalent OpenCV pixels. Keep the
current reader. The existing [MP4 encoder probes](PERFORMANCE_OPTIMIZATION.md)
already check NVENC availability and verify exports. Changing codecs during
these AVI comparisons would change the workload.
