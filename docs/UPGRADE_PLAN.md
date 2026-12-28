# Human analytics upgrade roadmap

## Scope and baseline

This upgrade builds on the implementation in `develop` at `29a9ed2` (merge of PR 15).
Phase 0 is an audit and planning checkpoint. Subsequent phases require separate
authorization. Preserve working modules, exact shared schema fields and ABC signatures,
module ownership, and Windows support. Use Python 3.12 and uv, retaining PyTorch 2.9.0
and torchvision 0.24.0 with the guarded installation procedure in [the development
guide](development_guide.md). Keep weights, input video, personal paths, embeddings,
credentials, and generated artifacts outside Git. No facial recognition, demographic
inference, real-world identification, or persistent cross-video identities are in scope.

## Phase 0 findings

| Area | Current implementation | Gap or risk |
| --- | --- | --- |
| Detection | `VideoReader`, `FramePreprocessor`, `PersonDetector`, `PersonCropper`, `DetectionStage`; local YOLOv8n, person-only, 640 input size, 0.1 confidence, original-frame crops. | Repeated validation, whole-frame copy and per-box GPU-to-CPU access merit profiling. Current runner assumes constant-rate video. |
| Tracking | ByteTrack from `trackers`, OSNet (`torchreid`), `IdentityManager`, and ordered `TrackingStage`; gallery refresh defaults to 15 frames and stale identities expire. | ID stability and appearance thresholds require labeled evaluation. Unknown low-quality tracks are withheld; readiness requires OSNet, with no explicit degraded mode. |
| Buffer | `PersonBuffer(required=15, ttl_seconds=30, max_pending=256)` confirms once per session after distinct, valid, potentially nonconsecutive observations. `QualitySelector` chooses the best crop. | Runner constructs defaults directly. Pending crops can consume substantial memory and quality scoring is repeated. Completeness and accuracy are unverified. |
| Fashion | Cached SegFormer B2 with pinned revision, crop-sized Boolean masks, per-category presence and crop-area coverage, optional masked HSV color estimation. ReID and fashion already use `torch.inference_mode()`. | Lazy first fashion inference adds startup latency. Clothing colors and region quality are heuristic. No configurable refresh policy, category aggregates, or CSV output. |
| Pipeline | `VideoRunner` and `staged_frames` run detection, tracking, and fashion/storage/rendering in three threads with two FIFO queues of eight packets. Models are reused by device; tracking state is fresh per run. | Queue capacity is fixed in runner and limits packets, not bytes. No comparable sequential mode or queue metrics. Thread lifecycle has edge cases to test. |
| Storage | PNG masks, session JSONL, report JSON, selected source and overlay JPEGs, VP8 WebM and ZIP; renderer validates frame IDs and mask dimensions. | Crops are always retained by dashboard runner. Output integrity after mid-run failure, retention rules, CSV and aggregates need work. Renderer uses a green union overlay and only a person ID label. |
| Dashboard | Loopback-only stdlib `ThreadingHTTPServer`, streamed uploads (512 MiB limit), session cookie/origin checks, one job, cooperative cancel, range requests, status polling and responsive dark HTML. | In-place preview filename replacement conflicts with HTTP readers on Windows. Status contains full results; polling can repeat JPEG requests and rebuild gallery on growth. Uploads and job registries persist without a retention policy. |
| Entry points | `scripts.dashboard`, `scripts.check_tracking`, `scripts.check_fashion`, `scripts.check_environment`, Windows launcher. | `check_tracking` duplicates sequential orchestration and writes AVI; it lacks shared-runner controls, optional output, live display and benchmarking. |
| Config and tests | `configs/pipeline.yaml` declares defaults; `RunOptions` validates device, frame limit and output width. CI runs lightweight locked dependencies, pytest and Ruff. | YAML is only exercised by a test, with runtime settings duplicated in constructors. Coverage gate measures `src.core` only. CI currently runs Ubuntu; Windows and real model tests need explicit coverage. |

The README, architecture, development guide, and model registry include older bootstrap
descriptions, including claims that implementation is absent or workers are future work.
The current source and the more recent [dashboard documentation](dashboard.md) establish
the implemented behavior. Broad documentation reconciliation belongs to Phase 8.

### Preview failure investigation starting point

`VideoRunner.run` in `src/pipeline/video_runner.py` writes `preview-next.jpg` via OpenCV
and calls `Path.replace(root / "preview.jpg")` on the first frame, every fifth frame, and
when a person is confirmed. `DashboardHandler._file` in `src/pipeline/dashboard.py`
stats the same destination and holds an open binary file while streaming its HTTP
response. `dashboard.html` polls once per second and resets the live image URL using
the progress frame number even when the preview has not changed. On Windows, an open
reader without delete sharing can prevent replacement. This is a credible explanation
for the reported `WinError 5`, and the separate stat/open operations can also race.
The whole job currently fails when preview write or replacement raises an exception.
No live concurrency reproduction was attempted in Phase 0. Existing synthetic runner
tests execute without simultaneous HTTP reads of the preview.

### Performance hypotheses

- Full-resolution frame copies, detector crops, tracker crops, and up to 15 retained
  observations per pending person can multiply RAM use. Profile frame sizes, queue
  occupancy, copy costs, crop scoring, and memory over time before changing ownership.
- Per-box `.item()` and `.cpu()` conversions may synchronize CUDA repeatedly. OSNet
  extracts individual embeddings, and both inference stages share the GPU. Measure
  transfer and contention costs before batching or enabling lower precision.
- VP8 encoding, image resize, preview JPEG disk I/O, mask PNG encoding, and final ZIP
  creation are synchronous in the consuming path. Output settings affect throughput.
- The status callback deep-copies the accumulated gallery under a lock. Poll responses
  retransmit it, and browser preview requests may occur even when the frame is unchanged.
- Current stage `perf_counter` totals overlap, exclude some decoding/preview/export
  work, and do not account explicitly for GPU asynchronous execution. The elapsed
  processing clock excludes eager model setup and archive creation but includes lazy
  SegFormer loading. The existing evaluator's summed-duration FPS is sequential only.
  Prior measurements in dashboard.md differ by output width/cache state and cannot
  establish a threading speedup.
- Worker protection and joins already exist. Test a producer closing with an exception
  after publishing end-of-stream, early consumer exit, partial worker startup, full
  queues, cancellation and repeated runs. Error publication near teardown and native
  operations that do not return promptly are particular lifecycle risks.

## Shared design and acceptance invariants

```mermaid
flowchart LR
    Input[Video source] --> D[Decode and YOLO]
    D --> Q1[Bounded FIFO]
    Q1 --> T[ByteTrack, OSNet, identity, buffer]
    T --> Q2[Bounded FIFO]
    Q2 --> F[SegFormer, rendering, storage]
    F --> O[Session results and metrics]
    F --> P[Latest preview or live frame]
    O --> UI[Dashboard / CLI / benchmark]
    P --> UI
```

- Keep ordered frame IDs, monotonic timestamps, BGR uint8 images, original exclusive
  `xyxy` boxes, and crop-sized Boolean masks as defined in [data contracts](data_contract.md).
  Ownership transfers at FIFO boundaries. Keep copying where necessary for independent
  lifetimes and validate any optimization with mutation and alignment tests.
- Session initialization/reset isolates tracker, appearance embeddings, buffer, outputs,
  and counters. Cache only inference models and configuration compatible with the runtime.
- One shared runner exposes a validated options layer and callbacks/sinks for progress,
  rendering, preview and results. Sequential and threaded execution use the same stage
  methods. Add runtime settings using compatible defaults and keep core ABCs/schemas intact.
- Report anonymous session identities, confirmation counts, category presence and coverage
  with explicit denominators and source-frame provenance. Current segmentation requires an
  exact frame match; historical attributes may carry a source frame/time as separate data.
- Preserve existing dashboard commands and artifact compatibility where practical. Keep
  dependencies minimal, local inference offline by default, and failures visible.

## Phase 1 - Windows preview reliability

**Ownership:** pipeline/dashboard integration.

1. Reproduce the access-denied race on Windows using a synthetic file and concurrent
   reader, then exercise the actual HTTP path during processing.
2. Introduce a thread-safe latest-only JPEG store. Encode using `cv2.imencode`, publish
   immutable bytes with job/frame/version metadata, and snapshot under a short lock.
   Serve bytes outside the lock via the existing authenticated artifact route. Bound
   memory across jobs through explicit lifecycle/eviction and preserve compatible status
   fields. Avoid per-update disk files and retry loops on a contested destination.
3. Ensure a slow/disconnected reader cannot hold the producer lock. Handle no-preview,
   encode failure, terminal states, refresh/repeat runs, cancellation and cleanup. Decide
   and document whether final preview belongs in the archive and how long it remains available.
4. Add concurrent GET/publish and lifecycle regression tests, including Windows behavior,
   valid JPEG content, no stale cross-job previews, and successful video/report export.

**Exit:** reliable upload, preview, completion, cancellation and restart with a bounded
preview footprint and no recurring file replacements or unhandled preview race.

## Phase 2 - Pipeline performance and architecture

**Ownership:** integration with detection, tracking/buffer and fashion owners.

1. Centralize validated configuration and connect existing YAML defaults to runtime
   options where appropriate. Preserve caller defaults. Configure queue size, detector
   settings, confirmation count, buffer TTL/quality, ReID refresh, and fashion cadence.
2. Keep the two FIFO queues and three ordered stages. Make startup, end-of-stream,
   cancellation, exception propagation and joining deterministic, even under backpressure.
   Define decoded, processed, abandoned and intentionally skipped frame accounting.
3. Resolve and report actual device consistently, preserve cache reuse, and keep model
   state private to its stage. Review YOLO inference context and existing ReID/SegFormer
   inference mode. Use FP32 baseline; make FP16 an opt-in only after CUDA compatibility,
   numerical/output comparison and performance validation. Support explicit CPU/CUDA.
4. Profile copy/transfer hotspots and reduce safe redundant work. Optimize crop scoring,
   buffering and ReID extraction only while preserving ownership and tracking semantics.
   If OSNet is unavailable, design explicit ByteTrack-only anonymous tracking with a
   clear status and isolated IDs; never silently substitute fake embeddings.
5. Preserve distinct valid-observation confirmation (default 15), expiration and one
   first confirmation per identity. Default fashion inference to the confirmed source
   crop; any periodic refresh is explicit and must use its own actual source frame.
   If detection cadence changes, define tracker advancement and counting semantics.

**Exit:** parity on ordered synthetic integration, bounded queues and crop retention,
reliable shutdown and repeated-run isolation, clear devices/options and no duplicate
confirmation or unlabelled stale results.

## Phase 3 - Standalone CLI and OpenCV visualization

**Ownership:** integration, with rendering support from storage owner.

1. Add a documented CLI using the shared runner and options. Preserve or migrate the
   existing sequential smoke script as a compatibility entry point without duplicated
   model orchestration. Support video input, weights, device, configuration and limits.
2. Provide headless mode, optional annotated export, and optional OpenCV display with
   pause, resume, and exit. Keep GUI events on an appropriate owning thread, with a
   cooperative pipeline pause and orderly cancellation. Do not block headless runs on GUI.
3. Render bounding boxes, tracker and anonymous person IDs, correctly aligned clothing
   overlays, frame progress and actual processing FPS. Separate display/playback controls
   from processing throughput. Make export codec/path errors actionable.

**Exit:** CLI help, invalid-input behavior, headless and annotated output tests, and
Windows live visualization smoke check using synthetic or authorized footage.

## Phase 4 - Benchmarking and profiling

**Ownership:** integration and storage/evaluation.

1. Implement common instrumentation and a benchmark entry point with sequential and
   threaded modes sharing the same stages. Compare identical source frames, model,
   device, precision, thresholds, cadence, output settings and warm-up policy. Repeat
   runs; report cold startup, warm-up, processing, finalization and total wall time separately.
2. Measure source FPS, end-to-end processed FPS, rendering FPS/time, display/playback
   timing, stage service times (decode, detection, tracking/ReID, fashion, render, encode,
   storage), per-frame latency from decode to completion, and queue wait/occupancy.
   Compute mean, P50, P95 and P99 over actual samples and report sample counts. Use
   monotonic wall time for throughput; use CUDA events or explicit synchronization
   in controlled profiling where suitable, documenting overhead and device overlap.
3. Include processed, decoded, intentionally skipped, dropped/abandoned frame counts;
   distinguish source truncation, cancellation and decode errors. Report peak/average
   CPU/RAM and GPU/VRAM metrics when supported, with sampler interval and unavailable
   fields represented explicitly. Distinguish process allocation from whole-device metrics.
4. Export machine-readable, versioned JSON with settings, runtime/model/device details,
   timings, distributions and resource statistics. Keep reports outside Git. Extend
   `Evaluator` only where its sequential and matched-ground-truth semantics remain valid.

**Exit:** deterministic metric tests, documented timings/denominators, comparable real
measurements on available hardware, and no fabricated accuracy or speedup claims.

## Phase 5 - Fashion analysis and structured results

**Ownership:** fashion, storage/evaluation and integration.

1. Reuse SegFormer labels only. Validate masks against selected crop dimensions, use a
   consistent category palette and legend, and expose crop-area coverage, presence and
   approximate dominant masked-pixel colors with unknown handling for small regions.
   Evaluate color behavior for lighting, neutral colors, and garment-only categories.
2. Preserve source crop, bbox, frame, timestamp, session and anonymous ID together.
   Render masks only on matching frames; historical gallery results remain labeled with
   their source frames. Do not retrospectively paint selected masks onto later frames.
3. Extend session outputs to structured JSON and CSV while preserving existing JSONL
   and PNG references. Include per-person records with source-frame provenance and
   aggregated category/color counts with explicit presence and per-identity denominators.
4. Add configurable retention for source video, annotated output, crops, overlays and
   masks as appropriate. Separate metadata from retained images and ensure referenced
   files exist; handle cancellation/failure consistently and test rollback/partial outputs.

**Exit:** correct multi-person associations, aligned masks and colors, valid CSV/JSON
and aggregates, optional image retention and reproducible session output tests.

## Phase 6 - Dashboard redesign and optimization

**Ownership:** pipeline/dashboard integration.

1. Refine the existing stdlib HTTP/HTML framework and dark responsive layout. Maintain
   loopback binding, origin/session checks, route validation and streamed upload limits.
2. Provide responsive original/annotated video and live preview, upload/run/cancel/error
   and completion controls, actual current frame/progress, source and processing FPS,
   latency, stage/queue status, anonymous identity and confirmation counts, clothing
   category/color stats, gallery, optional resource metrics and exports.
3. Use versioned latest preview, incremental gallery/status changes and bounded polling
   or server-driven updates if justified. Avoid refetching unchanged images and unnecessary
   DOM rebuilds; keep unavailable metrics explicit. Use a single shared pipeline runtime.
4. Verify desktop and narrow viewport layout, refresh/reconnect behavior, interrupted
   uploads, preview transitions, cancellation, terminal results and export integrity.

**Exit:** responsive dashboard backed by measured real runtime values, smooth preview,
stable session controls and no redundant inference or mock statistics.

## Phase 7 - Testing and integration

**Ownership:** all affected modules through their existing boundaries.

- Run comprehensive pytest and Ruff checks in the Windows inference environment and
  CI-compatible lightweight environment. Add Windows CI coverage if authorized through
  the normal repository workflow; preserve required Linux CI checks.
- Cover no detections, invalid inputs, rapid/multiple/lost tracks, empty or invalid crops,
  invalid masks, inference failure, buffer duplicates/TTL/reset, ordering, full queues,
  worker failure/early exit, canceled jobs, concurrent readers, output integrity and
  repeated-run isolation. Test supported CPU and CUDA paths as available.
- Run opt-in local pretrained OSNet/SegFormer and YOLO smoke tests. Use authorized
  video for real end-to-end dashboard, CLI and benchmark checks if available. Use labeled
  annotations for accuracy or tracking quality claims. Document omissions and actual results.

**Exit:** comprehensive validation recorded with failures/skips explained and no
unresolved critical lifecycle/output regressions.

## Phase 8 - README and documentation

Reconcile README and related documents with the final implemented system. Include the
overview, objectives, feature list, current architecture diagram and directory structure;
Python 3.12/uv prerequisites, guarded local wheel/PyTorch/CUDA setup, model provenance and
configuration; dashboard start, standalone CLI, live/headless/export and benchmark commands;
CLI arguments, config fields/defaults, session file formats and output paths; testing,
lint/format, Windows troubleshooting, limitations/privacy and Git/contribution workflow.
Verify every command or its help against actual entry points and distinguish demonstrated
runtime compatibility from accuracy. Keep documentation free of personal paths and data.

**Exit:** complete, accurate professional English documentation matching the code.

## Phase workflow

Work on `feature/human-analytics-v2` from `develop`. Run targeted relevant checks while
developing and the required pytest, Ruff lint and format checks before completing each
phase. Report skips and blockers honestly in [PROGRESS.md](PROGRESS.md), with modified
files, decisions, checks, remaining issues, next phase and commit reference. Make a
phase-specific Conventional Commit locally when validation passes. Stop after each
checkpoint for the next instruction. Do not push without explicit approval or merge
into `main`/`develop`. Contract changes need dedicated review and leader approval.
