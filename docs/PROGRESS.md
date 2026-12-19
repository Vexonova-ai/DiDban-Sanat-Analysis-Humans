# Human analytics upgrade progress

## Phase status

| Phase | Status |
| --- | --- |
| 0 - Audit and planning | Completed |
| 1 - Windows preview reliability | Completed |
| 2 - Pipeline performance and architecture | Completed |
| 3 - Standalone CLI and visualization | Completed |
| 4 - Benchmarking and profiling | Awaiting authorization |
| 5 - Fashion analysis and structured results | Pending |
| 6 - Dashboard redesign and optimization | Pending |
| 7 - Testing and integration | Pending |
| 8 - README and documentation | Pending |

The detailed findings, phase scope and exit criteria are in [UPGRADE_PLAN.md](UPGRADE_PLAN.md).

## Phase 0 checkpoint - Audit and planning

### Completed work

- Audited the tracked repository structure, module ownership, shared contracts, model
  adapters, producer/consumer workflow, dashboard HTTP and browser preview paths,
  storage/output design, documentation, tests, configuration and CI.
- Started from a clean `develop` checkout at `29a9ed2`, matching the locally recorded
  `origin/develop` reference. Created `feature/human-analytics-v2` from that commit.
- Verified the existing Python/inference environment without synchronization or
  dependency installation. Checked default local model readiness without loading or
  downloading checkpoint contents.
- Recorded a complete incremental technical roadmap and validated the existing suite.
  Phase 0 is documentation-only; implementation of the preview fix and later features
  remains scheduled for subsequent phases.

### Modified files

- `AGENTS.md` - concise upgrade workflow, privacy, shared-pipeline and measurement guidance.
- `docs/UPGRADE_PLAN.md` - current-state audit, risks, architecture and phase acceptance criteria.
- `docs/PROGRESS.md` - checkpoints, executable baseline commands and validation record.

### Technical decisions

- Keep `src/core` contracts and the existing OOP modules. Reuse the current three-stage
  threaded runner and introduce shared sequential mode during later implementation.
- Prioritize an in-memory latest-only JPEG preview store. The existing HTTP reader holds
  `preview.jpg` open while the runner replaces it. This is a plausible Windows sharing
  violation; a reproducible concurrency test is still required in Phase 1.
- Keep the 15-distinct-valid-frame confirmation semantics and source-frame provenance.
  Centralize runtime configuration and instrument the existing stages before optimizing.
- Preserve guarded local inference dependencies. The current runtime is usable and no
  local wheel installation, download or dependency changes were needed.
- Preserve the existing loopback dashboard framework, security controls and output paths
  while expanding features in later phases. No sensitive local assets were inspected.

### Actual existing execution commands

Run these commands from the repository root with the documented inference environment.

```powershell
# Check the installed environment and native CPU/CUDA operations.
uv run --no-sync python scripts/check_environment.py --inference

# Launch the dashboard at http://127.0.0.1:8765 (default).
uv run --no-sync python -m scripts.dashboard
# Windows launcher (same command).
.\start_dashboard.cmd

# Use a different port or explicit local checkpoints/output directory.
uv run --no-sync python -m scripts.dashboard --port 8766 --detector-weights weights/yolov8n.pt --reid-weights weights/osnet_x1_0_msmt17.pth --reid-model osnet_x1_0 --output outputs/dashboard

# Existing sequential diagnostic on an authorized local video (replace placeholder).
uv run --no-sync python -m scripts.check_tracking data/authorized-video.mp4 --detector-weights weights/yolov8n.pt --reid-weights weights/osnet_x1_0_msmt17.pth --device auto --max-frames 300 --output outputs

# Existing opt-in SegFormer smoke test on a synthetic image using cached weights.
uv run --no-sync python -m scripts.check_fashion --device auto --offline --revision 584abc1e1d260e23c0fc627c5217a09b2b461046

# Baseline validation.
uv run --no-sync pytest -q
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
```

Dashboard parameters: `--port`, `--detector-weights`, `--reid-weights`, `--reid-model`,
`--output`. Browser options: frame limit 1-20,000 (default 300), device `auto`/`cpu`/`cuda`
and output width `0`/`640`/`1280`/`1920` (default 1280). The dashboard runner saves WebM,
report JSON, JSONL records, PNG masks, person JPEGs and ZIP under `outputs/dashboard/<job-id>/`.
Uploaded videos are stored under `outputs/dashboard/uploads/`.

The tracking diagnostic also accepts `--fashion-model`, `--fashion-revision`,
`--buffer-ttl`, and `--min-sharpness`. It saves MJPG AVI and records to
`outputs/tracking-check-<uuid>/`. It is a standalone diagnostic with its own sequential
orchestration. Real-time visualization, optional export, a unified CLI, and benchmark
commands are planned. The fashion diagnostic accepts `--model`, `--revision`,
`--device`, and `--offline`, producing synthetic-input smoke-test artifacts under
`outputs/fashion-smoke-<uuid>/`.

### Validation commands and results

Environment: Windows, uv 0.13.9, Python 3.12.16 through uv. Bare `python --version`
resolved to the Microsoft Store alias and failed. The project environment worked.

| Command/check | Actual result |
| --- | --- |
| `git status --short --branch` and `git branch -avv` | Clean initial `develop`; HEAD and local `origin/develop` were both `29a9ed2`. Remote was not fetched. |
| `uv run --no-sync python --version` | Python 3.12.16. |
| `uv run --no-sync python scripts/check_environment.py --inference` | Passed. torch 2.9.0+cu128, torchvision 0.24.0+cu128, CUDA build 12.8; NVIDIA GeForce RTX 4050 Laptop GPU available. CPU and CUDA native torchvision operations and CUDA tensor execution passed. |
| Inference dependency diagnostics | OpenCV 4.14.0.94, Ultralytics 8.4.220, Transformers 4.57.6, Pillow 12.3.0, NumPy 2.5.5, PyYAML 6.0.4. |
| `uv run --no-sync python -m scripts.dashboard --help` | Passed; actual dashboard arguments inspected. |
| `uv run --no-sync python -m scripts.check_tracking --help` | Passed; actual sequential diagnostic arguments inspected. |
| `uv run --no-sync python -m scripts.check_fashion --help` | Passed; actual smoke-test arguments inspected. |
| `model_status(ModelPaths(...))` using default repository-relative weights | All four checks ready: YOLO file, OSNet file, pinned SegFormer cache files, and required runtime imports discoverable. Readiness is an availability check. |
| `uv run --no-sync pytest -q` | 461 passed, 2 skipped in 8.71 seconds; 100% measured `src.core` coverage (58 statements). Exit 0. |
| `uv run --no-sync ruff check .` | All checks passed. |
| `uv run --no-sync ruff format --check .` | 83 files already formatted. |

Skipped tests are the real OSNet smoke test (requires `REID_WEIGHTS_PATH`) and real
OSNet/SegFormer integration test (requires `RUN_PRETRAINED_INTEGRATION` and local
weights). The baseline exercised synthetic video decoding, real ByteTrack integration,
mocked inference, WebM export, HTTP dashboard operations, and queue/cancellation tests.
No new real pretrained inference, browser-driven preview race, real user-video run,
controlled benchmark, or accuracy evaluation was performed. The native CUDA check and
checkpoint-readiness indicators establish runtime prerequisites only. Prior validation
in [dashboard.md](dashboard.md) is historical evidence and was not repeated here.

### Remaining issues

- Windows preview replacement race still exists. Reproduce and correct in Phase 1.
- Runtime YAML settings are disconnected from constructors, queue capacity is fixed,
  and lifecycle corner cases, RAM pressure, device precision and profiling need work.
- Existing CLI diagnostic duplicates pipeline logic. Unified CLI and benchmarks are missing.
- Retention controls, structured CSV, aggregate clothing analytics and richer dashboard
  telemetry are incomplete; model quality requires authorized labeled samples.
- README and older engineering documents still describe stale bootstrap/worker status.
- Actual pretrained inference and Windows concurrency behavior remain to be verified
  in the appropriate later phases; no accuracy or real-time throughput is claimed.

### Next phase

Phase 1 - reproduce the Windows preview race and introduce bounded in-memory JPEG
publication, compatible HTTP serving and regression tests for upload, cancellation,
cleanup and repeated runs. Await the project leader's instruction before implementing.

### Commit reference

Base commit: `29a9ed2` (develop).

Phase 0 documentation commit: `4b7c68647ad06fd8e68794f1712bc51ac986f6e8`
(`docs: audit human analytics and plan phased upgrade`). A subsequent progress-only
commit records this reference. Both commits are local.

## Phase 1 checkpoint - Windows preview reliability

### Completed work

- Confirmed the root cause of the reported WinError 5 using a synthetic file in a
  temporary Windows directory. A reader thread held `preview.jpg` open in binary
  mode while the producer attempted `Path.replace()` from `preview-next.jpg`.
  The replacement raised `PermissionError` with `winerror=5` and succeeded after
  the reader closed. This matches the former runner/HTTP file-serving interaction.
- Replaced the per-update JPEG disk write and rename with `PreviewStore`, an
  in-memory, latest-only, immutable JPEG snapshot for the current video session.
  Encoding occurs outside the store lock. HTTP sends use a detached snapshot and
  never keep the store or job lock held during socket I/O.
- Preserved the authenticated `/artifacts/<job-id>/preview.jpg` route, including
  byte ranges. Content length is derived from the exact immutable JPEG and the
  `X-Preview-Frame` response header identifies its source frame. Status now exposes
  `preview_frame`; the browser updates the image URL only when that frame changes.
- Preview encoding failure now keeps any prior successful snapshot and reports a
  visible warning while analysis continues. Successful subsequent encoding clears
  the warning. No-preview requests return 404 until an image has been published.
- Verified upload, actual threaded video processing with injected test-only inference,
  concurrent HTTP preview requests, cancellation, archive integrity, interrupted
  upload cleanup, and failure recovery. The normal artifact export and session
  controls continue to work.

### Modified files

- `src/pipeline/preview.py` - bounded JPEG encoding and immutable snapshot storage.
- `src/pipeline/video_runner.py` - preview-store integration, encoding warnings,
  source-frame metadata and final archive snapshot.
- `src/pipeline/dashboard.py` - job-scoped preview lifecycle and HTTP byte serving.
- `src/pipeline/dashboard.html` - preview-frame-based requests and encoding warning.
- `tests/unit/test_preview.py` - snapshot, size bound and failed encoding tests.
- `tests/unit/test_dashboard.py` - interrupted upload and failure/eviction tests.
- `tests/integration/test_video_runner.py` - actual runner/HTTP concurrency,
  cancellation, export and encode-failure regression tests.
- `tests/fixtures/dashboard_http.py` - shared test-only HTTP helpers.
- `docs/dashboard.md` - live preview lifecycle, limits, and archive behavior.
- `docs/PROGRESS.md` - Phase 1 checkpoint.

### Technical decisions

- The store retains one JPEG, limited to 960 pixels on either side and 2 MiB of
  encoded bytes, at JPEG quality 85. HTTP requests keep their own immutable reference
  for the response lifetime, with a five-second socket send timeout for preview serving.
- The current session retains its latest preview through completion, cancellation
  or failure. Starting another job replaces the store; previous preview URLs return
  404 and previous job statuses cease advertising live previews. Server exit frees it.
  The existing per-session result files and archives retain their separate lifecycles.
- Preserve the archive's `preview.jpg` entry when encoding succeeds at least once.
  Write the latest snapshot directly into the ZIP at finalization and record its
  zero-based source frame in `report.json`. The standalone live preview JPEG is
  no longer needed. Preview publication retains the existing first-frame,
  every-fifth-frame and confirmation cadence.
- The optional `preview_store` keyword on `VideoRunner.run` preserves existing direct
  calls. Shared core schemas and ABC signatures, model settings, worker stages and
  dependencies were preserved. No additional dependencies or privileges were required.

### Validation commands and actual results

| Check | Actual result |
| --- | --- |
| Windows temporary-file reproduction using Python 3.12 and a reader thread | `PermissionError`, `winerror=5` while the destination was open; replacement succeeded once the reader closed. |
| `uv run --no-sync pytest -q -o addopts= tests/unit/test_preview.py tests/unit/test_dashboard.py tests/integration/test_video_runner.py` | 28 passed in 6.76 seconds (targeted development validation). |
| `uv run --no-sync pytest -q` | 470 passed, 2 skipped in 10.33 seconds; 100% measured `src.core` coverage. Exit 0. |
| `uv run --no-sync ruff check .` | All checks passed. |
| `uv run --no-sync ruff format --check .` | 88 files already formatted. |
| `node --check` on the extracted inline script in `dashboard.html` | Passed (one script, Node 24.22.3). |
| Concurrent real HTTP request and threaded synthetic video regression | A held first-frame response did not block processing; all 25 frames, archive and video completed. The held reader returned its own unchanged JPEG, a new request received source frame 24, and ranges/authorization worked. A second job started with an empty store and cancelled successfully. |
| `git diff --check` | Passed. |

The full suite ran in the existing Windows inference environment. The two skips are
the same opt-in pretrained tests as Phase 0. The video regression used a generated
test clip and injected inference, with real OpenCV decoding/encoding and real HTTP
requests. A live browser, real person footage and pretrained accuracy were not exercised
in this phase. No packages or checkpoints were installed or downloaded.

### Remaining issues

- Pretrained end-to-end video and visual browser validation remain planned for later
  phases. No performance gain or model accuracy claim is made from the preview change.
- Existing pipeline configuration, profiling, queue telemetry, CLI, result aggregates
  and broader image/artifact retention policy remain in their scheduled phases.

### Next phase

Phase 2 - pipeline performance and architecture. Await authorization before beginning.

### Commit reference

Phase 1 implementation commit: `b0039b1c896b4ec9da2ff4a0f2e925629a7ad45c`
(`fix(dashboard): publish Windows previews from bounded memory`). A subsequent
progress-only commit records this reference. Both commits are local.

## Phase 2 checkpoint - Pipeline performance and architecture

### Completed work

- Preserved the default three-stage threaded runner with two FIFO queues, one
  owner per inference stage and ordered processing. Added validated queue capacity
  and a sequential transport using the same stage functions for parity and diagnosis.
- Fixed a teardown race in which the source published end-of-stream before closing
  the reader. Source cleanup now precedes end-of-stream, and a late worker error is
  surfaced after joining even when the consumer exits early. Partial worker startup,
  cancellation and full queues stop cleanly; abandoned packets are released after joins.
- Added explicit frame-order checks before tracking and rendering and final counts for
  decoded, detected, tracked, written, abandoned and intentionally skipped frames.
- Connected stage settings to `configs/pipeline.yaml` and the shared validated
  `RunOptions` object, preserving the original three positional constructor arguments.
  The dashboard accepts `--config` and carries stage settings into each job.
- Resolved Auto, CPU or CUDA once across the active stages. Actual device, requested
  device, precision, tracking mode, confirmation count, execution mode and effective
  options are reported. Runtime cache reuse is keyed by model paths and compatible
  effective inference settings. Concurrent direct runs are rejected and failed processing
  invalidates the cache for a clean subsequent run.
- Optimized YOLO output transfer by moving the complete Ultralytics box tensor to the
  CPU before processing individual detections. Retained the existing full-frame copy
  that protects source ownership and independent detection/tracker crops.
- Replaced the buffer's retained observation lists with a count and one best independently
  owned crop per pending anonymous identity. Scores are computed on arrival; a strictly
  better score replaces the best crop and equal scores keep the earliest observation.
  Distinct-frame counting, TTL, capacity eviction, source metadata, 15-frame default,
  and one confirmation per identity are preserved.
- Made ReID refresh configurable. Explicit `tracking.use_reid: false` uses ByteTrack
  session IDs without loading OSNet or substituting fake embeddings. Clothing inference
  can be disabled or run once per confirmed source crop. The dashboard reports actual
  confirmation counts independently of fashion results and recognizes disabled optional
  models in readiness checks.

### Modified files

- `configs/pipeline.yaml`, `src/pipeline/configuration.py` - validated runtime settings.
- `src/pipeline/workers.py`, `src/pipeline/video_runner.py` - ordered transport, cleanup,
  cache/device management, configuration integration and frame accounting.
- `src/buffer/person_buffer.py`, `src/detection/person_detector.py`, `src/tracking/stage.py`
  - bounded crop retention, batch box transfer and explicit tracking mode.
- `scripts/dashboard.py`, `src/pipeline/dashboard.py`, `src/pipeline/dashboard.html`
  - configuration, job startup recovery, readiness and actual run status.
- `tests/unit/test_pipeline_workers.py`, `tests/unit/test_configuration.py`,
  `tests/unit/test_dashboard.py`, `tests/unit/tracking/test_buffer.py`,
  `tests/unit/detection/test_detection.py`, `tests/integration/test_video_runner.py`
  - lifecycle, ownership, parity, configuration and runtime regression tests.
- `docs/dashboard.md`, `docs/tracking.md`, `docs/PROGRESS.md` - updated runtime guidance
  and checkpoint.

### Technical decisions

- Default execution remains threaded with eight packets per queue. The sequential
  option exists inside the shared runner for parity; the standalone CLI and benchmark
  interfaces remain subsequent phases. Queue capacity and pending-image limits bound
  counts; bytes depend on source resolution, crop size and people per frame.
- Detection and ByteTrack advance on each decoded input frame. Cancellation may abandon
  decoded packets already in flight; `abandoned_frames = decoded_frames - frames`.
  `skipped_frames` is zero because no deliberate detection-frame skipping is introduced.
  Native inference and video operations require cooperative shutdown after returning.
- YOLO's installed `stream_inference` already uses `smart_inference_mode`; OSNet and
  SegFormer retain their existing `torch.inference_mode()` contexts. FP32 remains the
  validated default. Explicit `half=False` produced deprecation warnings in the local
  Ultralytics release; the existing default was retained and verified through the real
  backend's `fp16=False` flag on both CPU and CUDA. FP16 was not enabled because its
  numerical/output behavior has not been validated.
- No changes to shared core schemas or ABC method signatures. Model paths remain
  explicit local command-line settings; the runtime YAML reader consumes stage settings
  while the model-name and storage-policy reference entries remain documented for later work.
- Fashion keeps its existing one-shot source-frame policy, or is explicitly disabled.
  Periodic fashion refresh and expanded retention/output semantics remain unimplemented.

### Isolated performance measurements

Compared the Phase 1 implementation at `168e629` with the current code on the existing
Windows environment. Measurements used generated arrays and device-resident synthetic
box tensors; no personal recordings or results were retained.

| Measurement | Before | After |
| --- | ---: | ---: |
| Retained pending crop payloads after 14 of 15 observations for 16 identities, BGR 480×240 | 77,414,400 bytes | 5,529,600 bytes |
| Buffer processing, median of seven alternating trials with OpenCV limited to one thread for the measurement process | 0.2796 s | 0.0895 s |
| CUDA box extraction plus frame/crop handling, median per frame over five alternating trials of 30 iterations, 50 device-resident Ultralytics boxes | 17.193 ms | 6.722 ms |

The selected person IDs, source frames, boxes and crop bytes matched in each buffer
trial; CUDA detection boxes, confidences and crop bytes also matched. The pending-crop
payload dropped by a factor of 14. An earlier buffer run with OpenCV's ambient thread
configuration showed noisy medians of 0.3189 and 0.3130 seconds (five alternating trials);
the single-thread measurement controls that variable only in its own process. CUDA
box timings included synchronization before and after each trial. The measurement
uses actual device tensors and injected model outputs, isolating box extraction and
crop handling from neural-network inference. Full video throughput and model quality
are still to be measured with the planned benchmark and authorized data.

### Validation commands and actual results

| Check | Actual result |
| --- | --- |
| `uv run --no-sync pytest -q -o addopts= tests/unit/test_pipeline_workers.py tests/unit/test_configuration.py tests/unit/tracking/test_buffer.py tests/unit/detection/test_detection.py tests/integration/test_video_runner.py tests/integration/test_tracking_flow.py tests/unit/test_dashboard.py` | 85 passed in 7.98 seconds. |
| `uv run --no-sync pytest -q` | 509 passed, 2 skipped in 10.95 seconds; 100% measured `src.core` coverage. |
| `uv run --no-sync ruff check .` | All checks passed. |
| `uv run --no-sync ruff format --check .` | 89 files already formatted. |
| `uv run --no-sync python -m scripts.dashboard --help` | Passed; verified `--config` and existing flags. |
| `node --check` on the extracted inline script in `dashboard.html` | Passed (one script). |
| Real local YOLO/OSNet runtime smoke with generated six-frame 64×64 video, detector size 320, queue capacity 1 | CPU, CUDA and Auto runs completed all six frames and produced archives. Actual YOLO backend `fp16=False` and OSNet parameter dtype FP32 verified on both devices; Auto reused the CUDA cache. All runs had zero detections/confirmations, so real OSNet extraction and lazy SegFormer inference were not exercised. |
| Initial separate lightweight environment test | Collection failed because `supervision` and its required runtime dependencies were absent from the existing `.venv-ci`. |
| `$env:UV_PROJECT_ENVIRONMENT = '.venv-ci'` then `uv sync --locked --group vision-tests --inexact --no-install-package torch --no-install-package torchvision` | Restored the separate lightweight environment with 26 missing locked packages. The inference environment and repository dependency definitions were preserved. |
| `uv run --no-sync pytest -q` with `UV_PROJECT_ENVIRONMENT=.venv-ci` | After repair, 466 passed, 3 skipped in 21.24 seconds; 100% measured `src.core` coverage. Verified torch absent and supervision present in this environment. |
| Inference environment version recheck after lightweight repair | torch 2.9.0+cu128, torchvision 0.24.0+cu128, CUDA available. |
| `git diff --check` | Passed. |

The final inference-suite skips remain the two opt-in pretrained tests from Phases 0–1.
The synthetic runtime smoke used existing local checkpoints and a temporary generated
video; OpenCV emitted the existing VP80 codec-tag fallback and torchreid reported
its optional Cython evaluation extension unavailable. All three runs and exports completed.
Real person-video accuracy, full live browser validation, and controlled end-to-end
throughput remain unverified. No models or inference-framework distributions were replaced.

### Remaining issues

- The standalone CLI and live OpenCV display are pending Phase 3. Comparable benchmark
  reporting, queue utilization, GPU resource sampling and detailed latency metrics
  remain Phase 4 work.
- Periodic clothing refresh, expanded structured exports, aggregate analytics and
  configurable image retention remain for later analysis/output work. No stale masks
  or appearance embeddings are persisted across videos.
- The default detection/identity thresholds have not been calibrated on labeled real
  footage. Native inference that fails to return cannot be forcibly interrupted by
  the cooperative worker lifecycle.

### Next phase

Phase 3 - standalone CLI and OpenCV visualization using the validated shared runner.
Await authorization before beginning.

### Commit reference

Phase 2 implementation commit: `b5cd7f709c715786e0497fd09ca4a70d7768c849`
(`perf(pipeline): bound retained crops and harden ordered execution`). A subsequent
progress-only commit records this reference. Both commits are local.

## Phase 3 checkpoint - Standalone CLI and OpenCV visualization

### Completed work

- Added `scripts.analyze_video`, a standalone CLI that uses the shared `VideoRunner`
  without starting the web server. The default processes the complete decodable input
  in headless mode. The CLI accepts local weights, YAML configuration, device,
  frame limit, queue size, detector/buffer/ReID settings, optional clothing/ReID
  disablement, execution mode, and a session output directory.
- Added optional annotated export to WebM (VP8) or AVI (MJPG). Headless execution
  without `--export` still produces session metadata, mask/crop results and an archive
  when applicable, with `video: null` and no annotated video file. Dashboard defaults
  retain the existing WebM output and 1–20,000 frame limit.
- Added a synchronous read-only annotated-frame sink to the shared runner and a
  bounded `LiveDisplay` bridge. The native OpenCV window and events are owned by the
  CLI calling thread; inference runs on a job thread with the existing pipeline stages.
  Space toggles pause/resume, Q/Esc and window close request cancellation, and Ctrl+C
  requests cancellation in either mode. A pending frame waits for acknowledgement, so
  pausing applies bounded queue backpressure upstream. Exit joins the job and closes
  the window. Headless runs never invoke the GUI.
- The shared renderer now labels both anonymous person IDs and tracker IDs, retaining
  the existing exact-source-frame clothing overlays. Live display adds a status header
  for progress, processing FPS, source FPS, device and keyboard controls outside the
  annotated image. Console progress and the final report expose measured processing
  statistics, including display callback waiting time.
- Migrated `scripts.check_tracking` to the shared CLI/runner in sequential mode with
  its existing 300-frame, original-size AVI export defaults and compatible arguments.
  Shared reports include `tracked_observations`, `confirmations` and `elapsed_seconds`
  for the diagnostic, plus the richer runtime statistics and results archive.

### Modified files

- `scripts/analyze_video.py`, `scripts/check_tracking.py` - standalone CLI and legacy
  diagnostic delegation.
- `src/pipeline/live_display.py`, `src/pipeline/video_runner.py` - native display,
  synchronous frame sink, optional video export, complete input support and statistics.
- `src/pipeline/configuration.py`, `src/pipeline/dashboard.py` - validated export options,
  preserved bounded dashboard limits and readiness matching the configured model paths.
- `src/storage/renderer.py` - labels for both anonymous session person and tracker IDs.
- `tests/integration/test_video_runner.py`, `tests/unit/test_live_display.py`,
  `tests/unit/test_dashboard.py`, `tests/unit/storage/test_storage.py` - standalone,
  rendering, display, export, invalid-input and compatibility regression tests.
- `docs/cli.md`, `README.md`, `docs/dashboard.md`, `docs/tracking.md`, `docs/PROGRESS.md`
  - exact CLI commands, argument reference, controls, outputs and checkpoint.

### Technical decisions

- Preserve the shared detector/tracker/fashion stages, passive schemas and ABC
  signatures. Dashboard and CLI use the same runner. The existing diagnostic no longer
  maintains a separate inference loop. Existing dashboard calls still export WebM.
- Default standalone sessions use `outputs/cli/session-<id>`. Export is opt-in via
  `--export`; `--format webm|avi` selects a session artifact. Local model paths and
  optional cached fashion model/revision are explicit; no downloads were introduced.
- The bounded display bridge keeps a single pending frame and pumps GUI events while
  loading, processing or paused. Native calls are cooperatively cancellable after
  they return. The display is paced by processing and GUI acknowledgement rather than
  a source-rate playback timer. `processing_fps` measures processed frames per wall
  processing time, including display/pause waiting. `display_wait_seconds` separately
  records callback duration, which can overlap upstream worker activity.
- Preview, masks, results and archived crop retention retain their existing shared-runner
  behavior; broader retention controls remain Phase 5 work. Exported video uses source
  FPS and omits source audio. No new dependencies were installed or required.

### Validation commands and actual results

| Check | Actual result |
| --- | --- |
| `uv run --no-sync python -m scripts.analyze_video --help` | Passed; verified standalone arguments. |
| `uv run --no-sync python -m scripts.check_tracking --help` | Passed; verified compatibility arguments. |
| `uv run --no-sync pytest -q -o addopts= tests/integration/test_video_runner.py tests/unit/test_live_display.py tests/unit/test_dashboard.py tests/unit/test_configuration.py tests/unit/storage/test_storage.py` | 65 passed in 7.76 seconds. Includes full-input headless run, AVI decode verification, legacy runner delegation, frame sink delivery, both IDs, pause/resume, Q/Esc/window-close, invalid inputs and dashboard limit regression. |
| `uv run --no-sync pytest -q` | Final run: 517 passed, 2 skipped in 23.20 seconds in the Windows inference environment; 100% measured `src.core` coverage. |
| Same targeted pytest command with `UV_PROJECT_ENVIRONMENT=.venv-ci` | 65 passed in 7.91 seconds in the existing lightweight environment. |
| `uv run --no-sync ruff check .` | All checks passed. |
| `uv run --no-sync ruff format --check .` | 93 files already formatted. |
| Real CLI smoke: generated eight-frame 64×64 video, `--headless --device cpu --image-size 320 --no-reid --no-fashion` | Exit 0, eight frames, report and archive, no video output, zero display wait. |
| Real CLI smoke: same source, `--headless --device cuda --image-size 320 --no-reid --no-fashion --export` | Exit 0, eight frames, archive and playable `annotated.webm`; verified actual OpenCV decode and frame count. |
| Real Windows native OpenCV smoke: same source, `--live --device cpu --image-size 320 --no-reid --no-fashion` | Exit 0, native window displayed and closed on completion, eight frames, no video output, 0.22 seconds measured display wait. |
| Final real native OpenCV/AVI smoke: same generated source, `--live --device auto --image-size 320 --export --format avi` with default models enabled | Exit 0, Auto resolved to CUDA, eight frames, real YOLO and OSNet initialization, playable eight-frame `annotated.avi`, archive, 0.24 seconds measured display wait. |
| `git diff --check` | Passed. |

Real smoke commands used the existing local weights and temporary generated footage,
with session artifacts removed by the temporary-directory context. The existing VP8
codec-tag fallback and optional torchreid Cython extension warning occurred without
failing export. All real runs had zero resolved or confirmed people, so real person tracking and
SegFormer predictions were not exercised. The keyboard controls were verified by
deterministic simulated GUI events; the actual Windows window was verified through
normal completion. The usual two opt-in pretrained tests remain skipped. No throughput
comparison or accuracy claim is made from the short synthetic smoke runs.

### Remaining issues

- Comparable sequential/threaded performance benchmarking, latency percentiles,
  resource metrics and queue instrumentation remain Phase 4 work.
- Full pretrained person-video tracking/clothing accuracy, periodic clothing refresh,
  expanded exports, retention, and broader dashboard redesign remain scheduled.
- The live window presents processing-rate frames; source-rate playback controls are
  outside the current CLI behavior. Native inference must return for cooperative exit.

### Next phase

Phase 4 - benchmarking and profiling of the shared runner. Await authorization.

### Commit reference

Phase 3 implementation commit: `d393a8e0bedc2b26d50d465642cd9e3004cfe45e`
(`feat(cli): add standalone video analysis and live display`). A subsequent progress-only
commit records this reference. Both commits are local.
