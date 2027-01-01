# Human analytics upgrade progress

## Phase status

| Phase | Status |
| --- | --- |
| 0 - Audit and planning | Completed |
| 1 - Windows preview reliability | Completed |
| 2 - Pipeline performance and architecture | Completed |
| 3 - Standalone CLI and visualization | Completed |
| 4 - Benchmarking and profiling | Completed |
| 5 - Fashion analysis and structured results | Completed |
| 6 - Dashboard redesign and optimization | Completed |
| 7 - Testing and integration | Completed |
| 8 - README and documentation | Completed |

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

## Phase 4 checkpoint - Benchmarking and profiling

### Completed work

- Added optional profiling to the existing shared `VideoRunner`. Sequential and
  threaded paths use the same timed stage functions and original inference models.
  Recorded startup, processing wall time, finalization, total run time, render service
  FPS, processing/total throughput, and decode-to-completion latency with count, mean,
  P50, P95, P99, minimum and maximum. Successful stage durations are measured for
  decode, detection, tracking/ReID, fashion, storage, rendering, encoding, preview,
  progress and display callback waiting. Empty stage samples remain unavailable.
- Instrumented each threaded FIFO under its own mutex to measure actual time-weighted
  occupancy, peak depth, utilization, full fraction, enqueue/dequeue wait, packet
  residence and shutdown drains. Sequential runs report no intermediate queues.
- Added a best-effort resource sampler using installed psutil, PyTorch CUDA allocator
  statistics, and local `nvidia-smi` where available. CPU and RAM process/system metrics,
  sampled physical GPU utilization/VRAM, current allocator samples and exact allocator
  peaks have separate scopes. Missing providers/metrics are explicitly represented.
- Added `scripts.benchmark`, sharing the standalone CLI configuration loader. Each
  measured trial uses a fresh runner and a common warm-up prefix on the same input,
  with identical model/runtime/output settings and alternating trial order. The
  benchmark repeats both modes, retains each measurement, checks workload and file
  metadata parity, and exposes a median FPS ratio only when comparisons are eligible.
- Added versioned JSON benchmark reports containing runtime/package/device information,
  checkpoint file metadata and fashion revision, effective settings, warm-up/measurement
  metrics, resource samples, frame accounting and completed/failed/cancelled trials.
  Temporary benchmark sessions and exported images/videos are removed after the run.
- Distinguished decoded/detected/tracked/processed, dropped/abandoned, skipped and
  intentionally excluded source-frame counts, with frame limit/cancel/decoder end
  status. The native live CLI now measures actual OpenCV presentation rate separately
  from source/playback FPS and processing throughput.

### Modified files

- `src/pipeline/profiling.py`, `src/pipeline/resources.py`, `src/pipeline/benchmark.py`
  - timing, latency and FIFO distributions, optional resource sampler and comparisons.
- `src/pipeline/workers.py`, `src/pipeline/video_runner.py` - optional shared stage and
  transport instrumentation, frame-limit/end accounting and timing boundaries.
- `src/pipeline/live_display.py`, `scripts/analyze_video.py`, `scripts/benchmark.py`
  - actual display timing, shared CLI settings and benchmark entry point.
- `tests/unit/test_profiling.py`, `tests/unit/test_pipeline_workers.py`,
  `tests/unit/test_live_display.py`, `tests/integration/test_video_runner.py` - metric,
  workload, queue, lifecycle, display and failure/profile regression coverage.
- `README.md`, `docs/cli.md`, `docs/benchmark.md`, `docs/PROGRESS.md` - verified
  commands, definitions, report formats and phase checkpoint.

### Technical decisions

- Use monotonic wall time for throughput and latency, with processing ending after
  transport joins and outstanding CUDA work, and writer release/ZIP finalization timed
  separately. Stage calls can overlap. The optional controlled `--synchronize-cuda`
  flag synchronizes around actual GPU-model stage calls and can affect concurrency;
  use the same setting within every comparison. The existing runner elapsed fields
  remain compatible with the dashboard and standalone CLI.
- Source/playback FPS is metadata/configured video encoding rate. Headless benchmark
  display FPS is null. Native display FPS counts intervals between uniquely presented
  annotated images after GUI event processing, excluding placeholder and HUD repaints.
- Alternate sequential/threaded mode order and start a fresh model runtime for every
  warm-up/measurement pair. Reset session state and reuse models inside that pair.
  Release each runtime and clear unused CUDA cache between trials. Process imports,
  driver state, OS caches and thermal state can persist across pairs. Warm-up uses the
  same source prefix, and the report indicates whether fashion actually warmed.
- Queue occupancy is integrated under the queue's mutex, excluding end tokens. Producer
  and consumer waits are observed elapsed queue-call times over successful data transfers;
  cancelled producer attempts and drained packets are counted separately.
- Resource metrics use sampled means/peaks, requested and actual sample gaps, optional
  providers, and device-wide GPU metrics explicitly distinguished from process PyTorch
  allocator measurements. Neither resource sampling nor synchronized stage timing is free
  of overhead. No new dependency or local model distribution was installed.
- Preserve core schemas/ABCs. The benchmark report contains no crops, masks, embeddings,
  or generated videos; the final real validation JSON is retained locally under ignored
  `outputs/benchmarks/phase4-validation-<id>/benchmark-<id>.json` for inspection. Generated
  test input and temporary per-trial outputs were cleaned up. No result file is in Git.

### Actual local benchmark measurements

The final retained report was produced with existing CUDA PyTorch and the NVIDIA RTX
4050 Laptop GPU on a generated 90-frame, 320×240 MJPG clip at 30 source FPS. Settings
were `--device cuda --image-size 320 --max-frames 60 --warmup-frames 15 --repeats 3
--sample-interval 0.25 --export --format avi`, with existing default YOLO/OSNet/fashion
settings, queue capacity eight, and optional per-stage CUDA synchronization disabled.
All six measured trials processed 60 frames with zero skipped/dropped frames and a
30-frame intentionally excluded source tail. Source and requested export playback FPS
were 30; display FPS was unavailable in the headless benchmark. No person reached a
resolved or confirmed session ID, so fashion and fashion-record storage samples were
empty. The actual generated clip does not exercise human tracking/clothing accuracy.

| Metric | Sequential | Threaded |
| --- | ---: | ---: |
| Processing FPS per measured trial | 32.458, 32.500, 33.119 | 34.034, 31.350, 32.073 |
| Median processing FPS | 32.50 | 32.07 |
| Median total-run FPS | 31.68 | 31.20 |
| Median of trial mean frame latency | 30.625 ms | 33.293 ms |
| Median of trial P50 / P95 / P99 frame latency | 28.988 / 38.886 / 44.220 ms | 29.925 / 40.653 / 94.593 ms |
| Median of trial mean decode / detection / tracking time | 0.944 / 28.094 / 0.204 ms | 1.130 / 29.843 / 0.191 ms |
| Median of trial mean render / encode time | 0.069 / 1.105 ms | 0.070 / 1.308 ms |
| Max sampled process RSS across trials | 1375.00 MiB | 1368.48 MiB |
| Max sampled system RAM used across trials | 14.20 GiB | 13.95 GiB |
| Range of trial mean process CPU usage (100% = one core) | 97.37–104.97% | 101.32–102.27% |
| Max sampled physical GPU utilization | 45% | 42% |
| Max sampled physical GPU VRAM used | 1608 MiB | 1608 MiB |
| Exact PyTorch allocator peak allocated / reserved | 27.01 / 46.00 MiB | 27.01 / 46.00 MiB |

The eligible median threaded/sequential ratio was 0.987×. Detection-to-tracking and
tracking-to-consumer queues each peaked at one packet. Their time-weighted utilization
range was 0.0499–0.0609% and 0.0355–0.0416% respectively, with zero observed full time.
The retained benchmark completed in 28.74 wall seconds and each measured trial had
seven resource samples. The initial fresh-runtime startup was 5.164 seconds and later
warm-up startups were 0.476–0.613 seconds, reflecting process/cache effects. An earlier
independent two-pair run of the same workload measured 33.23 sequential vs 31.74 threaded
median FPS (0.955×). The workload and short trial variability do not establish a general
threading speedup claim.

The final synchronized CUDA smoke used one pair of 16 frames, eight warm-up frames,
ByteTrack-only, fashion disabled, no export, and `--synchronize-cuda`. Both runs
completed; rates were 36.93 sequential and 29.08 threaded FPS. This exercises the
synchronization option under separate settings. Native live measurement on eight
synthetic CPU frames yielded 30.00 source FPS, 5.52 processing FPS, and 32.18 measured
display FPS (eight presented frames). The display interval excludes time before the
first image; processing throughput includes initial processing and display waits.

### Validation commands and actual results

| Check | Actual result |
| --- | --- |
| `uv run --no-sync python -m scripts.benchmark --help` | Passed; verified common and benchmark-specific arguments. |
| `uv run --no-sync python -m scripts.benchmark` on generated input with the settings above | Six completed real CUDA measured trials, parity eligible, JSON report saved in ignored outputs and validated by parsing actual report fields. |
| Same command with `--synchronize-cuda --no-reid --no-fashion --repeats 1 --max-frames 16 --warmup-frames 8` | Both measured CUDA trials completed with synchronization active and structured metrics. |
| `uv run --no-sync python -m scripts.analyze_video` with `--live --device cpu --no-reid --no-fashion --max-frames 8` on generated input | Native Windows OpenCV completed, with distinct source, processing and measured display FPS. |
| `uv run --no-sync pytest -q -o addopts= tests/unit/test_profiling.py tests/unit/test_pipeline_workers.py tests/integration/test_video_runner.py tests/unit/test_live_display.py tests/unit/test_dashboard.py tests/unit/test_configuration.py` | 85 passed in 13.33 seconds. |
| `uv run --no-sync pytest -q` | 529 passed, 2 opt-in pretrained tests skipped in 24.45 seconds; 100% measured `src.core` coverage. |
| Same targeted pytest command with `UV_PROJECT_ENVIRONMENT=.venv-ci` | 85 passed in 12.93 seconds in the existing lightweight environment. |
| `uv run --no-sync ruff check .` | All checks passed. |
| `uv run --no-sync ruff format --check .` | 99 files already formatted. |
| `git diff --check` | Passed. |

### Remaining issues

- Real authorized person-video workloads with clothing confirmations and labeled
  accuracy data remain to be tested. The isolated benchmark demonstrates the real
  measurement path and short synthetic runtime characteristics; test-only injected
  inference exercises measured fashion/storage calls and multi-stage behavior.
- Resource utilization is sampled, driver-wide GPU usage can include other processes,
  and short trials have limited statistical precision. Longer identical real-video
  runs and controlled hardware settings can improve comparison confidence.
- Periodic clothing refresh, refined masks/colors, CSV and aggregate structured analytics,
  image retention, and dashboard telemetry presentation remain later-phase work.

### Next phase

Phase 5 - fashion analysis and structured outputs. Await authorization.

### Commit reference

Phase 4 implementation commit: `00d5668da031bfb20fe737bce698ad207129fb91`
(`feat(benchmark): profile shared pipeline and compare execution modes`). A subsequent
progress-only commit records this reference. Both commits are local.

## Phase 5 checkpoint - Fashion analysis and structured results

### Completed work

- Reused the existing pretrained SegFormer model, label map and crop-sized Boolean
  mask extraction. Added one stable category palette for selected crop overlays and
  exact-source-frame annotated video. Validated source person ID, frame ID, timestamp,
  bbox, crop dimensions, disjoint masks and category coverage before persistence.
- Improved masked dominant-color estimation with explicit hue intervals and red
  wraparound, dark/neutral handling and a brown bin. Colors remain coarse appearance
  heuristics. The supported ATR garment/accessory labels receive colors; human body
  parsing regions retain masks and coverage without body-color attributes.
- Added anonymous session UUIDs and metadata for every observed person, with
  first/last frame and timestamp, observation count, tracker IDs, confirmation source
  frame/bbox/time, separate confirmation trigger and optional fashion result. The
  selected source crop and mask metadata always stay together. The original passive
  shared schemas and ABC signatures are preserved.
- Added `persons.json`, `persons.csv`, `categories.csv` and `aggregates.csv`; the
  report contains the aggregates and export names, and the archive includes them.
  Existing flat attributes, session JSONL records and root-relative lossless PNG mask
  references remain compatible. Category records include actual mask pixel counts,
  coverage, presence, garment classification, optional color and retained mask path.
- Added category prevalence, present-person mean coverage, per-category color counts,
  aggregate garment color counts and distinct-person color counts. Analyzed identities,
  including all-background results, form the category/person prevalence denominator.
  Garment color counts use present category/person observations, whereas person-color
  counts deduplicate each color per analyzed identity. Below-threshold predictions
  remain visible with zero present count. Unconfirmed and fashion-disabled people
  remain in session metadata outside the analyzed-person denominator.
- Added independent mask, crop, overlay, preview and video retention options, CLI
  `--metadata-only`, and optional dashboard upload removal. Existing default retention
  is preserved. Metadata-only mode leaves no retained images or annotated video;
  image paths are null or absent, the bounded live preview remains in memory during
  processing and is released at terminal state. CLI source videos are untouched.
- Added rollback for ordinary mask/crop/JSONL write failure, including truncation of
  an incomplete append without discarding earlier records. Structured exports remove
  incomplete files on write errors. The result archive is built in a unique temporary
  file and published only after closing successfully. Cancellation finalizes completed
  frame outputs; failed processing attempts to preserve prior valid records and export
  partial metadata marked `failed`. Authenticated structured dashboard artifact routes
  serve finalized session files and the existing gallery accommodates omitted images.

### Modified files

- `src/fashion/categories.py`, `src/fashion/attribute_extractor.py` - stable category
  palette, garment classification and improved HSV appearance estimation.
- `src/storage/session_results.py`, `src/storage/repository.py`, `src/storage/mask_storage.py`,
  `src/storage/renderer.py` - anonymous metadata, structured exports and aggregates,
  source-frame validation, rollback, optional artifact retention and consistent rendering.
- `configs/pipeline.yaml`, `src/pipeline/configuration.py`, `src/pipeline/video_runner.py`,
  `src/pipeline/preview.py` - shared retention policy and runner integration/finalization.
- `scripts/analyze_video.py`, `scripts/dashboard.py`, `src/pipeline/dashboard.py`,
  `src/pipeline/dashboard.html` - metadata-only and individual retention flags, owned
  upload cleanup, structured artifact serving and compatible gallery behavior.
- `tests/unit/fashion/test_guide_conformance.py`, `tests/unit/storage/test_session_results.py`,
  `tests/unit/test_configuration.py`, `tests/unit/test_dashboard.py`,
  `tests/integration/test_video_runner.py` - color, validation, multi-person alignment,
  aggregate, retention, rollback, cancellation and failure regression coverage.
- `docs/fashion.md`, `docs/storage.md`, `docs/dashboard.md`, `docs/cli.md`,
  `docs/PROGRESS.md` - field definitions, retention, real validation and checkpoint.

### Technical decisions

- Preserve the one-confirmation, one-fashion-inference policy per anonymous identity.
  No segmentation mask is carried onto a later frame. Historical crop/overlay and
  coverage results retain the selected source frame, bbox and timestamp. Confirmation
  frame is separately recorded. Periodic fashion refresh remains unimplemented.
- The checkpoint label spelling is preserved. Garment/accessory classification uses
  recognized ATR garment labels; body parsing masks retain coverage but contribute no
  garment colors or garment statistics. Mask coverage is the fraction of selected crop
  pixels, not model confidence. Categories below the existing presence threshold are
  still observable in metadata and masks, but excluded from present garment totals.
- Separate image retention from required structured metadata. `storage.save_masks`,
  `save_crops`, `save_overlays`, `save_preview`, `save_video` and `retain_uploads` are
  configurable. CLI `--metadata-only` overrides all retained image/video options;
  individual `--no-save-*` flags and `--no-export` are also available. Server-generated
  dashboard uploads are discarded only when configured; unfinished registered uploads
  are cleaned on orderly shutdown, and cleanup errors surface explicitly.
- Sessions remain anonymous and independent. No image, mask array or embedding is kept
  in the session analytics metadata; retained paths refer only to committed artifacts.
  Existing `session` JSONL field continues to name the mask directory; new `session_id`
  is the unique session UUID shared across exports. CSV uses the same session/person/
  source-frame association. Exports are generated outside the shared inference schemas.

### Real pretrained model smoke

Local pinned SegFormer was run on CUDA with `local_files_only=True` using a generated
180×240 nonpersonal drawing with a red upper region, blue lower regions and black
shoes. The actual model emitted the following foreground masks in this run:

| Category | Selected crop coverage | Present | Estimated color |
| --- | ---: | --- | --- |
| Upper-clothes | 12.57% | Yes | Red |
| Pants | 12.52% | Yes | Blue |
| Left-shoe | 1.15% | Yes | Black |
| Right-shoe | 0.86% | No | Black |

The output masks had the original crop dimensions, Boolean dtype and disjoint regions.
The synthetic anonymous source selected frame 0, with confirmation trigger frame 14.
Actual PNG/JPEG persistence, JSONL, JSON, CSV and aggregates were verified. Three
present garments were counted, and the below-threshold right-shoe region retained its
coverage and predicted color without contributing to present-garment statistics.
The generated input and temporary artifacts were cleaned up. Transformers emitted
the existing slow-image-processor and ignored `reduce_labels` warnings; inference
completed with the documented pinned checkpoint and no downloads. These are actual
synthetic runtime outputs, with real-person accuracy still unverified.

### Validation commands and actual results

| Check | Actual result |
| --- | --- |
| `uv run --no-sync pytest -q -o addopts= tests/unit/fashion tests/unit/storage tests/unit/test_configuration.py tests/unit/test_dashboard.py tests/integration/test_video_runner.py` | Final run: 162 passed in 16.47 seconds. A preceding run had 161 passes and one transient Windows connection-abort (`WinError 10053`) in the existing cross-origin rejection test; the isolated retry and final rerun passed. |
| `uv run --no-sync pytest -q` | 545 passed, 2 opt-in pretrained tests skipped in 28.42 seconds; 100% measured `src.core` coverage. |
| Same targeted pytest command with `UV_PROJECT_ENVIRONMENT=.venv-ci` | 161 passed, 1 tensor-dependent test skipped in 14.86 seconds in the existing lightweight environment. |
| Real offline CUDA SegFormer smoke, generated crop, source frame 0 and trigger 14 | Passed; four real masks, verified image/mask/structured artifacts and aggregate denominators. |
| `uv run --no-sync ruff check .` | All checks passed. |
| `uv run --no-sync ruff format --check .` | 102 files already formatted. |
| `node --check` on the extracted inline script in `dashboard.html` | Passed. |
| `git diff --check` | Passed. |

### Remaining issues

- Real person-video segmentation accuracy, tracked identity stability and color quality
  under diverse lighting require authorized labeled footage. The segmentation model
  remains unchanged; its predicted regions can be incomplete or include another person
  within a crop. Periodic clothing refresh remains pending.
- Dashboard redesign, richer analytics views and telemetry presentation remain Phase 6
  work. The current gallery/ZIP works with metadata-only sessions and new exports.
- Filesystem/power failure during rollback can still leave incomplete artifacts, and an
  abrupt service shutdown may interrupt optional upload cleanup. Review failed sessions.

### Next phase

Phase 6 - dashboard redesign and optimization. Await authorization.

### Commit reference

Phase 5 implementation commit: `89f8ca12661fd4345b5767488683513987a555c4`
(`feat(fashion): export source-aligned session analytics and retention controls`). A subsequent
progress-only commit records this reference. Both commits are local.

## Phase 6 checkpoint - Dashboard redesign and optimization

### Completed work

- Redesigned the existing single-page dashboard into a dark, responsive video-analysis
  workspace with separate source and annotated views, progress, controls, readiness,
  pipeline and queue monitoring, host resources, clothing analytics, gallery and exports.
- Connected status to the shared runner and profiler. Stage call means, decode-to-completion
  latency, current/peak queue depth, source FPS and processing FPS come from actual activity.
  Status distinguishes artifact finalization, completion, cancellation and failure.
- Added best-effort CPU, RAM, physical GPU and VRAM samples without blocking model startup,
  resetting benchmark allocator peaks or introducing another inference pipeline.
- Presented source-aligned confirmed identities, including metadata-only cards when fashion
  is disabled, with selected source and trigger frames, crop/overlay switching, categories,
  coverage, garment prevalence and approximate color counts.
- Exposed the existing per-run video and image retention settings in the browser, validated
  them through `RunOptions`, and added direct structured exports and annotated-video downloads.
- Kept the authenticated, bounded, in-memory preview. The browser requests one JPEG at a
  time, uses its actual source-frame header, avoids redundant downloads and pauses downloads
  when the source view or a hidden tab is active. Incremental gallery status returns only
  new records and updates the existing cards. Polling stops at terminal states; refresh and
  temporary connection interruptions can recover status while the server is available.

### Modified files

- `src/pipeline/dashboard.html`, `src/pipeline/dashboard.py`
- `src/pipeline/profiling.py`, `src/pipeline/resources.py`, `src/pipeline/video_runner.py`
- `tests/fixtures/dashboard_http.py`, `tests/unit/test_dashboard.py`,
  `tests/unit/test_profiling.py`, `tests/integration/test_video_runner.py`
- `docs/dashboard.md`, `docs/PROGRESS.md`

### Technical decisions

- Retained the standard-library loopback HTTP service, shared OOP pipeline, three-worker
  bounded transport, existing authenticated artifact routes and all shared core schemas.
  No new frontend framework, dependencies, inference logic or model downloads were added.
- Active dashboard telemetry uses constant-size live summaries rather than computing
  latency percentiles on every poll. GPU call timings are host-observed to preserve normal
  execution overlap. The Phase 4 benchmark remains the controlled profiling entry point.
- Physical GPU and process/system CPU and RAM reporting use the existing optional sampling
  providers. Unavailable readings remain null and display as a dash; resource readings
  represent the latest complete sample, with no reset of CUDA allocator peak counters.
- Polling waits for each status request to finish, then waits 500 ms when visible or 2.5 s
  when hidden. `gallery_from` is additive and the full status API remains supported.
  Backend clothing records are append-only for each session.
- Stage timing/latency summaries are retained in the dashboard report. Live host resource
  readings remain in status; the benchmark produces full resource analysis reports.

### Validation commands and actual results

| Check | Actual result |
| --- | --- |
| `uv run --no-sync pytest -q -o addopts= tests/unit/test_dashboard.py tests/unit/test_profiling.py tests/unit/test_pipeline_workers.py tests/integration/test_video_runner.py` | 63 passed (latest complete run in 19.60 seconds). Exercises streamed upload, invalid options and gallery offsets, interrupted uploads, cancellation, concurrent slow preview reading, source provenance, telemetry counts, final queue depth and export integrity. |
| `uv run --no-sync pytest -q` | Final run: 545 passed, 2 opt-in pretrained tests skipped in 28.53 seconds; 100% measured `src.core` coverage. Initial test runs uncovered a retired page-title assertion and missing legacy progress-event fields during finalization; both were corrected and the suite passed. |
| `uv run --no-sync ruff check .` and `uv run --no-sync ruff format --check .` | All checks passed; 102 files already formatted. |
| `node --check` on the extracted inline dashboard script and `git diff --check` | Passed. |
| Isolated headless Microsoft Edge, generated 240-frame shape video, actual local CUDA inference runtime | Desktop 1440 px and mobile 390 px rendered without horizontal overflow at the mobile width. Uploaded and completed 120 frames, refreshed while running, verified retained WebM/ZIP and seven export links; a second run was cancelled with final preview retention disabled. Browser reported zero JavaScript exceptions. Actual source FPS 30, completed processing throughput 25.94 FPS, mean frame latency 49.18 ms, both queues peaked at 1/8, 13 host samples. Zero people were detected in this shape video. These are one smoke-run measurements, with no timing comparison or model-accuracy claim. |
| Isolated Edge using existing test-only synthetic detector, ReID and fashion fixtures through the real shared pipeline | 120 frames, one confirmed person, category prevalence 1/1, red color count and source/segmentation toggle verified. Gallery images loaded, seven export links and ZIP were verified, reload restored the session; zero JavaScript exceptions. Synthetic inference timings are excluded from real-model performance claims. |

### Remaining issues

- No authorized real-person video was supplied for this phase. Real-person tracking, garment
  segmentation and color accuracy under varied conditions remain unverified in the dashboard.
  The generated shape video checks delivery and runtime; populated UI behavior is verified
  with test-only fixtures.
- The browser's original local file selection is lost on refresh, while current job status,
  gallery and retained results restore. Retained AVI is downloadable; inline annotated
  playback uses WebM. Physical device telemetry availability depends on the local driver and
  optional CPU/RAM provider. Short jobs may finish before a CPU interval has been sampled.
- The service remains a single-machine, one-job-at-a-time testing workspace. The latest
  JPEG represents a sampled source frame, with bounded preview cadence and no live-audio
  playback. Browser display FPS is not inferred from status polling or source FPS.

### Next phase

Phase 7 - testing and integration. Await authorization.

### Commit reference

Phase 6 implementation commit `747a41cfed9bfe12bf2e9ea8e20f33d452767a9b`
(`feat(dashboard): add responsive session analytics and live telemetry`). A subsequent
progress-only commit records this reference. Both commits are local.

## Phase 7 checkpoint - Testing and integration

### Completed work

- Reviewed the Phase 1–6 exit criteria, core contracts, pipeline concurrency, memory
  ownership, Windows HTTP and OpenCV lifecycle, source-aligned outputs, and error paths.
- Ran the baseline and final suites in the existing Windows inference environment and
  lightweight CI-compatible environment. Ran the integration directory explicitly, Ruff
  lint and format checks, JavaScript syntax validation, and Git diff validation.
- Ran all four opt-in pretrained tests using local, offline YOLO, OSNet and cached
  SegFormer weights. Added reproducible CPU/sequential and CUDA/threaded video tests based
  on the locally installed Ultralytics sample image. No weight downloads or dependency
  changes were required.
- Exercised real-model standalone CLI export and metadata-only execution, a paired
  benchmark, and a real dashboard HTTP upload/preview/gallery/export/cancel/restart
  workflow. Validated generated video decoding, masks, category coverage, source frames,
  session associations, CSV/JSON agreement, archive integrity and image retention.

### Confirmed defects and corrections

Seven focused regressions failed against the Phase 6 implementation before the corrections:

| Area | Reproduced defect and correction |
| --- | --- |
| Output isolation | A nonempty output directory was accepted and its unrelated contents could be included in the session archive. The runner now rejects nonempty destinations before inference or output writes. Existing empty directories remain supported, and the storage layer still reserves its records directory exclusively. |
| Preview session isolation | Reusing a preview store for a session cancelled before processing retained the previous session's JPEG. The runner clears a supplied store at the start of each accepted run. |
| Preview retention | A failure in the final progress callback bypassed preview cleanup with retention disabled. Cleanup now occurs in the runner's outer finally block across all return and failure paths. |
| Live aggregate accuracy | A new tracked identity could leave the live aggregate count stale until confirmation or completion. Aggregates refresh when identities are added or confirmed. |
| OpenCV cancellation | Cancellation during GUI event waiting could retain the one queued, undisplayed image. The queue is drained after the inference executor joins. |
| Artifact readiness | An incomplete annotated-video file could be requested during processing, including while its writer owned it on Windows. The HTTP handler now serves annotated output only after the job reaches a terminal state. Live JPEG and committed gallery delivery remain available. |
| HTTP disconnects | The Windows connection-abort exception could escape the request handler and cause a server traceback, including outside the existing GET handling. The handler treats client disconnects/timeouts as ended exchanges; partial upload cleanup remains active. |

### Integration review against the roadmap

| Area | Evidence |
| --- | --- |
| Detection, tracking, buffer and fashion | Existing tests cover empty detections, invalid inputs and crops, multiple/lost tracks, invalid masks, ordered observations, duplicate confirmation, expiry/reset and inference failures. Real model tests reached valid 15-observation confirmations on CPU and CUDA. |
| Pipeline and memory | Bounded transport tests verify order, overlap, full-queue backpressure, early exit, partial startup failure, producer failure and release of abandoned packet references. Repeated-run tests verify independent session IDs and identity/buffer reset while compatible model instances are reused. The new GUI and preview tests verify retained-image release on cancellation/failure. |
| Standalone and output | Real headless CLI processed generated sample videos on both devices, tested annotated export and metadata-only retention. Structured results were checked against actual masks, images, timestamps, categories and archive contents. Display controls and cleanup were exercised by deterministic OpenCV tests. |
| Benchmark | Real paired warm-up/measurement runs used the shared stages, identical source prefix and settings, explicit CUDA synchronization, actual fashion calls, latency distributions, frame counts, bounded queue statistics and resource samples. Temporary trial directories were removed. |
| Dashboard and Windows | Actual Windows loopback HTTP tests exercised simultaneous slow preview reading, immutable JPEG versions, streamed and interrupted uploads, cancellation, upload cleanup, artifact range requests, incremental gallery data, and terminal export integrity. The real-model dashboard test completed and restarted a session with three positive clothing results. |

### Modified files

- `src/pipeline/video_runner.py`, `src/pipeline/dashboard.py`, `src/pipeline/live_display.py`
- `tests/integration/test_video_runner.py`, `tests/integration/test_pretrained_tracking.py`
- `tests/unit/test_dashboard.py`, `tests/unit/test_live_display.py`
- `docs/PROGRESS.md`

### Technical decisions

- Preserved shared core schema fields, interface signatures, ordered stages, pretrained
  components, the three-worker threaded path, sequential comparison path and configured
  image retention. Fixes address reproduced failures without new features or dependencies.
- Used the existing Python 3.12.16 environment with PyTorch 2.9.0+cu128, torchvision
  0.24.0+cu128 and an available NVIDIA GeForce RTX 4050 Laptop GPU. Local pretrained
  tests were run with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
- The video test input was generated from the Ultralytics package's bundled `bus.jpg`
  with small deterministic translations, at 640 × 854 pixels and 25 source FPS. This
  provides positive, reproducible model execution and real crop/mask data without using
  private video. It is a repeated still-image sequence with limited motion.
- The existing hosted CI workflow was left intact. Both dependency profiles were tested
  locally on Windows. No hosted Linux or Windows CI job was executed during this phase.

### Validation commands and actual results

| Check | Actual result |
| --- | --- |
| Baseline `uv run --no-sync pytest -q` in the inference environment | 545 passed, 2 opt-in tests skipped in 23.79 seconds. |
| Baseline same command with `UV_PROJECT_ENVIRONMENT=.venv-ci` | 502 passed, 3 skipped in 17.10 seconds. |
| Seven defect-specific regression cases before corrections | 7 failed as expected, reproducing the issues listed above. |
| `uv run --no-sync pytest -q -o addopts= tests/integration/test_video_runner.py tests/unit/test_live_display.py tests/unit/test_dashboard.py tests/unit/test_pipeline_workers.py tests/unit/test_preview.py tests/unit/test_profiling.py` after corrections | 78 passed in 22.83 seconds. |
| Final `uv run --no-sync pytest -q` | 551 passed, 4 skipped in 41.43 seconds. All four skips are the opt-in pretrained cases executed separately below. |
| `uv run --no-sync pytest -q -o addopts= tests/integration` | 37 passed, 3 opt-in cases skipped in 21.20 seconds. |
| Final `UV_PROJECT_ENVIRONMENT=.venv-ci` with `uv run --no-sync pytest -q` | 508 passed, 5 skipped in 30.21 seconds. The lightweight environment excludes PyTorch and local pretrained inference; tensor/model-dependent tests are skipped there. |
| Coverage result | Both full suites measured 100% of `src.core` (58 statements). This is the existing core-only coverage gate. |
| `uv run --no-sync ruff check .` and `uv run --no-sync ruff format --check .` in each dependency profile | All checks passed; 102 files already formatted. |
| `node --check` on the extracted dashboard script; `git diff --check` | Passed. |

### Opt-in pretrained tests and real video checks

Set the repository-relative checkpoint paths and opt-in flags in PowerShell:

```powershell
$env:RUN_PRETRAINED_INTEGRATION = '1'
$env:REID_WEIGHTS_PATH = (Resolve-Path weights/osnet_x1_0_msmt17.pth).Path
$env:YOLO_WEIGHTS_PATH = (Resolve-Path weights/yolov8n.pt).Path
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
uv run --no-sync pytest -q -o addopts= tests/integration/test_pretrained_tracking.py tests/unit/tracking/test_reid_model.py::test_real_osnet_smoke
```

Actual invocations were split into the existing two opt-in cases and the new
`test_real_pretrained_sample_video` CPU/CUDA parameterized cases. The former passed
2/2 in 23.01 seconds; the latter passed 2/2 in 87.99 seconds. The video tests verified
24 processed frames on each device, positive confirmations, source frame/timestamp,
actual crop/mask dimensions and pixel coverage, readable AVI/WebM, ZIP CRC and session
metadata. These runs used the installed sample asset and cached models.

Additional real-model runs used a separately generated 32-frame sample sequence in
a temporary directory. The following commands show the exact settings, with
`sample-motion.avi` and the output directories standing for the temporary test paths.

| Check | Actual result |
| --- | --- |
| `uv run --no-sync python -m scripts.analyze_video sample-motion.avi --device cuda --max-frames 32 --output-width 640 --export --format webm --output cli-cuda` | Completed 32 frames at 2.71 processing FPS (11.80 s), three tracked and confirmed anonymous IDs, 22 category rows and nine present garments. All 32 annotated frames decoded at 25 FPS. Mask pixels, coverage, source timestamps, crop dimensions, JSON/CSV and ZIP checked successfully. |
| `uv run --no-sync python -m scripts.analyze_video sample-motion.avi --device cpu --max-frames 24 --output-width 640 --metadata-only --execution-mode sequential --output cli-cpu` | Completed 24 frames at 0.40 processing FPS (60.44 s), three tracked and confirmed IDs, 22 category rows and nine present garments. Structured metadata and ZIP verified; no retained image/video artifacts in the archive. |
| `uv run --no-sync python -m scripts.benchmark sample-motion.avi --device cuda --max-frames 24 --warmup-frames 22 --repeats 1 --synchronize-cuda --metadata-only --output-width 640 --sample-interval 0.5 --output benchmark` | One completed measured trial per mode, 24 frames per trial with three fashion calls and zero abandoned frames; both warm-ups confirmed clothing. Sequential 7.09 FPS, P95 latency 422.53 ms; threaded 8.32 FPS, P95 latency 998.78 ms. Report ratio 1.175× for this single pair. Queue bounds/final drains, latency distribution, sample counts (7/6), report structure and temporary workspace cleanup verified. The one paired sample establishes execution and measurement integrity only. |
| Actual loopback dashboard with local CUDA weights and the sample video | Completed 32 frames, three confirmed identities, eight distinct JPEG previews, real gallery images, all seven export types and valid ZIP/range response. Measured 1.48 processing FPS, 7,800.55 ms mean frame latency and 33 resource samples on the cold run with lazy fashion initialization. A second job cancelled after three processed frames, stopped publication with preview retention disabled, and removed both registered source uploads; both job threads joined and final queue depths were zero. |

The OpenCV VP8 container-tag fallback, optional torchreid Cython extension warning,
and Transformers image processor configuration warnings were observed. Actual video
decoding, pretrained calls and output validation completed successfully despite them.
The displayed CLI, dashboard and benchmark rates have different run lengths, startup
and export settings; they are individual measurements, with only the benchmark trial
pair using comparable settings.

### Remaining issues and unverified behavior

- No separately authorized moving real-person video or ground-truth labels were supplied.
  The generated sample clips exercise actual positive detections, tracking and segmentation,
  but identity stability through extended motion/occlusion, garment segmentation accuracy,
  and color quality across lighting conditions remain unverified. No accuracy claim is made.
- The single benchmark pair provides limited statistical evidence. Queue depth limits count
  packets and pending crops, while individual frame size, per-session result metadata and
  model allocations affect memory use. Long-duration resource/soak trends were not measured.
- Native inference operations must return before cooperative cancellation can finish. A
  filesystem or power failure during artifact finalization can leave recoverable partial
  output. Abrupt process termination and damaged-media recovery across all codecs were not
  exhaustively exercised.
- A native OpenCV display window and browser desktop/mobile layouts were validated in
  earlier phases. Phase 7 repeated the deterministic GUI control/cancellation tests and
  real dashboard HTTP workflow without repeating the native-window or browser visual smoke.
  No hosted CI job, labeled evaluation, FP16 accuracy check or periodic fashion refresh
  implementation was performed in this phase.

### Next phase

Phase 8 - README and documentation. Await authorization.

### Commit reference

Phase 7 implementation commit `4eb9ed1f457d3fc94f3c1317600e2350694f26f8`
(`fix(integration): isolate sessions and harden cancellation and exports`). A subsequent
progress-only commit records this reference. Both commits are local.

## Phase 8 checkpoint - README and documentation

### Completed work

- Rewrote the README as the user and developer guide for the implemented local system,
  including the three-stage architecture, Windows/uv and guarded PyTorch setup,
  model acquisition and pinned cache, dashboard, CLI, export, benchmark, runtime YAML,
  output formats, performance semantics, tests, troubleshooting, privacy and contribution.
- Updated companion documentation to remove obsolete bootstrap and future-implementation
  descriptions, correct the lightweight dependency group and focused test commands,
  document implemented ownership/model provenance, and distinguish historical validation
  from the final upgrade results.
- Preserved all Phase 7 runtime functionality and dependency versions. Phase 8 is documentation only.

### Modified files

- `README.md`, `docs/architecture.md`, `docs/data_contract.md`, `docs/detection.md`
- `docs/development_guide.md`, `docs/fashion.md`, `docs/git_workflow.md`, `docs/model_registry.md`
- `docs/module_responsibilities.md`, `docs/storage.md`, `docs/tracking.md`, `docs/validation.md`
- `docs/PROGRESS.md`

### Validation commands and actual results

| Check | Actual result |
| --- | --- |
| Dashboard, standalone CLI, benchmark, legacy tracking and fashion diagnostic `--help` | Passed; README application flags matched the actual command help. Defaults and supported YAML keys checked against runtime source. |
| Local Markdown file links in the README and companion guides | Passed. |
| `uv sync --locked --extra inference --inexact --no-install-package torch --no-install-package torchvision --dry-run --offline` | Would make no changes to the existing inference environment. |
| `UV_PROJECT_ENVIRONMENT=.venv-ci` with `uv sync --locked --group vision-tests --dry-run --offline` | Would make no changes to the existing lightweight environment. |
| `uv run --no-sync python scripts/check_environment.py --inference` | Python 3.12.16, torch 2.9.0+cu128, torchvision 0.24.0+cu128 verified; CPU and CUDA native torchvision operations and CUDA tensors passed. |
| Lightweight `uv run --no-sync python scripts/check_environment.py` | Passed. |
| `uv run --no-sync python -m scripts.check_fashion --device auto --offline --revision 584abc1e1d260e23c0fc627c5217a09b2b461046` | Completed actual cached pretrained inference on the diagnostic synthetic drawing. |
| `uv run --no-sync pytest -q` | 551 passed, 4 opt-in skips in 34.29 seconds; 100% measured `src.core` coverage. |
| Same command in `.venv-ci` | 508 passed, 5 skips in 22.77 seconds; 100% measured `src.core` coverage. |
| Ruff lint and format checks in both environments | Passed; 102 files already formatted. |
| `git diff --check` | Passed after correcting the README trailing blank line. |

Fresh installations, remote downloads, hosted CI and external Git operations were not
performed. Installed commands and flags were inspected, dependency synchronization was
dry-run only, and the documented runtime examples use the same validated entry points
as Phase 7. Placeholder video paths and user-specific wheel locations must be supplied by
the operator. Phase 7 separately executed all four opt-in pretrained tests successfully.

### Final project status and remaining issues

All nine roadmap phases are complete on the local upgrade branch. The system provides
pretrained person detection, anonymous ByteTrack/OSNet tracking and confirmation, clothing
parsing and color/coverage statistics, bounded threaded and sequential execution, session
exports with retention controls, responsive dashboard, standalone CLI, and benchmark
instrumentation. The final implementation was validated locally on Windows with real CPU
and CUDA model execution, generated sample videos, and synthetic/integration tests.

Real-world identity stability, garment/color accuracy and long-duration resource behavior
still require authorized moving-person footage, ground truth and further evaluation.
Periodic fashion refresh, FP16 qualification, live camera ingestion, preserved audio and
production multi-user operation are outside the current implementation. Native inference
cancellation remains cooperative; abrupt storage or process failure may leave partial
artifacts. Hosted CI and branch integration remain separate review steps.

### Next phase

The authorized upgrade is complete. Further work and repository integration require a new
instruction and the established contribution workflow.

### Commit reference

Phase 8 documentation commit `f24507853eb093c64ccdf1b154056962c80a1130`
(`docs: complete human analytics user and developer guide`). A subsequent progress-only
commit records this reference. Both commits are local.

## Additional checkpoint - Video encoding optimization

### Completed work

- Reproduced the previous annotated export implementation on the authorized
  401-frame, 30 FPS `data/video2.mp4` before changing the code. Ran two
  warmed headless CUDA trials each with export disabled, VP8 WebM and MJPEG
  AVI. Verified actual codec, backend, pixel format and source/output geometry.
- Identified the original single-threaded OpenCV FFmpeg/libvpx VP8 encoder
  as the principal export bottleneck. A compatible portable FFmpeg 7.1
  runtime successfully exercised NVIDIA H.264 NVENC on the local RTX 4050.
  The existing FFmpeg 4.0 NVENC probe and OpenCV H.264 FFmpeg writer failed
  to initialize. Media Foundation H.264 produced valid MP4 output with unknown
  hardware status.
- Implemented synchronous video encoder selection, runtime probing, ordered
  raw BGR submission, format-preserving software fallback, verification
  and atomic publication. Added MP4 support and configuration/CLI preferences
  shared by the standalone CLI, dashboard and benchmark.
- Preserved the three-stage bounded pipeline, detector, tracker, appearance
  model, fashion model, precision and confirmation semantics. A disabled video
  export bypasses encoder creation and writes. Headless runs without a retained
  or supplied preview avoid preview JPEG encoding. Already compressed video
  is stored directly in the session ZIP.
- Recorded matched trials, isolated encoder throughput and quality differences,
  configuration, diagnostics and remaining limitations in
  [PERFORMANCE_OPTIMIZATION.md](PERFORMANCE_OPTIMIZATION.md).

### Measured results

All 16 warmed original and optimized full-video trials completed 401 frames
with six confirmed people, identical tracking/confirmation workload, zero
skipped or abandoned frames and valid session archive CRCs. Exported videos
decoded to 401 frames at 1280 × 720, 30 FPS.

| Variant (two-trial mean) | Processing FPS | End-to-end FPS |
| --- | ---: | ---: |
| Original no export | 14.43 | 14.10 |
| Original WebM | 2.74 | 2.68 |
| Original AVI | 15.57 | 13.25 |
| Optimized no export | 15.15 | 14.86 |
| Optimized real-time VP8 WebM | 14.35 | 13.63 |
| Optimized AVI | 15.13 | 13.63 |
| Optimized NVENC MP4 | 14.30 | 13.41 |
| Optimized libx264 MP4 | 13.74 | 12.99 |

Optimized WebM improved 5.24× in processing FPS and 5.09× in end-to-end
FPS relative to the reproduced original WebM. Its output shrank from
37.96 MiB to approximately 10.77 MiB with different VP8 quality settings.
Isolated submission-plus-close throughput on 60 common annotated frames
was 111.28 FPS for real-time VP8, 156.04 FPS for NVENC and 179.19 FPS for
libx264. Complete analysis/export remained below the input's 30 FPS.
The originally supplied headless 33.54 FPS observation remains unverified
under the measured conditions.

### Validation and technical decisions

| Check | Actual result |
| --- | --- |
| Targeted encoder, configuration, integration and dashboard tests | 88 passed in 26.08 s. |
| Full inference pytest suite with optional FFmpeg and NVENC tests | 570 passed, 4 skipped in 38.00 s, 100% measured core coverage. An initial NVENC test failed because the 128 × 72 fixture was below the hardware minimum. The corrected 640 × 480 fixture passed in the full rerun. |
| Full lightweight pytest suite | 524 passed, 8 skipped in 25.94 s, 100% measured core coverage. |
| Ruff lint/format (both environments), CLI/benchmark help, dashboard JavaScript and Git diff checks | Passed. |
| Standalone CUDA MP4 CLI and paired NVENC export benchmark | 45 verified CLI frames, 25 verified frames per benchmark mode. Both entry points selected NVENC and completed. |
| Actual NVENC rejection and missing executable fallback | Verified three-frame libx264 and Media Foundation MP4 outputs, respectively. |
| Actual NVENC cancellation | 20 processed/verified frames at 30 FPS, 38 decoded and 18 abandoned due to cancellation, valid archive CRC. |

FFmpeg is optional and its compatible portable executable was extracted into
the ignored local output directory from a SHA-256-verified wheel. No
system-wide installation, dependency synchronization, replacement PyTorch
build, model download, or external repository operation occurred.

### Modified files

- `src/storage/video_encoder.py`, `src/pipeline/video_runner.py`,
  `src/pipeline/configuration.py`, `src/pipeline/benchmark.py`
- `scripts/analyze_video.py`, `configs/pipeline.yaml`,
  `src/pipeline/dashboard.py`, `src/pipeline/dashboard.html`
- `tests/unit/test_video_encoder.py`, `tests/unit/test_configuration.py`,
  `tests/unit/test_dashboard.py`, `tests/integration/test_video_runner.py`
- `README.md`, `docs/cli.md`, `docs/benchmark.md`, `docs/dashboard.md`,
  `docs/storage.md`, `docs/PERFORMANCE_OPTIMIZATION.md`, `docs/PROGRESS.md`

### Remaining limitations and next phase

Hardware encoding and real-time software alternatives have sufficient measured
isolated service capacity for 30 FPS at the tested resolution, while overall
processing throughput remained approximately 14–15 FPS. Export quality
differs with codec settings. Continued controlled host/model profiling,
long-duration resource and quality measurements, and browser-specific H.264
compatibility are potential subsequent tasks.

Cancellation remains cooperative during blocking native operations. A stream
failure removes its incomplete video and reports failure, and a successful
cancel finalizes the completed frame prefix. Extended hardware, driver and
resolution coverage remains dependent on the local runtime.

The authorized encoding optimization is complete. Stop at this checkpoint
and await the next instruction. The local phase commit uses the subject
`perf(video): optimize annotated video encoding` and follows `aca8224`.

## Additional checkpoint - Phase 2 dashboard and inference runtime optimization

### Completed work

- Compared the original Phase 1 commit `83955c4` and optimized runtime
  using identical 300-frame, FP32/CUDA, metadata-only settings on the authorized
  `data/video2.mp4`. Two warm trials each tested headless and actively polled
  loopback dashboard execution, with additional idle, resource-sampler, cold
  and full 401-frame native live diagnostics. A later faster execution condition
  was checked through an additional matched, reversed-order old/new pair.
- Implemented configurable JPEG longest side and wall-clock refresh rate.
  Dashboard preview interest uses a short lease and latest-only immutable
  images. No live consumer means no preview render/encode work. Visual
  output is rendered only when required, preserving all analysis frames,
  independent video export sizing and final preview retention.
- Reduced the duration of dashboard status snapshot lock ownership,
  kept incremental gallery delivery and made resource sampling configurable
  with a two-second default. Added model load/warm-up and active network
  placement information, preview frame accounting and terminal dashboard
  profiling. Standalone CLI uses bounded aggregate timing statistics.
- Added one-time synthetic model warm-up per compatible cached runtime,
  configurable through YAML and CLI. Verified the actual YOLO predictor
  network, OSNet and SegFormer on CUDA FP32. The CPU YOLO checkpoint is
  separate from its fused CUDA predictor. Released per-session predictor
  frame/result references and preserved tracker/buffer/identity resets.
- Independently evaluated Transformers fast preprocessing and FP16 YOLO,
  OSNet and SegFormer. Retained the qualified FP32 models and explicit slow
  processor because of measured numerical changes, limited accuracy evidence
  or inadequate whole-pipeline speed benefits.
- Investigated native display timing and queue backpressure around frame
  300. Both complete live trials displayed all 401 frames, with higher
  processing rates after frame 300. The manual decline was not reproduced.
  The three-worker architecture and queue capacity eight remain unchanged.

### Measured results

| Comparable warm variant | Original processing / total FPS | Optimized processing / total FPS |
| --- | ---: | ---: |
| Headless, initial two-trial mean | 14.25 / 14.09 | 14.84 / 14.68 |
| Active dashboard, initial two-trial mean | 13.56 / 13.41 | 14.67 / 14.48 |
| Dashboard without a consumer | 13.73 / 13.60 | 14.00 / 13.82 |
| Headless, additional faster-condition trial | 47.61 / 46.54 | 47.87 / 46.91 |
| Active dashboard, additional faster-condition trial | 46.80 / 45.65 | 48.97 / 47.73 |

The initial warm dashboard mean improved 8.2%, with render calls falling from
300 to 23/22 and JPEG calls from 62 to 23/22. Consumer-free optimized runs
rendered and encoded zero previews. The additional faster-condition
dashboard improved 4.7% in one pair. Its rendering service fell from 1.263 s
to 0.031 s and preview calls from 62 to 11. At a 640-pixel preview side,
the additional optimized trial reached 48.13 processing FPS.

The real shared metadata-only benchmark with 90-frame warm-up and 300
measured frames per mode reached 37.19 sequential FPS and 47.97 threaded
FPS (1.290×). Large throughput variation between the first and later
measurements occurred even in the original implementation. The actual
matched dashboard/headless difference was small in both conditions.
The cause of the earlier manual gap remains unresolved.

All 21 matched 300-frame FP32 sessions produced the same complete
tracking/confirmation/garment result signature after excluding session
identifiers, six confirmed people, 1617 tracked observations, zero skipped
or abandoned analysis frames, and valid archive CRCs. Details of the
separate inference precision experiments, model/host measurements and
limitations are in [PERFORMANCE_OPTIMIZATION.md](PERFORMANCE_OPTIMIZATION.md).

### Validation

| Check | Actual result |
| --- | --- |
| Initial targeted regression suite | 122 passed, two failed because status snapshots for old jobs omitted the return value. Corrected the return path. |
| Full inference pytest suite with optional FFmpeg/NVENC tests | 585 passed, 4 skipped in 19.76 s. |
| Full lightweight pytest suite | 539 passed, 8 skipped in 16.73 s. Both environments passed 100% measured core coverage. |
| Ruff lint/format (both environments), CLI/benchmark help, dashboard JavaScript and Git diff checks | Passed. |
| Real metadata-only benchmark and native live trials | Eligible paired benchmark, complete 401-frame live presentations and preserved cancellation/frame accounting. |
| Real CUDA CLI NVENC export with 30 frames, preview rate zero and preview side 640 | 30 verified output frames at 30 FPS, 1280 × 720 video and independent 640 × 360 retained final JPEG from frame 29. All three active networks reported CUDA/FP32. |

No dependency synchronization, replacement PyTorch build, model download,
system power setting change or external repository operation occurred.
All trial reports, precision diagnostics, video artifacts and the original
commit snapshot remain local under the ignored `outputs/runtime-optimization/`
directory.

### Remaining limitations and next phase

The runtime reduced preview/rendering overhead while the measured
end-to-end rates remained sensitive to execution conditions and native GUI
pacing. Broader labeled accuracy tests are required before changing
preprocessing or production precision. Extended soak tests, browser-specific
rendering cost and controlled host/device power and clock experiments remain
open. The user-authorized Phase 2 is complete and stops here pending further
instruction.

The local phase commit uses the subject
`perf(pipeline): optimize dashboard preview and inference runtime` and follows
`83955c4`.

## Additional checkpoint - Phase 3 dashboard usability and visualization

### Completed work

- Added Performance Mode, Visual Analysis Mode and Full Export Mode with
  server-defined defaults shared by the health response and job creation.
  Performance Mode starts with no video export, retained images or live
  preview. Visual Analysis Mode provides a 960-pixel preview capped at 4 FPS
  and optional retained gallery images. Full Export Mode defaults to H.264
  MP4 with automatic encoder selection and optional retained artifacts.
  The operator can customize each setting. Upload retention defaults to off
  in the three presets. Structured metadata remains available in all modes.
- Exposed the existing device, output width, frame limit, preview size/rate,
  video format, encoder and retention options. Added validated box/mask
  overlay switches and mask opacity. FP32 remains the qualified precision.
- Improved track boxes, high-contrast labels and color-coded C/P confirmation
  status. Compact labels use bounded collision-aware placement for adjacent
  tracks. Added a consistent palette for the pinned segmentation classes and
  shared it with gallery legends. The renderer still validates exact source
  frame and crop alignment before painting masks.
- Distinguished resolved active tracks and pending IDs on the latest
  processed frame, cumulative confirmed anonymous IDs and analyzed identities.
  Displayed measured browser JPEG update rate and encoder submission service
  rate separately from processing, source and playback FPS. Exposed total
  runner wall time alongside processing time and retained the existing
  resource and bounded-pipeline telemetry.
- Improved gallery badges, dominant clothing-color swatches, class legends
  and selected source-frame/confirmation provenance. Completed metadata-only
  sessions show a clear summary and direct results-download action.
- Retained the existing dark dashboard styling, shared pipeline, preview
  interest lease, bounded queues, model lifecycle and polling mechanism.
  Preview/encoding work continues to run only when requested. No model or
  analysis-semantic changes were made.

### Validation and technical decisions

The actual loopback dashboard was exercised in an isolated headless Chrome
profile using the authorized clip, local CUDA weights and the existing
portable FFmpeg executable. The first browser pass identified overlapping
labels in a crowded scene and mobile horizontal overflow. Compact labels,
bounded alternate placement and responsive media/grid sizing resolved
these defects. The complete browser retest passed the three presets,
including an individual mask-opacity override, gallery image loading,
metadata-only completion and browser MP4 playback readiness. At a 390 px
viewport, the document width was 375 px with no overflowing elements.

| Browser workflow | Actual result |
| --- | --- |
| Performance Mode, 50 frames | Six confirmed/analyzed IDs. Zero render, JPEG and video encode calls. Metadata-only archive contained two JSON and three CSV files, with no JPEG, PNG or MP4 members. Completed state offered results download. |
| Visual Analysis Mode, 100 frames | Six confirmed/analyzed IDs. 14 published JPEGs with a 4 FPS cap and 0.7 customized mask opacity. Archive included 13 JPEG images, two JSON and three CSV files. Video and mask-file export disabled. |
| Full Export Mode, 50 frames | Six confirmed/analyzed IDs. Auto selected FFmpeg H.264 NVENC. All 50 output frames independently decoded at 30 FPS, and browser playback metadata loaded successfully. Archive contained 13 JPEGs, 53 PNG masks, one MP4, two JSON and three CSV files. |

All three runs completed with zero skipped or abandoned analysis frames,
valid ZIP CRCs and discarded server upload copies. These are functional
checks with different frame limits and startup states. They do not establish
comparative performance improvements.

| Validation | Actual result |
| --- | --- |
| Focused storage, configuration, dashboard and runner integration suite | 109 passed in 49.65 s. |
| Full inference pytest suite with optional FFmpeg/NVENC tests | 593 passed, 4 skipped in 41.88 s. |
| Full lightweight pytest suite | 547 passed, 8 skipped in 39.59 s. Both environments passed 100% measured core coverage. |
| Ruff lint/format (both environments), dashboard JavaScript syntax and Git diff checks | Passed. |

Tests cover backend preset application and overrides, validation of visual
switches/opacity, mask alignment even when rendering is disabled, stable
class colors, status labels and actual active/pending/analyzed counts.
Existing regression coverage for preview leases, slow readers, cancellation,
ordered processing and encoder integrity remains passing.

Browser display FPS measures unique loaded JPEG updates observed by the
visible analysis view. Encoder submission FPS measures the reciprocal of
observed writer submission service time, including possible pipe backpressure.
Playback FPS remains separate. These metrics have explicit availability
conditions and use the existing status/telemetry requests.

The workflow and configuration are documented in [dashboard.md](dashboard.md).
Browser screenshots, local test artifacts and diagnostic reports remain
under ignored `outputs/usability-phase3/`. No private images, results,
weights or personal executable paths are included in the repository.

### Remaining limitations and next phase

The browser check confirms local Chrome playback readiness and responsive
desktop/narrow layouts. Broader browser/device qualification and labeled
model accuracy evaluation remain open. Preview publication rate is a cap,
and loaded presentation rates vary with processing workload and client
consumption. Current-frame garment masks are displayed only when the
selected confirmed observation matches the rendered frame. The gallery
preserves historical source observations independently.

Phase 3 is complete. The local phase commit uses the subject
`feat(dashboard): add processing presets and visualization controls`
and follows `a81f0a6`. Await authorization before any further phase.

## Performance optimization Phase 4 - Correctness and model-output validation

Completed the authorized Phase 4 checkpoint from `83bc6b3`. The detailed
evidence, termination contract, and model-output audit are recorded in
[PERFORMANCE_OPTIMIZATION.md](PERFORMANCE_OPTIMIZATION.md#phase-4---correctness-robustness-and-model-output-validation).

### Completed work

- Corrected premature decoder EOF handling in `src/pipeline/video_runner.py`.
  The state is now failed when the decoder stops before the reported count
  and requested limit. The processed prefix can be finalized with verified
  video and failed session metadata. Reason codes and source frame-count
  status distinguish cancellation, frame limits, normal EOF, inconsistent
  metadata, empty input and raised failures.
- Updated `scripts/analyze_video.py`, `src/pipeline/benchmark.py`,
  `src/pipeline/dashboard.py` and `src/pipeline/dashboard.html` to propagate
  the terminal reason and error, return the appropriate CLI status, exclude
  failed benchmark trials and display the partial-result state. Documented
  the behavior in the CLI, benchmark and dashboard guides.
- Validated actual tracking on two local representative clips, inspecting
  detector boxes, per-frame associations, confirmation events and occlusion.
  The six confirmed IDs in `video2.mp4` represent three visible people and
  their reflections. `video3.mp4` contains two visible people whose tracks
  fragmented after a foreground obstruction into four confirmed IDs. The
  best ReID similarities for the returning tracks were below the configured
  threshold, and the strongest candidate for one was the other person's old
  identity. No tracker thresholds or identity rules were changed. All ten
  confirmed IDs in the two trace runs met the 15 distinct valid-observation
  requirement.
- Validated actual SegFormer RGB preprocessing, checkpoint mapping, independent
  postprocessing, lossless masks, masked clothing colors, coverage, provenance
  and identity-level aggregates. The shoe statistic is expected threshold
  behavior. Each of six selected crops contained both shoe classes, five left
  masks reached 1% crop coverage and all right masks were below 1% (0.340–0.996%).
  The left/right presence flags measured 83.33% and 0%. Gallery segmentation
  details now explicitly label below-threshold regions and display more precise
  coverage. Reflection and fragmentation limitations are visible in the guide.
- Kept one-time fashion analysis as the default. Periodic fashion refresh is
  deferred because it needs revision-aware provenance/aggregation/retention
  contracts and additional inference qualification. Existing source-aligned
  mask rendering and model reuse behavior remain in effect.

### Validation and measured results

| Validation | Actual result |
| --- | --- |
| Real truncated MJPEG input, CLI full run | 14 of 25 reported frames, failed report, CLI exit 1, verified 14-frame AVI at 30 FPS, valid archive. |
| Same input, 10-frame limit; unreadable source; missing model asset | Exit 0; exit 1; exit 2, respectively. |
| Real loopback HTTP and isolated Chrome | Correct error/partial results state and successful restart. The completed 50-frame run reproduced the shoe statistics and showed below-threshold labels. |
| Three full `video2.mp4` CUDA sessions | 401 decoded and processed frames per session, zero skipped/abandoned, 1,827 resolved observations, six confirmed/analyzed IDs. Exact tracking/confirmation/attribute signatures across independent session IDs. Warmed metadata-only repeats measured 22.30 and 45.76 processing FPS. |
| Full `video3.mp4` CUDA trace and decision repeat | 496 decoded/processed frames in both, 932 resolved observations and four confirmed/analyzed IDs. Trace measured 21.63 processing FPS, decision repeat 17.06 FPS. |
| Retained fashion provenance | Six `video2.mp4` source crops and 53 PNG masks, four `video3.mp4` source crops and 43 PNG masks matched exactly. Independent color-vote check passed for 29 garment regions. JSON/CSV/JSONL and aggregate consistency verified. |
| Blank input and cancellation/restart | 25-frame blank CUDA video completed with zero people. Cooperative cancellation processed 20 of 28 decoded frames with eight abandoned, followed by a successful 50-frame independent session. Five-frame CPU blank test reported all models on CPU FP32. |
| Short repeated-session memory checks | GPU allocation 193.42 MiB and reservation 736 MiB throughout the three full `video2.mp4` sessions at their post-run sampling points. RSS 1,531.68, 1,514.20 and 1,514.68 MiB. |
| Initial focused suite | 92 passed in 27.63 s. |
| Full inference suite including opt-in pretrained and optional encoder tests | 612 passed in 121.17 s. |
| Full lightweight suite | 562 passed, 8 expected skips in 35.79 s. |
| Core coverage, Ruff lint/format, dashboard JavaScript syntax, Git diff checks | Passed; 100% measured core coverage in both environments. |

The first local diagnostic stopped because its foreground-mask assertion
incorrectly required complete crop coverage. Foreground-only masks can omit
background, so the diagnostic was corrected and the trace repeated successfully.
The recorded FPS values come from different instrumentation, retention and
startup conditions, and are not an isolated performance comparison. No working
dependencies, model weights, or shared schema signatures were replaced.

### Remaining limitations and next phase

Session IDs can overcount physical people because of reflections or identity
fragmentation. The footage is not labeled for quantitative detection, identity
or segmentation accuracy. Robust reflection rejection, severe occlusion recovery,
calibrated thresholds, long-duration resource behavior and periodic refresh
qualification remain open. OpenCV cannot prove perfect source integrity from
EOF alone when container metadata is unavailable or inaccurate. Local diagnostic
artifacts are retained under ignored `outputs/phase4-validation/` and excluded
from Git.

Phase 4 is complete. The local Conventional Commit uses the subject
`fix(pipeline): handle premature decoder termination and validate outputs`.
Await authorization for any subsequent phase.

## Performance optimization Phase 5 - Final acceptance and release preparation

- Measured 33 warmed and two cache-cold trials on the same 300-frame prefix of
  the authorized clip. The warmed matrix covers CUDA sequential/threaded, CPU
  threaded, native live display, all three dashboard presets, WebM, AVI and
  both MP4 encoders. All 35 trials completed with zero skipped or abandoned
  frames, 1,617 resolved observations and six confirmed/analyzed session IDs.
- Warm median processing FPS was 11.52 sequential CUDA, 13.30 threaded CUDA,
  0.79 threaded CPU and 29.91 native live. Dashboard medians were 12.19,
  12.44 and 11.80 FPS across the three presets. Warm CUDA headless varied from
  13.10 to 47.02 FPS. Earlier matched WebM encoding trials remain the evidence
  for the 5.24× processing improvement. The supplied historical observations
  and their workload limitations are recorded alongside the final numbers.
- Verified all 15 matrix exports at 1280 × 720, 30 FPS and 300 frames. FFmpeg 7.1
  successfully encoded H.264 on the RTX 4050 Laptop GPU using NVENC. Software
  H.264, VP8 and MJPEG also passed. All nine browser sessions passed archive
  and retention checks. A browser cancellation recorded 32 processed and one
  abandoned decoded frame, followed by a successful 50-frame restart.
- Local inference suite passed 612 tests, integration passed 59, and the
  separate pretrained check passed all four cases. Lightweight validation
  passed 562 with eight expected skips. Both full suites passed the 100%
  shared-core coverage gate. Ruff lint and formatting passed in both environments.
  The full suite includes encoder integrity, cancellation and shutdown checks.
- Updated the README with the technology stack, preset/encoder behavior,
  measured performance and authorized demo workflow. Corrected the focused
  pytest command syntax. The [final acceptance record](PERFORMANCE_OPTIMIZATION.md#phase-5---final-acceptance-and-release-preparation)
  includes the full measurements, exact PowerShell commands and PR handoff.

Release review still needs hosted CI and project approval. Throughput variability,
unlabeled accuracy, reflections, occlusion fragmentation and extended resource
qualification remain open. No release or remote repository action was taken.
The final local checkpoint follows Phase 4 commit `5a3cb13` and uses the subject
`docs(release): record final acceptance and usage`. Local reports and screenshots
remain in ignored `outputs/phase5-acceptance/`.

## Feature release checkpoint - Per-person artifacts and semantic filenames

- Confirmed identities use `records/<person_id>/<source_frame>/` for observation
  metadata and retained images. The shared runner continues to select one source crop
  per identity. Storage rejects duplicate observations and rolls back incomplete batches.
- The existing parsing masks produce indexed parsing PNGs, semantic binary masks, and
  transparent part PNGs. Part PNGs require both crop and mask retention. Confirmed
  people retain metadata when parsing or image retention is disabled. See the
  [storage layout and provenance conventions](storage.md#per-person-artifacts).
- `persons.json` indexes observation metadata by person and source frame. Existing
  JSONL records, CSV columns, and ZIP exports resolve the new relative paths. The
  dashboard gallery can still serve earlier flat JPEGs and the new nested JPEGs.
- The lightweight pytest suite passed 568 tests with eight expected skips and 100%
  `src.core` coverage. All three offline pretrained integration cases passed,
  including the CPU and CUDA sample runs. Ruff lint and format, dashboard JavaScript
  syntax, and Git whitespace checks passed.
- Confirmed sources do not carry a detector confidence score. JSON retains confidence
  values supplied by the parsing result. Part and parsing PNGs add encoding and archive
  work when retained. This checkpoint did not measure comparative throughput.

The dashboard artifact explorer and live capture are separate feature tasks.

## Feature release checkpoint - Live camera and stream input

- The CLI and loopback dashboard explicitly select local camera or RTSP, HTTP, or HTTPS
  input. Both use the shared runner and its existing ordered sequential and threaded
  stages. Each run creates fresh tracking and export state.
- A separate OpenCV capture process keeps native open, read, and release calls outside
  the analysis workers. The reader requests one frame at a time through a single shared
  frame slot. A stopped or timed-out capture releases that process. The session has a
  finite frame limit and reconnect budget, and capture delivery FPS is reported separately
  from processing throughput and output playback FPS.
- Live defaults retain structured metadata. Operators can enable visual retention
  explicitly. The dashboard reuses the bounded preview store and keeps the most recent
  eight live job snapshots. Older exports remain local on disk.
- The lightweight pytest suite passed 588 tests with eight expected skips and 100%
  `src.core` coverage. Focused reruns covered the dashboard, worker shutdown, and an
  opted-in AVI export. Ruff lint and format, dashboard JavaScript syntax, and Git
  whitespace checks passed.
- Windows tests mocked camera, RTSP, and HTTPS devices. The HTTP test decoded an actual
  loopback MJPEG stream through OpenCV. Physical webcam, live RTSP/HTTPS endpoints, and
  real-model live CPU/CUDA runs remain unverified. The [manual webcam checklist](dashboard.md#manual-webcam-validation)
  covers explicit start, preview, stop, restart, and default retention.

Live input is ready for feature review. Dashboard artifact browsing and release qualification are
separate assigned tasks.

## Feature release checkpoint - Dashboard Person Explorer

- The dashboard lists active and saved sessions from its configured output root and
  pages and filters anonymous IDs within the selected session. The active list refreshes
  when the existing dashboard poll publishes a gallery revision. Initial discovery and
  explicit refresh are the only scans of the output root.
- Person views show available source metadata, attributes, and declared artifacts.
  Thumbnails load on demand, while the image viewer and per-person ZIP use the original
  stored files. The archive retains their session-relative paths. File resolution rejects
  traversal, cross-person paths, and symlinks.
- The explorer reads the existing person manifest and older dashboard reports. The nested
  storage layout from PR 25 is supported by synthetic contract tests and a local browser
  fixture. Producing new indexed parsing masks and part images depends on that storage PR.
- The lightweight pytest suite passed 567 tests with eight expected skips and 100%
  `src.core` coverage. Both Node behavior tests, Ruff lint and format, and Git whitespace
  checks passed. Browser checks at 1,280 px and 390 px exercised thumbnails, the original
  image viewer, combined filters, and missing-mask handling.

The next checkpoint is integration and regression qualification of the release features.

## Feature release checkpoint - Integration and regression review

The public `develop` commit `358bf4b` and `main` commit `a258585` have identical
source trees. This tree is the pre-feature baseline. The integration candidate
combines PRs 25, 26, and 27 in an isolated worktree. Merge resolutions preserve
the live controls, nested gallery links, and both sets of regression tests.

- The baseline passed 562 lightweight tests with eight expected skips. The
  candidate passed 601 with eight expected skips. Both met the 100% shared-core
  coverage gate. Both frontend behavior tests, dashboard JavaScript syntax, Ruff
  lint and format, and four offline pretrained tests passed on the candidate.
- The combined dashboard test confirms that a mocked camera session publishes
  one analyzed person, serves the same nested crop through the gallery and
  Explorer, produces a usable preview, and keeps person artifacts and a valid
  ZIP after cancellation. Older gallery file routes now use the same contained
  regular-file opens as the Explorer.
- The benchmark used the existing runner, pinned local models, Windows, an RTX
  4050 Laptop GPU, and matching 24-frame inputs from the bundled sample image.
  The warm-up prefix was 20 frames. Each retained-media median used two trials per
  execution mode and build with the same crop, mask, overlay and AVI retention
  settings. A separate metadata-only control used one trial per execution mode
  and build. An earlier baseline batch was substantially slower across multiple
  unrelated stages. The final warmed, matched batch is reported below.

| Workload and mode | Processing FPS, baseline → candidate | Median trial P95 frame latency | Peak sampled process RSS | Storage service time | Finalization time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Retained, sequential | 32.51 → 31.19 | 57.4 → 58.7 ms | 1,540 → 1,530 MiB | 27.9 → 59.6 ms | 287 → 435 ms |
| Retained, threaded | 44.70 → 42.38 | 214.6 → 239.6 ms | 1,542 → 1,546 MiB | 34.3 → 64.9 ms | 304 → 458 ms |
| Metadata only, sequential | 42.20 → 44.18 | 58.5 → 54.2 ms | 1,516 → 1,492 MiB | 3.2 → 5.2 ms | 109 → 128 ms |
| Metadata only, threaded | 52.74 → 51.51 | 172.0 → 174.2 ms | 1,542 → 1,519 MiB | 4.8 → 6.2 ms | 100 → 140 ms |

All retained trials processed 24 frames, confirmed and analyzed three people,
and verified 25 FPS playback. Both threaded queues kept their capacity of eight.
Median retained queue utilization changed from 7.7% to 6.9% for detection to
tracking and from 16.5% to 16.4% for tracking to output. A matching CLI run
verified the same person IDs, crop frames, timestamps, boxes, semantic labels,
attributes, and decoded class-mask pixels across builds.

Retained images increased from 30 files and 173 KB to 57 files and 365 KB when
indexed masks and semantic parts were added. The session ZIP grew from 3.76 MB
to 3.93 MB. OpenCV masked copies cut part assembly and PNG encoding from 15.7 ms
to 8.9 ms in a replay of the three selected crops with identical output pixels.
The retained workflow still takes longer because it produces more artifacts.
Archive replay saved about 10 ms when images were stored without recompression,
at a cost of about 40 KB per sample ZIP. The archive compression policy was kept.

The protected branches still require review and integration of the feature PRs.
Physical webcam stop and restart, authorized RTSP and HTTPS reconnects, and an
extended live and retained-export soak remain release checks. PR 24's main-only
source gate has a separate rollout and verification step.

## Recovery checkpoint for the Persian dashboard and feature consolidation

- Preserved the integration candidate's artifact, live-input, and Person Explorer
  commits and merged the existing release governance and documentation branches
  into the candidate in the primary checkout. Reused
  [PR 28](https://github.com/Vexonova-ai/DiDban-Sanat-Analysis-Humans/pull/28)
  and the linked issues. The localization changes are confined to dashboard
  presentation, its static assets, and the frontend and HTTP checks.
- Localized the Persian RTL interface using a central catalog and bundled
  Vazirmatn. Chrome at 1440 and 390 pixels verified layout, filters, the
  original-image dialog, and downloads. An actual 48-frame CUDA run of the
  bundled sample produced three confirmed IDs. One person's 20 declared files
  matched the stored bytes and the person ZIP passed integrity checks.
- Stopped physical webcam capture after 13 processed frames, then reopened it
  for a six-frame session. A loopback MJPEG stream recovered once from a forced
  disconnect and completed 48 frames. These live checks retained metadata only.
- The final lightweight suite passed 602 tests with eight skips and 100% shared-core
  coverage. The preceding inference suite passed 648 tests with three skips and
  100% shared-core coverage, including real CPU and CUDA model checks. The
  dashboard HTTP suite passed 23 cases including the added local font and locale
  route test. Three Node tests, Ruff lint and format, and Git whitespace checks
  passed.
- Matched CUDA trials used the same retained 48-frame AVI workload with a
  24-frame warm-up and three runs per mode. Median processing FPS was 11.30
  versus 10.05 sequentially and 16.54 versus 17.62 with workers, comparing
  the stable baseline with the candidate. Median trial P95 frame latency was
  247.1 versus 263.9 ms sequentially and 558.2 versus 614.4 ms with workers.
  Peak sampled process RSS was 1,522 versus 1,533 MiB sequentially and
  1,534 versus 1,557 MiB with workers. Both builds processed 48 frames per
  trial with 132 tracked observations, three confirmed IDs, zero abandoned
  or skipped frames, and verified 25 FPS AVI playback. The throughput ranges
  overlap and vary substantially across the short trials.
- Pending qualification covers authorized RTSP and HTTPS endpoints and an extended
  live and retained-export resource test. Chrome captures and local validation
  files are in ignored output paths.
- GitHub requires passing infrastructure CI and code-owner approval before the
  candidate can merge into develop. The PR author is the only listed code owner.
  After the review requirement is resolved through the approved repository
  process, verify the merged develop head and open the release PR from develop
  to main. Merge into main only after the project leader personally reviews the
  dashboard and explicitly authorizes promotion.

## Live performance checkpoint for issue #30

The [benchmark record](benchmark.md#live-preview-and-detector-precision-qualification)
compares the consolidated candidate with the performance branch. The baseline has
401 source frames at 30 FPS in the measured clip. A requested 300-frame prefix
accounts for ten seconds of the 13.37-second source.

- The dashboard waits for the next available JPEG independently of status updates.
  Capture remains ordered with a configurable live queue limit and no application
  frame dropping. Chrome reached a median 18.26 preview FPS and 76 ms estimated
  capture-read-to-display age. Physical camera processing decreased from 27.67 to
  20.36 FPS across the short trials. All measured camera runs used metadata-only
  retention.
- FP32 file processing reached 12.49 FPS from 11.33 FPS. Mean frame latency rose
  from 546 to 572 ms. The experiment preserved all 124 retained images and six
  person records. Keep FP32 as the default. Experimental detector FP16 changed
  two shoe attributes. The synchronous storage path remains appropriate for
  the measured workload.
- Local inference tests passed 654 cases with three skips and four warnings.
  Lightweight tests passed 607 cases with eight skips. Both reached the shared
  core coverage gate. Three frontend tests, Ruff lint, format and whitespace
  checks passed. Local measurements are under ignored `outputs/perf/`.
- Next steps are protected review following PR #28, longer controlled live runs,
  authorized network-stream qualification and labeled accuracy evaluation.
  The offline throughput target remains open.

## Persian dashboard usability checkpoint

- Reorganized the RTL dashboard around the source and start or stop controls. Moved
  detailed settings, model status, resource metrics and stage timing behind
  disclosure controls. Updated the central Persian catalog and served the original
  Bina Sanat Veera JPEG locally for navigation and the favicon.
- A fresh browser opens on a neutral preview. Startup distinguishes empty history,
  a missing prior selection and a retryable loading failure. Active jobs reconnect
  to their controls, in-memory completed jobs restore the results view, and retained
  sessions from a previous service instance open in Session History. These paths use
  existing job and explorer endpoints.
- Chrome verified desktop layouts at 1,440 and 1,366 pixels and mobile layouts at
  390 and 320 pixels. A fresh launch, empty history, missing selection, simulated
  service failure with retry, completed reload, and archived restore were exercised.
  A 48-frame CUDA run confirmed three people. For one selected person, all 20
  available files matched the retained bytes and the original image matched the
  declared source frame. The browser reattached to an active loopback MJPEG stream
  and stopped it through the live control. The live run used retention defaults.
- Pytest passed 650 tests with seven skips and 100% shared-core coverage. All six
  Node tests, Ruff lint, Ruff format, and the Git whitespace check passed. Chrome
  screenshots and generated validation files are under ignored output paths.
- This checkpoint covers the dashboard and loopback validation. Physical cameras,
  remote RTSP or HTTPS sources, and long-running qualification remain outside its
  validation. The next step is review of the dashboard in the existing integration
  workflow.

## Person Explorer workspace checkpoint

- Replaced the session selector with paged summary cards and the ID list with a
  visual gallery. Added six tabs, a zoomable image viewer, and individual downloads
  beside the person archive. Session metadata is limited to recorded fields.
  Existing explorer routes provide optional card projections and keep the original
  responses for other callers. Manifests and stored artifacts retain their formats.
- Chrome checks used two saved sessions, including a CUDA run with three analyzed
  people. All six tabs, session switching and refresh, combined filters, selected
  person and frame references, image navigation and zoom, and individual and ZIP
  downloads were exercised. All 20 declared files for the selected person matched the
  retained bytes. The enlarged viewer filled the browser viewport when headless
  Chrome declined native fullscreen permission.
- Layout checks at 1,440, 1,366, 820, 390, and 320 pixels found no page-width overflow.
  Browser screenshots are under the ignored output directory. Sessions with disabled
  retention display a missing-image state and keep their available metadata.
- Pytest passed 651 tests with seven skips and 100% shared-core coverage. The six
  Node tests and Ruff lint, format, and Git whitespace checks passed. The next step
  is dashboard review in the existing branch workflow.

## Full-file and continuous-live lifecycle checkpoint

- The dashboard and main analysis CLI now process from the beginning of a file to EOF
  or run a live source until cancellation or an unrecoverable capture failure.
  The dashboard uses a single analysis workflow with independent retention choices.
  Bounded benchmark and legacy diagnostic runs retain explicit frame limits. Existing
  programmatic and HTTP options remain compatible.
- Automatic device selection verifies FP32 on the default CUDA device. A recognized
  device or allocation failure during model preparation retries on CPU before decoding
  frames. Diagnostics show CPU availability, CUDA device memory, compute capability,
  and effective device and precision. Automatic FP16 remains disabled following the
  measured output differences. Live dashboard profiling keeps aggregate timings.
- Chrome completed a 401-frame file at EOF and verified all 401 exported frames at
  source playback rate. The automatic CUDA FP32 run analyzed six people. Their source
  frames, clothing attributes, and 124 retained images and masks matched the qualified
  FP32 reference. RTL controls were checked at desktop and mobile widths.
- A loopback network stream processed 310 frames and finalized on stop. A forced
  disconnect exhausted two reconnect attempts and finalized the available 45-frame
  prefix as failed. The physical webcam stopped and reopened, with 9 and 8 frames
  finalized in the two runs. Two local RTSP sessions also stopped and finalized,
  with 19 and 15 frames. Camera verification retained structured metadata only.
- The inference environment passed 656 tests with seven skips. The lightweight
  environment passed 613 tests with eight skips. Both met the 100% shared-core
  coverage gate. All six Node tests, Ruff lint, Ruff format, and Git whitespace checks
  passed. A focused rerun passed 13 lifecycle and hardware checks. The next step is
  protected review of the existing pull request into develop. Remote RTSP and
  long-duration resource qualification remain release checks.

## Artifact viewer checkpoint

- Extended the shared Person Explorer viewer with full-resolution files, fit and
  actual-size scaling, pointer panning, recorded metadata, and same-frame artifact
  selection. The dashboard and explorer galleries use lazy thumbnails and the
  existing artifact endpoints. Stored categorical masks are displayed with
  nearest-neighbor scaling and remain unchanged on download.
- Verified saved artifacts in Chrome at desktop and mobile sizes. The checks
  exercised zoom, drag, fit, actual size, artifact navigation, expanded viewing, and
  Escape. Screenshots are in the ignored local output directory. The Python suite
  passed 656 tests with seven skips, and all six Node tests passed. The next step
  is dashboard review in the existing branch workflow.

## Performance checkpoint for #30 and PR #31

- Commit `1d9f481` adds guarded PyTorch CUDA graph replay to the owned YOLOv8n
  and OSNet adapters, sets each ordered FIFO default to one waiting packet,
  and bounds live resource and capture-to-result telemetry. The benchmark
  rejects comparisons across different graph settings. Identity association,
  parsing, output formats, FP32 defaults and cancellation semantics are unchanged.
- See [measurements and method](benchmark.md#fp32-cuda-graph-qualification).
  Across three Chrome runs per file configuration, median processing rose from
  12.83 to 17.06 FPS at 1440p and from 16.54 to 30.21 FPS at 720p. Normalized
  manifests and all 924 retained images across the two sources matched.
  Short webcam throughput decreased from 27.20 to 25.67 FPS. The longer
  camera check confirmed no people. Local RTSP exercised actual parsing.
  CPU-only runs on a confirmation-heavy prefix were below one FPS.
- Python 3.12 inference suite passed 669 tests with seven skips. The lightweight
  suite passed 618 with 16 skips. Both met 100% shared-core coverage. All six
  Node tests passed. Ruff lint, format and whitespace checks passed. Chrome
  exercised desktop and mobile viewports. Private inputs, captures, outputs and
  raw profiles stay outside Git.
- Next checkpoint is protected review on the existing branch. External RTSP,
  larger hardware coverage, labeled accuracy and multi-hour stability still need
  qualification. No release or merge is authorized.
