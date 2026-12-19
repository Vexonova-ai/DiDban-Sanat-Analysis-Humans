# Human analytics upgrade progress

## Phase status

| Phase | Status |
| --- | --- |
| 0 - Audit and planning | Completed |
| 1 - Windows preview reliability | Awaiting authorization |
| 2 - Pipeline performance and architecture | Pending |
| 3 - Standalone CLI and visualization | Pending |
| 4 - Benchmarking and profiling | Pending |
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
