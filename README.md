# DiDban-Sanat-Analysis-Humans

A modular, local computer vision project for person detection, anonymous within-video
tracking, clothing segmentation, storage and evaluation.

**A local video-testing dashboard now connects detection, tracking, confirmation,
clothing analysis and storage.**

The objective is independently testable object-oriented components with SOLID boundaries,
stable contracts and a reviewed integration workflow. The current application processes
video sequentially in a background job; multi-worker queues remain future work.

## Try the dashboard

With the documented inference environment and local model weights ready:

```powershell
uv run --no-sync python -m scripts.dashboard
```

Open **http://127.0.0.1:8765**, choose a video, set a frame limit, and select **Run analysis**.
Compare original and annotated video, inspect confirmed clothing crops, and download
the video, masks and JSON report. All uploads and results stay on this computer.
See [dashboard setup and testing](docs/dashboard.md) for model setup, limitations and
the exact validation performed. Runtime checks are not real-world accuracy measurements.

## Standalone video analysis

```powershell
uv run --no-sync python -m scripts.analyze_video data/authorized-video.mp4 --live --export
```

Use `--headless` for console-only processing. See [the standalone CLI guide](docs/cli.md)
for configuration, keyboard controls, output formats, and examples.

## Benchmark sequential and threaded execution

```powershell
uv run --no-sync python -m scripts.benchmark data/authorized-video.mp4 --device cuda --max-frames 300 --repeats 3
```

See [benchmarking and profiling](docs/benchmark.md) for the warm-up policy, metric
definitions, resource sampling and machine-readable JSON report.

## Future architecture

```mermaid
flowchart LR
  Video --> Detection[VideoReader / YOLOv8 / Crops]
  Detection --> Packet[DetectionPacket]
  Packet --> Q1[Bounded Queue 1]
  Q1 --> Tracking[ByteTrack / OSNet / Identity / Buffer]
  Tracking --> Person[ConfirmedPerson: 15 valid frames]
  Person --> Q2[Bounded Queue 2]
  Q2 --> Fashion[SegFormer / Masks / Attributes]
  Fashion --> Result[FashionResult]
  Result --> Storage[Storage and Evaluation]
```

Three future workers own detection, tracking, and fashion/storage respectively.
See [architecture and unresolved policies](docs/architecture.md).

## Technology and initial models

Python 3.12, uv, PyTorch 2.9.0, torchvision 0.24.0, NumPy, OpenCV, Ultralytics,
Transformers, Pillow, YAML, pytest/pytest-cov, Ruff, Git and GitHub Actions.
The optional inference extra keeps CI lightweight.

Candidates: YOLOv8 yolov8n.pt (person, size 640), ByteTrack, OSNet osnet_x1_0,
and [mattmdjaga/segformer_b2_clothes](https://huggingface.co/mattmdjaga/segformer_b2_clothes).
See the [model registry](docs/model_registry.md) for pending compatibility, provenance,
category and license checks. No model weights are included or downloaded by setup.

## Repository structure

```text
.github/           CI, issue templates and pull request template
src/core/          Shared schemas, abstract interfaces and exceptions
src/detection/     Video decoding, person detection and crops
src/tracking/      ByteTrack, OSNet and anonymous session identities
src/buffer/        Quality selection and once-per-session confirmation
src/fashion/       Clothing segmentation and optional colors
src/pipeline/      Sequential runner and local browser dashboard
src/storage/       Masks, JSON records, rendering and evaluation
tests/            Synthetic fixtures, fakes, unit and contract integration tests
configs/          Provisional pipeline.yaml
scripts/          Environment diagnostics, inference checks and dashboard launcher
docs/             Architecture, contracts, setup, ownership and workflow
data/ weights/ outputs/  Ignored local artifacts, with tracked placeholders
```

## Setup and validation

Install uv with `winget install --id astral-sh.uv --exact` on Windows, or follow the
[uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).
From a checkout of the approved bootstrap changes:

```powershell
uv python install 3.12
uv venv --python 3.12
uv sync --locked
uv run --no-sync python scripts/check_environment.py
uv run --no-sync pytest -v
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
```

This installs only infrastructure dependencies. For inference, install your verified
local torch 2.9.0 and torchvision 0.24.0 wheels, then synchronize using:

```powershell
uv sync --locked --extra inference --inexact --no-install-package torch --no-install-package torchvision
uv run --no-sync python scripts/check_environment.py --inference
```

Follow the complete [portable wheel setup](docs/development_guide.md) first. Never
commit local paths or wheel files. Bare uv sync/run can remove or replace supplied
builds: always use the guarded sync and `--no-sync` in the inference environment.

## Team responsibilities and contribution

Roles 01-05 own detection, tracking/ReID/buffer, fashion, integration, and storage/evaluation.
See [ownership, target files, inputs and acceptance criteria](docs/module_responsibilities.md).
Feature branches target develop through Conventional Commits, passing CI and reviewed
PRs. main is stable. See the [beginner Git workflow](docs/git_workflow.md) and AGENTS.md.
Breaking shared contracts require a dedicated PR and project leader approval.

## Status and limitations

Only infrastructure, passive contracts, ABCs and test doubles exist. Contract conventions
are documented, not runtime-enforced. No feature accuracy, production performance,
model compatibility or GPU memory suitability is claimed. Buffer thresholds/expiration,
attribute schema, tracker integration and lifecycle policies remain unresolved. Full
video annotation needs original frame and tracking data beyond the confirmation contract.
See [data contracts](docs/data_contract.md) and the validation record for measured checks.

## License and privacy

The existing MIT LICENSE is preserved. Third-party software, checkpoints and datasets
have separate terms requiring review. Use anonymous identities scoped to each video.
Human parsing and face segmentation are not facial recognition. No facial recognition
or persistent cross-video identity database is planned. Keep inference local, restrict
sensitive video access, minimize retention, and never commit recordings, personal images,
weights, embeddings or generated results. Phase 0 introduces no telemetry or cloud upload.
