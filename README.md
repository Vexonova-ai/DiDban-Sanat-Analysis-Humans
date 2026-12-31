# DiDban-Sanat-Analysis-Humans

A local, modular computer vision system for detecting people in video, tracking anonymous session identities, and analyzing clothing with pretrained models. The project provides a responsive browser dashboard, a standalone OpenCV/console CLI, structured session exports, and reproducible performance benchmarking through one shared Python pipeline.

Its objectives are ordered video analysis, source-aligned clothing results, practical throughput on local CPU and CUDA hardware, optional visual retention, and transparent reporting of processing costs and model limitations.

## Dashboard demo

See the [release-candidate guide](docs/FEATURE_RELEASE.md) for per-person artifacts,
webcams, authorized streams, Person Explorer, configuration, and validation status.

![Visual Analysis Mode showing processing metrics and annotated tracks](docs/images/dashboard-demo.jpg)

![Session gallery showing SegFormer overlays, garment coverage, and source-frame details](docs/images/gallery-demo.jpg)

The demo uses a short clip made from the bundled [Ultralytics sample image](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/assets/bus.jpg).

## Technology stack

| Component | Technology |
| --- | --- |
| Runtime and dependency management | Python 3.12, uv, PyTorch 2.9.0, torchvision 0.24.0 |
| Detection, tracking and appearance | Ultralytics YOLOv8n, ByteTrack via `trackers`, OSNet via torchreid |
| Human parsing and image processing | Transformers SegFormer B2, OpenCV, NumPy, Pillow |
| Presentation and export | Local Python HTTP server, HTML/CSS/JavaScript, OpenCV GUI, optional FFmpeg CLI |
| Tests and linting | pytest, pytest-cov, Ruff |

## Features

- YOLOv8 person detection with original-frame coordinates and independent crops.
- ByteTrack tracking, optional OSNet appearance association, and anonymous IDs scoped to one video.
- Configurable confirmation after 15 distinct valid observations by default; the best valid source crop is selected automatically.
- SegFormer B2 human parsing, category masks, crop-area coverage, presence flags, approximate dominant garment colors, and aggregate clothing statistics.
- Ordered three-worker processing with bounded queues and backpressure, a sequential comparison mode, reusable and optionally warmed model runtime, CPU/CUDA selection, and cooperative cancellation.
- Dark responsive dashboard with uploads, latest-frame JPEG preview, progress, model readiness, person gallery, clothing analytics, queue and host resource monitoring, and artifact downloads.
- Headless or live OpenCV processing, optional annotated WebM/AVI/MP4 export, runtime encoder probing, and configurable image retention.
- JSON, CSV, JSONL, lossless masks and session ZIP exports with source-frame provenance.
- Benchmarks with actual throughput, source/output FPS, frame latency percentiles, stage timings, queue utilization, frame accounting, and available CPU/RAM/GPU/VRAM statistics.

## Architecture

```mermaid
flowchart LR
    V[Local video] --> D[Decode and YOLO detection]
    D --> Q1[Bounded detection queue]
    Q1 --> T[ByteTrack, optional OSNet, identity and buffer]
    T --> Q2[Bounded tracking queue]
    Q2 --> F[SegFormer, storage, rendering and encoding]
    F --> O[Session metadata and artifacts]
    F --> P[Latest JPEG or live display]
    O --> A[Dashboard, CLI and benchmark]
    P --> A
```

The job thread consumes tracking packets and owns parsing, persistence and rendering; dedicated detection and tracking threads produce them. Both queues default to eight packets, including frames with zero detections to preserve ordering. The sequential mode uses the same stage functions. Models are reused for compatible runs; tracking, buffer and gallery state are initialized independently per video. The OpenCV live window runs on the calling thread, with its own synchronized display boundary. The browser dashboard uses a loopback-only standard-library HTTP server, incremental gallery updates and a bounded in-memory preview.

See [architecture](docs/architecture.md), [data contracts](docs/data_contract.md), and [engineering ownership](docs/module_responsibilities.md).

## Project structure

```text
src/core/          Shared schemas, interfaces and exceptions
src/detection/     Video reader, YOLO detector, preprocessing and crops
src/tracking/      ByteTrack, OSNet, session identity manager
src/buffer/        Quality selection and confirmation
src/fashion/       SegFormer, mask and attribute extraction
src/pipeline/      Runtime, bounded transport, dashboard, preview, profiling and benchmark
src/storage/       Rendering, records, masks, aggregates and evaluation
scripts/           Dashboard, CLI, benchmark and model/environment diagnostics
configs/           Runtime YAML configuration
tests/            Unit tests, test-only fakes and integration tests
.github/           CI and contribution templates
docs/             Setup, contracts, implementation guides and upgrade checkpoints
data/ weights/ outputs/  Ignored local input, checkpoints and generated results
```

## Installation

### Requirements

- Python 3.12, uv, Git, and a compatible OS/architecture. Local validation used Windows x86-64.
- PyTorch 2.9.0 and torchvision 0.24.0 for inference. CPU is supported; CUDA requires an NVIDIA GPU, a compatible driver and CUDA-enabled wheels. The validated build was `+cu128` on an RTX 4050 Laptop GPU.
- OpenCV, Ultralytics, Transformers, NumPy, Pillow and torchreid are installed via the inference extra. A local display is needed for `--live`; headless processing needs no GUI. Optional system sampling depends on available providers such as psutil and `nvidia-smi`.
- Local model assets and an authorized video. Plan disk space for uploads, masks and annotated video; model weights and outputs stay outside Git.

Install uv if needed from the [official installation guide](https://docs.astral.sh/uv/getting-started/installation/). Windows PowerShell example:

```powershell
winget install --id astral-sh.uv --exact
uv --version
uv python install 3.12
uv venv --python 3.12
```

Run the rest of the commands from the repository root. Skip environment creation if your existing Python 3.12 environment works.

### Inference environment and local PyTorch wheels

Follow the [development guide](docs/development_guide.md). If torch and torchvision are already working at the required versions, retain them. Otherwise obtain compatible verified wheels for your OS, Python 3.12 ABI and desired CPU/CUDA build. The following optional installation method uses supplied local wheels; enter their directory and exact filenames interactively:

```powershell
$wheelDirectory = Read-Host "Directory containing compatible local wheels"
Get-ChildItem -LiteralPath $wheelDirectory -Filter '*.whl'
$torchWheelName = Read-Host "Exact verified torch wheel filename"
$visionWheelName = Read-Host "Exact verified torchvision wheel filename"
$torchWheel = Join-Path $wheelDirectory $torchWheelName
$visionWheel = Join-Path $wheelDirectory $visionWheelName
uv pip install --python .venv/Scripts/python.exe $torchWheel $visionWheel
```

With the compatible wheels installed, synchronize all other inference dependencies and verify native operations:

```powershell
uv sync --locked --extra inference --inexact --no-install-package torch --no-install-package torchvision
uv run --no-sync python scripts/check_environment.py --inference
```

Use the guarded sync for every subsequent inference synchronization and `uv run --no-sync` for application commands. On Unix the equivalent environment interpreter is `.venv/bin/python`, with Unix-compatible wheels and shell syntax. If suitable wheels are unavailable, consult the official [PyTorch installation instructions](https://pytorch.org/get-started/locally/) and obtain approval before replacing the local build. The environment checker exercises native CPU operations and CUDA when available; pretrained tests are separate.

### Lightweight developer and CI environment

Use a separate environment so the infrastructure dependency sync preserves your inference installation. The hosted CI job uses Ubuntu and the `vision-tests` dependency group.

```powershell
$env:UV_PROJECT_ENVIRONMENT = '.venv-ci'
uv sync --locked --group vision-tests
uv run --no-sync python scripts/check_environment.py
uv run --no-sync pytest -q
Remove-Item Env:UV_PROJECT_ENVIRONMENT
```

The lightweight environment supports synthetic decoder, pipeline, storage and HTTP tests without pretrained model dependencies.

## Model downloads and configuration

Download the authorized artifacts manually before inference. Review upstream license and dataset terms for your intended use. The application expects the following defaults:

| Stage | Model and local location | Source |
| --- | --- | --- |
| Detection | `weights/yolov8n.pt` | [Ultralytics assets v8.3.0 release](https://github.com/ultralytics/assets/releases/tag/v8.3.0), select `yolov8n.pt` |
| Tracking | ByteTrack from the installed `trackers` package | Included dependency, no checkpoint |
| Appearance association | OSNet x1.0, MSMT17-combineall, `weights/osnet_x1_0_msmt17.pth` | [Upstream model zoo](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO), [checkpoint](https://drive.google.com/file/d/1IosIFlLiulGIjwW3H8uMRmx3MzPwf86x/view) |
| Human parsing | `mattmdjaga/segformer_b2_clothes`, pinned revision `584abc1e1d260e23c0fc627c5217a09b2b461046` | [Hugging Face model](https://huggingface.co/mattmdjaga/segformer_b2_clothes) in the local Hugging Face cache |

After reviewing the model terms, run the explicit SegFormer diagnostic once with network access to populate the cache and test the checkpoint. It processes an artificial image and saves local test artifacts. Omit this download step when the pinned cache already exists.

```powershell
uv run --no-sync python -m scripts.check_fashion --device auto --revision 584abc1e1d260e23c0fc627c5217a09b2b461046
uv run --no-sync python -m scripts.check_fashion --device auto --offline --revision 584abc1e1d260e23c0fc627c5217a09b2b461046
```

The second command verifies offline access. Dashboard, standalone CLI and benchmark load local checkpoints/cached files without automatic model downloads. The model registry records the verified checkpoint provenance and observed SHA-256 fingerprints ([model registry](docs/model_registry.md)). Optional ByteTrack-only and fashion-disabled runs are supported; they omit the corresponding model requirement.

## Run the dashboard

```powershell
uv run --no-sync python -m scripts.dashboard
```

On Windows, `.\start_dashboard.cmd` launches the same application. Open **http://127.0.0.1:8765** in your browser. The service binds to loopback and accepts one processing job at a time.

1. Check model readiness, select or drop a video (maximum 512 MiB), and choose Auto, CPU or CUDA.
2. Select **Performance Mode**, **Visual Analysis Mode** or **Full Export Mode**. Customize the frame limit (default 300), output width, preview, overlays, encoder and image/upload retention preferences.
3. Select **Run analysis**. Inspect active tracks, confirmed and analyzed identities, throughput, latency, queue depth and host resources. Switch between original and analysis views. Performance Mode disables visual outputs by default.
4. Review confirmed-person cards and clothing statistics, then download the ZIP, annotated video or structured files. Use **Cancel analysis** when needed; active native inference must finish before shutdown.

```powershell
uv run --no-sync python -m scripts.dashboard --port 8766 --config configs/pipeline.yaml --output outputs/dashboard
```

Dashboard flags: `--port`, `--config`, `--output`, `--detector-weights`, `--reid-weights`, `--reid-model`. Defaults are port 8765, `configs/pipeline.yaml`, `outputs/dashboard`, and the default local checkpoints above. Refresh reconnects to an existing session while the server remains running. Ctrl+C stops the local service. See the [dashboard guide](docs/dashboard.md).

### Processing presets

| Preset | Preview default | Retention and video output |
| --- | --- | --- |
| Performance Mode | Off (640 px maximum side if enabled) | Structured results only |
| Visual Analysis Mode | 4 FPS, 960 px maximum side | Selected crops, overlays and final preview; video and mask files disabled |
| Full Export Mode | 2 FPS, 960 px maximum side | Crops, overlays, masks, final preview and MP4 with automatic encoder selection |

All three presets discard the server upload copy by default. Inference settings are shared, and individual visual/retention settings can be overridden. Confirmed IDs and clothing statistics are per-session observations. Reflected people and fragmented tracks can increase the anonymous ID count. The dashboard identifies garment regions below the 1% presence threshold in the segmentation details.

## Standalone CLI

Replace `data/authorized-video.mp4` with a video you are authorized to process.

```powershell
# Headless processing of the full input (no annotated video by default)
uv run --no-sync python -m scripts.analyze_video data/authorized-video.mp4 --headless
# Live OpenCV display with GPU selection
uv run --no-sync python -m scripts.analyze_video data/authorized-video.mp4 --live --device auto
# Headless annotated WebM export on CUDA
uv run --no-sync python -m scripts.analyze_video data/authorized-video.mp4 --device cuda --export --format webm --max-frames 300
# Annotated MJPG AVI export with live display
uv run --no-sync python -m scripts.analyze_video data/authorized-video.mp4 --live --export --format avi
# H.264 MP4 with NVENC when a compatible FFmpeg executable and GPU are available
uv run --no-sync python -m scripts.analyze_video data/authorized-video.mp4 --device cuda --export --format mp4 --encoder auto
# Sequential CPU run retaining metadata only
uv run --no-sync python -m scripts.analyze_video data/authorized-video.mp4 --device cpu --execution-mode sequential --metadata-only --max-frames 300
# ByteTrack-only tracking with clothing analysis disabled
uv run --no-sync python -m scripts.analyze_video data/authorized-video.mp4 --no-reid --no-fashion
```

Space pauses/resumes live presentation; Q, Esc, window close or Ctrl+C requests cancellation. Headless runs print progress and aggregate stage timings. Annotated output frames carry person/track IDs and masks on their matching source frame. Rendering is performed for the visual outputs that need it. Output playback uses source FPS without audio. CLI exit codes are 0 (completion or requested frame limit), 130 (cancellation), 2 (invalid arguments/settings), and 1 (runtime failure). A premature decoder end fails the session and can preserve a verified partial export. The report distinguishes ambiguous or inaccurate source frame-count metadata.

### CLI arguments

| Argument | Meaning/default |
| --- | --- |
| `video` | Authorized local video path when using file input |
| `--camera INDEX`, `--stream [URL]` | Explicit local camera or authorized RTSP, HTTP, or HTTPS input. See [live input usage](docs/cli.md#camera-and-network-streams). |
| `--live`, `--headless` | Live window or default headless mode |
| `--device auto\|cpu\|cuda` | Auto selects CUDA if available, otherwise CPU |
| `--max-frames N` | 1–20,000 when specified; omission processes full input |
| `--export`, `--no-export` | Annotated video on/off (standalone default off) |
| `--format webm\|avi\|mp4` | VP8 WebM (configured default), MJPG AVI or H.264 MP4 |
| `--encoder auto\|software\|nvenc\|opencv` | Format-compatible encoder preference. Auto probes NVENC for MP4 and falls back when possible |
| `--ffmpeg-path PATH` | Optional standalone FFmpeg executable, discovered on PATH by default |
| `--output PATH` | Parent of unique sessions; `outputs/cli` |
| `--output-width 0\|640\|1280\|1920` | Maximum rendered width (1280); 0 preserves size |
| `--config PATH` | `configs/pipeline.yaml` |
| `--detector-weights PATH` | `weights/yolov8n.pt` |
| `--reid-weights PATH`, `--reid-model NAME` | OSNet checkpoint and `osnet_x1_0` variant |
| `--fashion-model ID`, `--fashion-revision REV` | Pinned SegFormer cache model/revision |
| `--execution-mode threaded\|sequential`, `--queue-size N` | Stage mode and FIFO capacity |
| `--image-size N`, `--confidence FLOAT` | Detector size and confidence threshold |
| `--confirmation-frames N`, `--buffer-ttl SEC`, `--min-sharpness FLOAT` | Confirmation and quality/expiration settings |
| `--reid-refresh-frames N` | Appearance update interval |
| `--no-reid`, `--no-fashion` | Disable corresponding optional inference |
| `--save-masks`, `--no-save-masks` | PNG mask retention |
| `--save-crops`, `--no-save-crops` | Selected source JPEG retention |
| `--save-overlays`, `--no-save-overlays` | Segmentation overlay JPEG retention |
| `--save-preview`, `--no-save-preview` | Final preview retention |
| `--preview-max-side N`, `--preview-fps FPS` | Independent JPEG resolution and live publication limit (960 pixels and 2 FPS by default, 0 FPS disables live publications) |
| `--warmup-models`, `--no-warmup-models` | Synthetic inference warm-up for a newly loaded compatible runtime (enabled by default) |
| `--metadata-only` | Override all image and video retention options to preserve metadata only |
| `--help` | Display actual argument choices |

The legacy `scripts.check_tracking` diagnostic also uses the shared runner with its sequential, 300-frame and AVI defaults. See the [CLI guide](docs/cli.md).

## Benchmark and profiling

```powershell
uv run --no-sync python -m scripts.benchmark data/authorized-video.mp4 --device auto --max-frames 300 --repeats 3
uv run --no-sync python -m scripts.benchmark data/authorized-video.mp4 --device cuda --max-frames 300 --warmup-frames 30 --repeats 3 --synchronize-cuda
```

The benchmark shares model/configuration and retention flags with the CLI except live/headless and execution-mode selection; it always compares both modes headlessly. Additional options are `--repeats` (3 per mode), `--warmup-frames` (30), `--sample-interval` (1 second), `--synchronize-cuda` (off), `--export` (off), and `--output` (`outputs/benchmarks`). Use identical settings and sufficient warm-up for comparison. Each trial warms a fresh runtime on the same prefix; measurements reset identities and reuse warmed models. The benchmark reports whether fashion actually ran during warm-up. Temporary artifacts are cleaned and a versioned `benchmark-<id>.json` is retained.

Processing FPS is completed frames divided by processing wall time; total FPS includes initialization/finalization. Source FPS is input metadata, playback FPS is encoder rate, render service FPS measures rendering calls, and live display FPS is based on actual presentations. Decode-to-completion latency includes queue waits. Reports include stage service samples and mean/P50/P95/P99, queue peak and time-weighted occupancy, processed/abandoned frame counts and optional resources. CUDA synchronization changes timing/overlap; compare only identical settings. Ratios are withheld for incompatible or incomplete trials. See [benchmark metrics and policy](docs/benchmark.md).

For annotated export, a compatible standalone FFmpeg executable enables faster VP8
and H.264 encoding. Supply its path via `--ffmpeg-path` or the YAML configuration.
The encoder is selected by a real encode/decode probe at the requested size and
playback rate. The report records submission latency, finalization, playback
verification, codec, backend, fallback reasons and file size. See the measured
[video encoding optimization results](docs/PERFORMANCE_OPTIMIZATION.md).

| Format | Encoder selection and playback |
| --- | --- |
| MP4/H.264 | Auto probes `h264_nvenc`, then `libx264`, then compatible OpenCV writers. Explicit `nvenc` requires successful runtime probing. |
| WebM/VP8 | Auto/software prefer standalone FFmpeg `libvpx` with real-time settings, otherwise probe the OpenCV VP8 writer. |
| AVI/MJPEG | OpenCV MJPEG writers are the available implementation. Download AVI for local playback when the browser lacks support. |

`software` skips the NVENC candidate. `opencv` restricts selection to OpenCV writers. A selected encoder must pass an actual geometry/FPS probe, and the complete exported frame sequence is verified at finalization. If an encoder fails while writing, the incomplete video is discarded and the session fails. Encoder availability varies by FFmpeg build, GPU and driver.

For acceptance testing with `data/video2.mp4`, use the commands and measurement conditions in [the final acceptance record](docs/PERFORMANCE_OPTIMIZATION.md#phase-5---final-acceptance-and-release-preparation). Keep cold CLI process measurements separate from warm benchmark and dashboard sessions. Preview, display, encoding and output verification have different costs, and the source playback rate is independent of processing throughput.

### Measured performance

On Windows with an RTX 4050 Laptop GPU, the final matrix used 300 frames of the
same 30 FPS clip, 1280 × 720 video output where enabled, and three warmed trials
per condition. Values below are medians. Each completed trial processed all 300
frames with zero skipped or abandoned frames.

| Condition | Processing FPS | Runner end-to-end FPS |
| --- | ---: | ---: |
| Headless CUDA, sequential / threaded | 11.52 / 13.30 | 11.41 / 13.16 |
| Headless CPU, threaded | 0.79 | 0.79 |
| OpenCV live, CUDA | 29.91 | 29.58 |
| Dashboard Performance / Visual Analysis / Full Export | 12.19 / 12.44 / 11.80 | 12.07 / 12.21 / 11.07 |
| WebM VP8 / AVI MJPEG | 12.11 / 12.49 | 11.60 / 11.43 |
| MP4 software H.264 / NVENC H.264 | 11.53 / 12.34 | 10.97 / 11.63 |

The cache-cold CUDA trial took 29.67 s, including 12.01 s of startup. Warm
headless CUDA processing varied from 13.10 to 47.02 FPS. Actual output verified
NVENC availability with the tested FFmpeg 7.1 build. The [acceptance record](docs/PERFORMANCE_OPTIMIZATION.md#phase-5---final-acceptance-and-release-preparation)
includes individual trials, historical comparisons, latency distributions,
resource telemetry, encoder timing and playback checks.

## Runtime configuration

Edit `configs/pipeline.yaml` or supply `--config`. The runner validates supported settings; browser/CLI overrides take precedence where exposed.

| YAML key | Default | Effect |
| --- | --- | --- |
| `detection.image_size`, `detection.confidence` | 640, 0.1 | YOLO inference size and threshold |
| `detection.device`, `fashion.device` | auto, auto | Shared CPU/CUDA selection; explicit devices must agree |
| `tracking.algorithm` | bytetrack | Supported tracker |
| `tracking.use_reid`, `tracking.reid_refresh_frames` | true, 15 | Appearance association and refresh interval |
| `buffer.confirmation_frames` | 15 | Distinct valid observations required |
| `buffer.ttl_seconds`, `buffer.max_pending` | 30.0, 256 | Incomplete buffer expiry and capacity |
| `buffer.min_crop_pixels`, `buffer.min_sharpness` | 64, 0.0 | Crop quality eligibility |
| `fashion.enabled` | true | Parse each confirmed identity once |
| `pipeline.workers`, `pipeline.queue_size` | 3, 8 | Fixed threaded worker count and bounded FIFO capacity |
| `pipeline.execution_mode` | threaded | Threaded or sequential processing |
| `pipeline.preview_max_side`, `preview_fps` | 960, 2.0 | Demand-driven JPEG size and publication rate |
| `pipeline.resource_sample_interval` | 2.0 | Dashboard resource-monitor sampling interval in seconds |
| `pipeline.warmup_models` | true | Warm newly initialized inference models before analysis |
| `pipeline.draw_boxes`, `draw_masks`, `mask_opacity` | true, true, 0.55 | Tracking labels and current-frame garment overlay visibility/opacity |
| `storage.save_masks`, `save_crops`, `save_overlays`, `save_preview`, `save_video` | true | Default retained artifacts; CLI export defaults independently to off |
| `storage.video_format`, `storage.video_encoder` | webm, auto | Container and encoder preference |
| `storage.ffmpeg_path` | null | Optional local standalone FFmpeg executable |
| `storage.retain_uploads` | true | Dashboard upload retention; false removes job upload at terminal state |

`detection.model`, `tracking.reid_model`, `fashion.model`, `storage.output_dir` and `storage.save_json` are descriptive/reference entries; select model and output locations through entry-point flags, and structured metadata is always written when processing reaches finalization. Frame limits, rendered width and video format are entry-point options. The live preview is available during processing even with final preview retention disabled.

## Results and output formats

Each job uses a unique session directory. Dashboard sessions are under `outputs/dashboard/<job-id>` (uploads in `outputs/dashboard/uploads`), standalone sessions under `outputs/cli/session-<id>`, legacy runs under `outputs/tracking-check-<id>`, and benchmark reports under `outputs/benchmarks`. All are ignored by Git.

| Artifact | Contents |
| --- | --- |
| `report.json` | Effective configuration, resolved device, counts, timing, aggregation and artifact references |
| `persons.json` | Versioned session metadata for observed identities, confirmation and optional fashion result |
| `persons.csv` | One row per observed identity, source/confirmation frames, counts and retained image references |
| `categories.csv` | Predicted category rows with garment flag, pixel count, coverage, presence, color and retained mask path |
| `aggregates.csv` | Category/color counts, explicit denominators and ratios |
| `records/results.jsonl` | One source-aligned fashion observation per analyzed identity; attributes, mask paths and crop metadata |
| `records/…/*.png` | Optional lossless binary masks (0/255) |
| `person-<id>-source.jpg`, `person-<id>.jpg` | Optional source crop and segmentation overlay |
| `annotated.webm`, `annotated.avi` or `annotated.mp4` | Optional verified annotated video with tracking and source-aligned overlays |
| `results.zip` | Packaged retained session artifacts and optional sampled `preview.jpg` |

Coverage is mask area divided by selected crop area. Presence uses the default 1% threshold; garment prevalence uses analyzed identities, while mean present coverage uses people with that category present. Colors are masked-pixel estimates with an explicit unknown bucket. Body categories retain coverage but are excluded from garment totals. IDs may repeat across independent sessions; join data using session ID, person ID and source frame. For precise fields and failure/retention semantics see [storage](docs/storage.md).

## Validation and tests

```powershell
uv run --no-sync pytest -q
uv run --no-sync pytest -q -o 'addopts=' tests/integration
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
```

Use the inference environment for all four opt-in pretrained tests (requires the local weights/cache):

```powershell
$env:RUN_PRETRAINED_INTEGRATION = '1'
$env:REID_WEIGHTS_PATH = (Resolve-Path weights/osnet_x1_0_msmt17.pth).Path
$env:YOLO_WEIGHTS_PATH = (Resolve-Path weights/yolov8n.pt).Path
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
uv run --no-sync pytest -q -o 'addopts=' tests/integration/test_pretrained_tracking.py tests/unit/tracking/test_reid_model.py::test_real_osnet_smoke
```

The focused commands override the full-suite core coverage gate. Run the full suite before submission. Optional encoder tests require `TEST_FFMPEG_PATH` and, on a compatible NVIDIA system, `TEST_NVENC_FFMPEG_PATH`, each set to the absolute path of a verified standalone FFmpeg executable. See [validation](docs/validation.md) and [upgrade progress](docs/PROGRESS.md) for actual checks, measurements and limitations.

## Screenshots and demo videos

Use authorized sample footage and set image/upload retention according to the demonstration's purpose. For a dashboard screenshot, run Visual Analysis Mode and switch to the Analysis view. Capture the window with Windows Snipping Tool and save it under an ignored directory such as `outputs/demo/`. For a demo video, select Full Export Mode or run the following command using your authorized input and a compatible FFmpeg executable:

```powershell
uv run --no-sync python -m scripts.analyze_video data/authorized-video.mp4 --device cuda --export --format mp4 --encoder auto --output-width 1280 --max-frames 300 --output outputs/demo
```

Open the verified `annotated.mp4` inside the generated session directory. Inspect the playback, annotations, and any sensitive content before sharing. Keep input videos, screenshots, generated exports and model assets out of Git. Share only appropriately authorized and reviewed material through the project's approved channels.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Missing model/readiness check | Verify the default weights/cache or pass the corresponding local paths. Run the offline SegFormer diagnostic and restart the dashboard after adding assets. |
| CUDA unavailable or native torchvision import fails | Run the inference environment checker; confirm the driver and matching Python/OS/CUDA wheels. Use `--device cpu` when CUDA is unavailable. Reinstall only incompatible packages with the guarded setup. |
| Wrong torch version after sync | Use the guarded sync command, verify the local wheels, and run application commands with `--no-sync`. |
| Video cannot be opened, FPS unavailable, or encoder error | Verify the file path and supported decoder. Inspect the encoder fallback reasons, use `--format avi`, or omit `--export`. Browser playback supports WebM and compatible H.264 MP4. AVI remains downloadable. |
| Dashboard port occupied | Use `--port 8766` and open the printed loopback address. |
| Preview errors on Windows | The current preview is a bounded in-memory JPEG, eliminating the old `preview-next.jpg` replacement race. Refresh the browser or restart the local service after any failure. A preview encoding failure is reported while analysis continues. |
| No confirmed people/clothing | Try a longer clip with sufficiently visible people and valid crops; confirmation requires repeated valid tracked observations. Check `fashion.enabled` and model readiness. |
| Low throughput or high latency | Use CUDA when compatible, select Performance Mode, reduce the preview rate or output width, and use the benchmark to identify bottlenecks. Model warm-up and initialization account for cold-start overhead. |
| Display unavailable | Use `--headless`; a live CLI requires native OpenCV GUI support. |
| Output directory already contains files | Use an independent empty session directory or a parent directory through the CLI; the shared runner refuses nonempty session destinations. |

## Limitations and privacy

This is a local video-analysis research and engineering workspace. Confirmation and appearance association are heuristic. Reflections can be detected as people, and occlusion or track loss can fragment an identity. Real-world accuracy, long-term tracking under occlusion, color quality across lighting and prolonged resource stability require authorized labeled moving-person footage and additional evaluation. The system uses FP32 inference, one clothing result per confirmed identity, and constant-rate video export without audio. Periodic clothing refresh and production multi-user serving remain open. Queues limit packet counts, with actual RAM and VRAM depending on frame sizes, crop sizes, and models. Native inference must return for cooperative cancellation. Abrupt shutdown or storage failure may leave partial outputs. Inaccurate container metadata can make decoder EOF ambiguous. Hosted CI was not executed in the final validation phase.

Use authorized footage and private output locations. Keep image retention only as needed through dashboard options or `--metadata-only`. Embeddings are held in memory per session. The project excludes facial recognition, persistent cross-video person identification and demographic inference. The local server uses session/Host/Origin checks and approved artifacts; it is intended for loopback use. Never commit inputs, images, embeddings, weights, credentials, personal paths or generated outputs.

## Contribution and Git workflow

1. Read [AGENTS.md](AGENTS.md), [data contracts](docs/data_contract.md) and [module responsibilities](docs/module_responsibilities.md). Work from `develop` in a feature branch; the upgrade uses `feature/human-analytics-v2`.
2. Keep changes scoped to the relevant owner, preserve shared contracts, use professional English and Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`). Contract changes require dedicated review and project leader approval.
3. Run the tests, Ruff lint, and format checks above. Record validation results and limitations. Keep fakes under tests.
4. Open feature PRs into `develop` and release PRs from `develop` into `main`. Follow the required CI and code-owner review process and link the relevant issue or milestone. See the [Git workflow](docs/git_workflow.md) and [repository permissions](docs/repository_permissions.md).

The original nine upgrade phases and subsequent five performance optimization phases are tracked in [UPGRADE_PLAN.md](docs/UPGRADE_PLAN.md), [PROGRESS.md](docs/PROGRESS.md) and [PERFORMANCE_OPTIMIZATION.md](docs/PERFORMANCE_OPTIMIZATION.md).

## License

This repository retains its [MIT license](LICENSE). Third-party libraries, checkpoint assets and datasets have independent terms; review the [model registry](docs/model_registry.md) before redistribution or deployment.
