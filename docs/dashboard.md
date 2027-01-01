# Human analytics dashboard

The dashboard runs locally at http://127.0.0.1:8765. It combines the existing modules
without changing shared data contracts. One background analysis runs at a time;
the browser remains responsive while models load and frames are processed.

Open <http://127.0.0.1:8765>. The interface is Persian and right-to-left. It
serves [Vazirmatn v33.003](https://github.com/rastikerdar/vazirmatn/releases/tag/v33.003)
locally under the bundled [SIL Open Font License](../src/pipeline/fonts/OFL.txt).
The original Bina Sanat Veera logo is served locally in the header navigation and
as the browser favicon.
Model names, identifiers, file paths, and stored filenames retain their original
representation. The Persian display catalog is in
[`dashboard_fa.js`](../src/pipeline/dashboard_fa.js).

## Start

From the repository folder, with the local inference environment already installed:

```powershell
uv run --no-sync python -m scripts.dashboard
```

Open the printed local URL. Keep the terminal running. Stop it with Ctrl+C.
The Windows `start_dashboard.cmd` launcher runs the same command.
Use `--port 8766` if the default port is occupied; open the newly printed URL.

1. On first launch, use the source panel to start an analysis. The header shows
   whether the models are ready and opens Technical Diagnostics for details.
2. Choose or drop a video, up to 512 MB. MP4 is recommended for the original browser
   preview; AVI/MOV/MKV support depends on installed browser and decoder codecs.
3. Choose Start Analysis next to the source controls. A file is decoded in order
   from its beginning through EOF. The dashboard shows a frame count and progress
   against the source metadata when available. Completion includes pending exports.
4. Follow analysis progress, anonymous session IDs and confirmations. The defaults
   use the full detection, tracking, and clothing pipeline with FP32 inference.
5. Compare the original video and analysis result. When enabled, the annotated preview is available during
   processing, and retained WebM or compatible H.264 MP4 output supports playback when processing completes.
   Review anonymous confirmation cards, garment prevalence and dominant color counts.
6. Use Saved Outputs to control whether video, crops, overlays, masks,
   final preview and source upload are retained. The downloads panel provides
   individual JSON/CSV files, the annotated video when enabled, and the complete ZIP.

Session History opens the saved results and per-person files. On reload, the dashboard
reattaches to an active analysis if one is running. Otherwise it restores the previous
selection when the in-memory job or saved results are available. A missing previous
selection and a temporary loading failure have different messages. The latter
provides a retry action.

## Live input

Select **Local camera** or **Network stream** in the source panel. Enter the
OpenCV camera index or an authorized stream URL, then select **Start Analysis**.
The dashboard opens the source only after that action. **Stop live analysis** cancels
the capture. The Analysis tab uses the existing local JPEG preview and shows the
connection state and any source error. Technical Diagnostics shows delivered capture
FPS, processing FPS, and the browser preview rate.

Live selection sets a 30 FPS preview ceiling and clears image and video retention settings.
The actual rate depends on capture, processing and browser delivery. The live reader requests one frame per read and the two
worker queues each hold at most one waiting packet by default. Set `live.queue_size`
to adjust this bound up to `pipeline.queue_size`. A slow consumer applies backpressure.
Every delivered frame retains its order. A capture driver or network source can
buffer or lose frames before OpenCV returns them, outside the application counters.
Choose retention explicitly in Saved Outputs if you need saved images or video.
The browser clears the stream URL after starting the job. The server keeps it out of
status, reports, and capture diagnostics. Structured results remain local.

Live sessions run continuously. Stop Live Analysis interrupts pending capture, joins
the processing workers, and finalizes the artifacts for the processed frames. A
connection or read failure is retried within the configured total reconnect budget.
When that budget is exhausted, the dashboard reports the connection failure and any
available partial results. `live.open_timeout`, `live.read_timeout`, `live.reconnect_attempts`, and
`live.fallback_fps` in `configs/pipeline.yaml` control capture. The existing bounded
pipeline applies backpressure to the live reader. The reader requests one frame at a time
and does not maintain a separate queue. Buffering and frame drops inside a device, stream,
or driver are outside the application's statistics. The dashboard keeps the eight most
recent live job snapshots in memory. Earlier retained exports remain in the local output
directory.

### Manual webcam validation

1. Connect an authorized webcam and choose index `0`, or the index configured by your OS.
   Confirm that the camera stays idle before you select **Start Analysis**.
2. Verify that the status changes to connected, the Analysis preview updates, and
   the frame counter advances without a planned total.
3. Select **Stop live analysis**. Verify that processing stops and the camera can be
   reopened. Start again and verify the frame counter begins a new session.
4. Verify that a default ZIP has structured outputs and no retained visual artifacts.
   Try an unused camera index and confirm that the connection fails within the configured
   retry budget.

## Analysis and output settings

The dashboard uses one analysis workflow. File input retains the configured artifacts
by default. Live input writes structured results and makes image and video retention
opt-in through Saved Outputs. Retention choices apply independently of detection,
tracking, and clothing inference.

Technical Diagnostics shows the effective device and precision for the run, available
logical CPU resources, and CUDA-visible devices with GPU memory and compute capability.
Automatic selection checks that the default CUDA device can execute FP32. On a
recognized CUDA startup or allocation failure, the runner retries model preparation
on CPU before processing frames. Explicit device requests remain available through
the runtime configuration. The qualified configuration stays at FP32 on CUDA and CPU.
Experimental detector FP16 remains an explicit engineering option, subject to the
compatibility and output-validation requirements in the benchmark record.

Preview resolution, overlay controls, and encoder preferences remain in the runtime
configuration. Explicit NVENC requires MP4 and a compatible standalone FFmpeg
executable. Configure its path using `storage.ffmpeg_path`. Existing programmatic
callers retain their explicit run options.

## Reading the visualization and metrics

Teal boxes and C identify confirmed anonymous session IDs. Amber boxes and
P identify pending IDs. Labels display both the anonymous ID (ID) and tracker ID (T).
The configured box and current-frame mask switches affect annotated video and preview
rendering. Mask opacity controls both frame overlays and retained
segmentation crop images. Retaining those crop images is independent of
the frame overlay switches. The class colors are stable across frames,
gallery overlays and the segmentation class legend. Garment color swatches
represent the estimated dominant clothing color, independently of class
overlay colors.

Current-frame masks appear only when the selected garment observation
matches that frame and tracked crop. Historical selected crops remain in
the gallery with their source frame, timestamp and confirmation frame.
Cards retained without images display metadata and garment badges.
On completion with visual retention disabled, the Analysis view provides
session counts and a direct results download.

- Active tracks and pending IDs describe resolved tracks in the latest
  processed frame, or the last processed frame after completion. Confirmed
  IDs are cumulative within one session, and analyzed identities count
  completed clothing results. Reflections and fragmented tracks can create
  additional session IDs, so these counts cannot establish unique physical people.
- Source FPS and output playback FPS describe media rates. Processing FPS
  counts completed analysis frames over processing wall time.
- Preview display FPS measures unique loaded JPEG updates in the visible
  browser analysis view over their observed time span. It is unavailable
  until at least two previews load. It is independent of video playback.
- Encoder submission FPS is the reciprocal of measured mean submission
  time. It describes the writer service rate, including possible pipe
  backpressure, and can exceed analysis FPS or actual internal codec
  throughput. The terminal report identifies the selected encoder and
  verified video playback FPS.
- Frame latency includes pipeline queue waits. Processing time excludes
  setup and final artifact verification. Total runner wall time includes
  setup, processing and finalization, with model warm-up reported separately
  in the terminal runtime profile.

The existing status polling and resource sample intervals are retained.
The UI requires no additional metrics requests.

Stopping is cooperative: the current model operation finishes before processing
stops. A cancelled run provides partial video and records when any frames completed.
Errors appear explicitly; no synthetic inference is substituted for missing models.
Refresh reconnects to the current job while the same server remains running.
The original browser-local video must be selected again after a page refresh.
The upload itself can also be cancelled while the file is in transit.

## First-time inference setup

Follow development_guide.md to install the supplied local PyTorch 2.9.0 and compatible
torchvision 0.24.0 wheels. Never replace those builds through a bare synchronization.

```powershell
uv sync --locked --extra inference --inexact --no-install-package torch --no-install-package torchvision
uv run --no-sync python scripts/check_environment.py --inference
```

Supply these local assets; the dashboard never downloads weights automatically:

- `weights/yolov8n.pt`: official Ultralytics YOLOv8n checkpoint.
- `weights/osnet_x1_0_msmt17.pth`: compatible person-ReID checkpoint, documented in tracking.md.
- Cached `mattmdjaga/segformer_b2_clothes` revision
  `584abc1e1d260e23c0fc627c5217a09b2b461046`, documented in fashion.md.

For other checkpoint locations, pass `--detector-weights` and `--reid-weights`.
The OSNet architecture can be selected with `--reid-model` when its checkpoint matches.
Restart the dashboard after adding missing assets. Readiness verifies file/cache and
package availability; incompatible files or unavailable requested GPUs are reported
when inference starts. See model_registry.md and upstream terms before deployment.

The YOLOv8n artifact used for local validation came from the official
[Ultralytics assets v8.3.0 release](https://github.com/ultralytics/assets/releases/tag/v8.3.0).
Observed SHA-256:
`f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`.
This is the observed download checksum, not a separately authenticated vendor checksum.
All weights remain outside Git.

## What the results mean

- A session identity is an anonymous appearance association within this one video.
  Track loss or appearance changes can create extra IDs; it is not a count of unique
  physical people and not facial recognition.
- Clothing analysis runs after 15 distinct valid observations. Tiny people, short clips
  or unstable detections may produce tracks without any clothing confirmations.
- Each clothing card preserves its selected source frame. Its masks are not projected
  onto later frames. The annotated video shows current tracking boxes and only masks
  whose source frame matches the current frame.
- Colors are masked-pixel heuristics. Neither confidence nor real-world accuracy is
  inferred from runtime success. Evaluate with authorized, manually labeled video.
- Processing FPS excludes model initialization. It includes decoding and frame processing;
  startup can be slower than subsequent frame processing.
- Files run through decoder EOF. Live capture runs until stopped or the retry budget
  is exhausted. Detection, tracking and fashion/storage overlap in three threads.
  Each FIFO holds one waiting packet by default. Backpressure preserves delivered
  frame order. See [profiling and CUDA qualification](benchmark.md#fp32-cuda-graph-qualification).

## Runtime configuration

The dashboard loads `configs/pipeline.yaml` at startup. To use another configuration,
pass `--config` followed by its path, then restart the dashboard after any changes.
The validated `RunOptions` object is also available to programmatic `VideoRunner` callers.
Browser controls initially reflect the loaded configuration and can override the frame
limit, requested device, annotated output width, video export and image/upload retention
for a run. Other stage settings come from the loaded configuration.

| YAML setting | Default | Effect |
| --- | --- | --- |
| `detection.image_size` / `detection.confidence` | `640` / `0.1` | YOLO inference size and person detection threshold. |
| `detection.device` / `fashion.device` | `auto` / `auto` | Initial shared device request. Explicit CPU and CUDA choices must agree. Auto resolves to CUDA when available, otherwise CPU. |
| `tracking.use_reid` | `true` | OSNet appearance association. Set `false` for explicit ByteTrack-only session IDs when appearance matching is unavailable or unnecessary. |
| `tracking.reid_refresh_frames` | `15` | Interval between appearance-gallery refresh attempts for known tracks. New tracks still require an initial valid embedding when ReID is enabled. |
| `buffer.confirmation_frames` | `15` | Number of distinct valid observations required per anonymous person. |
| `buffer.ttl_seconds` / `buffer.max_pending` | `30.0` / `256` | Incomplete observation expiry and pending-person capacity. |
| `buffer.min_crop_pixels` / `buffer.min_sharpness` | `64` / `0.0` | Quality eligibility thresholds. |
| `fashion.enabled` | `true` | One fashion inference per confirmed identity; `false` disables clothing inference while leaving tracking and confirmation active. |
| `pipeline.queue_size` | `1` | Maximum packets per FIFO in threaded mode. |
| `pipeline.execution_mode` | `threaded` | Three overlapping stages or the same stages executed sequentially for comparison and diagnosis. |
| `pipeline.preview_max_side` / `pipeline.preview_fps` | `960` / `2.0` | Longest preview side and maximum JPEG publication rate, independently configurable from export size and source FPS. A rate of zero disables live preview. |
| `pipeline.resource_sample_interval` | `2.0` | Dashboard host/GPU sample interval in seconds. |
| `pipeline.warmup_models` | `true` | Prepare a newly loaded compatible inference runtime with artificial inputs before processing frames. |
| `storage.save_masks`, `save_crops`, `save_overlays`, `save_preview`, `save_video` | `true` | Independent retention switches for images and annotated video. |
| `storage.video_format` / `storage.video_encoder` | `webm` / `auto` | Annotated video container and encoder preference. Set MP4 for runtime NVENC selection when supported. |
| `storage.ffmpeg_path` | `null` | Optional standalone FFmpeg executable path, discovered on PATH by default. |
| `storage.retain_uploads` | `true` | Keep server-generated uploaded videos for repeated runs; false discards them after each job and on orderly shutdown. |

The local model filenames and OSNet architecture remain selectable using the existing
dashboard command-line flags. The SegFormer checkpoint remains pinned to the documented
revision. Image retention switches are active; model-name and output directory entries
remain reference values, with checkpoint and output paths selected by launcher flags.
FP32 is the default. Detector precision also accepts experimental FP16 on CUDA
devices with compute capability 7.0 or newer. OSNet and SegFormer use FP32.
CPU and unsupported GPUs use FP32. A runtime error during FP16 prediction triggers
a fresh FP32 checkpoint load and one retry on the same frame. The report records
the requested detector precision, effective precision and runtime model dtypes.

## Local artifacts and access

### Person Explorer

Open **Session History** from the header or below the analysis results. The session
cards show the recorded status, source type, save time, analyzed count, and processing
duration when available. Select a session to browse its people in a paged gallery.
Enter part of an anonymous ID and select a segmentation category to combine the
filters. An anonymous ID applies only to its own session.

The selected person's overview shows the source crop, indexed parsing mask, and
segmentation overlay when retained. Use the remaining tabs for semantic regions,
individual category masks, clothing attributes, source-frame provenance, and stored
files. The selected tab loads image thumbnails on demand. Open an image for the
original-resolution viewer. It supports drag or touch scrolling when zoomed, fit to
screen, actual-size viewing, fullscreen, artifact navigation, and original downloads.
The viewer shows recorded person, category, and source-frame metadata alongside
decoded image dimensions. The artifact selector switches among available views from
the same source frame. **Download person ZIP** packages available files with their session-relative
paths. The stored-files tab also offers individual downloads.

The active list updates from the dashboard's existing job polling when new confirmed
people appear. The final manifest can also include unconfirmed observations, which
may have no retained images. Saved sessions use `persons.json` or an older
`report.json` if available. Older sessions can show their existing crops, overlays,
and masks. Indexed parsing masks, extracted regions, and per-observation JSON appear
when they were saved. Disabled retention and missing files have explicit states.

The explorer discovers session directories directly under the dashboard output root
on first use. New completed dashboard jobs are indexed automatically. Use
**Refresh sessions** after copying supported dashboard sessions into the output root.
The explorer requests paged card metadata from the existing endpoints. Historical
summary fields are cached by manifest revision. Gallery thumbnails reference the
selected source frame and report unavailable images when no declared crop or overlay
is accessible. Indexed mask thumbnails use nearest-neighbor sampling to preserve
their label values.
File access uses only paths declared for the selected session and person. The explorer
rejects traversal and symbolic links in artifact paths.

Uploads are stored under `outputs/dashboard/uploads`. Each run receives an independent
directory under `outputs/dashboard` containing report.json, persons.json, persons.csv,
categories.csv, aggregates.csv, JSONL records, results.zip and enabled image/video
artifacts. See [storage and retention details](storage.md).
The archive excludes the original uploaded video. These are local private artifacts,
ignored by Git. Enabled artifact types are retained until you remove them. Stop analysis
before cleaning an active session. Model embeddings are never written to disk.

Live preview uses a latest-only JPEG held in memory (960 pixels on the longest side
by default and at most 2 MiB of encoded data). Preview size and publication rate are
configurable in the existing analysis controls. The dashboard serves it through the existing authenticated
`preview.jpg` artifact URL. Status includes `preview_frame`, the zero-based source frame
of the last successful preview. During analysis the browser supplies `?after=N`
with the most recently displayed frame ID, starting at -1. The server waits up to
750 ms for a newer snapshot and returns HTTP 204 on timeout. A slow HTTP reader
retains its immutable image while processing continues.
If encoding fails, progress displays a warning and the previous preview remains available.
The request uses the reported version, then reads the actual source frame from
`X-Preview-Frame`. The browser makes at most one preview request at a time and skips
preview downloads while viewing the original or when the tab is hidden. A visible
analysis view renews a three-second preview-interest lease with `preview=1` on
status requests. The backend renders and encodes a live preview only when that
lease is active and the configured wall-clock publication interval has elapsed.
A hidden or disconnected viewer stops renewing its lease and preview work ceases
when the lease expires. All analysis frames continue through the ordered pipeline.
Status polling occurs every 500 ms during visible processing, every 2.5 seconds in a hidden tab, and
stops on terminal states. The incremental `gallery_from` query returns only new gallery
records plus the current status. Refresh starts at offset zero. The original full status
response remains available without the query.

With `save_preview: true`, the preview remains available after completion, cancellation or failure until a new job
starts or the service exits. Earlier jobs have their own results and exports; their live
preview URLs return 404 after eviction. For completed runs and runs cancelled after
processing frames, the archive includes the final processed frame's JPEG when encoding
succeeds, even with live preview disabled. With `save_preview: false`, live publication remains available during
processing, then the in-memory snapshot is released and no JPEG is archived.
The report records the last sampled source frame, publication/skip counts and whether it was saved. No standalone JPEG is written
for live preview publication. This avoids the Windows sharing violation that previously
occurred when replacing an open `preview.jpg` during an HTTP response.

The HTTP server binds only to 127.0.0.1, checks the Host and Origin, uses a same-site
session cookie, limits uploads, and serves only approved artifact names. It is a
local testing tool, not an internet-facing multi-user service. No new dependencies,
external fonts, analytics or remote UI assets are introduced.

## Validation

To run the Person Explorer checks, use the existing Python test environment and Node's
built-in test runner. The browser assets remain plain HTML, CSS, and JavaScript.

```powershell
uv run --no-sync pytest -q -o addopts= tests/unit/test_person_explorer.py tests/unit/test_dashboard.py
node --test tests/frontend/test_person_explorer.cjs
```

On 2026-12-17, the full local suite passed 448 tests with two opt-in pretrained tests
skipped. Ruff lint and format checks passed. New tests cover HTTP session/origin
boundaries, streamed uploads, range downloads, invalid settings, concurrent-run
rejection, cancellation, error recovery, crop provenance and actual WebM round trips.
Model fakes are confined to tests. Prior pretrained OSNet/SegFormer checks are documented
in tracking.md and remain separately runnable.

The browser was tested with an uploaded 30-frame synthetic shape video and real local
YOLO/OSNet initialization. It completed, displayed honest zero-person results, and
downloaded an archive containing a playable annotated video and report. This checks
the UI and execution path, not real people-video accuracy. OpenCV logs a harmless
VP80 tag fallback while successfully writing and decoding WebM on the tested setup.

Phase 6 validation on 2026-12-20 used isolated Microsoft Edge at desktop and mobile
widths. A 120-frame synthetic shape run on the real CUDA runtime completed at 25.94
processing FPS with 49.18 ms mean frame latency. Refresh restored the running job,
the ZIP and individual exports were available, and a subsequent run was cancelled.
A separate test-only synthetic inference run verified the populated gallery, image
toggle and clothing charts. The full suite passed 545 tests with two opt-in tests
skipped; see [PROGRESS.md](PROGRESS.md) for all measurements and limitations.

## Threading and performance

The dashboard reports source and output playback FPS separately from processing throughput.
Its mean and latest frame latency measure successful source decoding through completion,
including bounded-queue waits. Each stage reports host-observed mean call time in
milliseconds. Dashboard timings avoid per-operation CUDA synchronization to preserve
normal execution overlap. For synchronized timing, percentile distributions and controlled
comparisons, use the separate benchmark command.

Queue depth and peak depth are recorded at data-packet mutations. A zero queue depth
can mean steady processing; sequential runs have no transport queues. CPU and RAM
samples use optional psutil, and physical GPU load and VRAM use local nvidia-smi when
available. Process CPU is expressed relative to one core and may exceed 100 percent.
Unavailable readings are displayed as a dash. Resource readings describe the host or
physical device as labeled and are sampled independently of inference. The retained
report includes the final stage and latency telemetry when dashboard profiling is active.

The gallery loads each confirmed identity once, including metadata-only confirmations
when clothing inference is disabled. Clothing prevalence and approximate color counts
use the source-aligned session aggregates. The gallery preserves selected and
confirmation frame numbers and only fetches retained images.

The HTTP job thread handles fashion inference, rendering and storage. Two dedicated
workers handle detection/decoding and tracking/ReID. Ordered bounded queues apply
backpressure; a normal completed run processes each decoded frame once. Queue limits
bound packet counts, and each incomplete person retains one best crop. Cancellation
stops queue waits, joins started producers and releases abandoned packet references
before resetting session state. An in-progress native operation must return before its
worker can finish. Failed worker operations, including reader cleanup, propagate to the job.
The optional sequential mode uses the same stage functions without intermediate queues.

Threads overlap native inference and I/O, but a shared GPU can remain the bottleneck.
They do not guarantee real-time speed. Inference models are reused for subsequent runs
with the same resolved device and compatible model settings, while tracker, gallery
and buffer state remain independent. Changing the resolved device or model settings
reloads the models. The first clothing confirmation after loading includes lazy
SegFormer initialization. Processing FPS includes
that lazy load but excludes the initial detector and ReID setup. Use CUDA and compare
identical clips/frame limits when measuring performance. Small or occluded people
can still produce missed detections or unstable identities; threading does not fix
model accuracy. Original/Analysis switching preserves each video's playback position.

Annotated output defaults to a maximum width of 1280 pixels to reduce VP8 encoding
cost on high-resolution inputs. Select Original resolution to preserve output size,
or 640 pixels for a quick preview. This changes only the rendered video, not detection,
tracking, selected clothing crops or stored masks. No upscaling is performed.
Reports include per-stage elapsed seconds (overlapping, not additive wall time) and
the effective run options for reproducible comparisons. `decoded_frames` counts frames
successfully read, `detected_frames` and `tracked_frames` count completed stage calls,
and `frames` counts processed annotated frames (written to video when export is enabled).
`abandoned_frames` is decoded minus processed frames, which can be nonzero after
cancellation. `skipped_frames` is zero in
the current architecture; detection and tracker advancement occur for each input frame.

## Inspecting missing body or clothing regions

The card list now includes every predicted foreground category, including regions
below the attribute extractor's 1% crop-area presence threshold. Previously those
small regions were hidden in the list even when their masks existed (for example,
shoes). The segmentation details label below-threshold garment predictions explicitly,
including those close to 1% that would round up for display. Coverage is crop area.
Attribute flags and stored masks retain
their existing semantics. Overlay colors are stable by category across people;
colored chip borders provide a legend. Use Show original crop to compare segmentation
with the actual selected source image.

SegFormer is semantic human parsing, not a pose or full-body visibility model. It
can mislabel occluded parts and include another person inside an overlapping crop.
The quality selector ranks sharpness and area; it does not guarantee a complete body.
These are remaining model limitations, not corrected accuracy claims. A specific
failing clip, frame and expected region are needed for a labeled regression case.

Validation of this update: 120 frames from one local 2560x1440 clip using CUDA completed
with two confirmed session identities. The threaded original-resolution run measured
1.01 processing FPS; 1280-pixel output measured 9.85 FPS on first use and 12.51 FPS on a
repeat using cached models. Runs were sequential, not a controlled benchmark; startup
cache effects and output size differ, so this does not isolate a threading speedup.
Private input and result artifacts remain outside Git. Accuracy was not measured.
