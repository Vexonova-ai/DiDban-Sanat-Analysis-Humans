# Video testing dashboard

The dashboard runs locally at http://127.0.0.1:8765. It combines the existing modules
without changing shared data contracts. One background analysis runs at a time;
the browser remains responsive while models load and frames are processed.

## Start

From the repository folder, with the local inference environment already installed:

```powershell
uv run --no-sync python -m scripts.dashboard
```

Open the printed local URL. Keep the terminal running. Stop it with Ctrl+C.
The Windows `start_dashboard.cmd` launcher runs the same command.
Use `--port 8766` if the default port is occupied; open the newly printed URL.

1. Check that all enabled model-readiness indicators say READY. Explicitly disabled
   optional stages are marked OFF.
2. Choose or drop a video, up to 512 MB. MP4 is recommended for the original browser
   preview; AVI/MOV/MKV support depends on installed browser and decoder codecs.
3. Start with 300 frames and Auto compute. Auto selects CUDA when available.
4. Select Run analysis. Inspect live progress, anonymous session IDs and confirmations.
5. Compare Original and Analysis. Completed annotated video is browser-playable WebM.
   Review clothing crops and use Download results for a ZIP archive.

Stopping is cooperative: the current model operation finishes before processing
stops. A cancelled run provides partial video and records when any frames completed.
Errors appear explicitly; no synthetic inference is substituted for missing models.
Refresh reconnects to the current job while the same server remains running.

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
- The first `max_frames` decoded frames are processed. Constant-rate video is assumed.
  Detection, tracking and fashion/storage overlap in three threads with two bounded
  eight-packet queues by default. Live cameras, audio preservation and cross-video galleries
  are not part of this test dashboard.

## Runtime configuration

The dashboard loads `configs/pipeline.yaml` at startup. To use another configuration,
pass `--config` followed by its path, then restart the dashboard after any changes.
The validated `RunOptions` object is also available to programmatic `VideoRunner` callers.
The three existing browser controls override the run's frame limit, requested device
and annotated output width; other stage settings come from the loaded configuration.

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
| `pipeline.queue_size` | `8` | Maximum packets per FIFO in threaded mode. |
| `pipeline.execution_mode` | `threaded` | Three overlapping stages or the same stages executed sequentially for comparison and diagnosis. |
| `storage.save_masks`, `save_crops`, `save_overlays`, `save_preview`, `save_video` | `true` | Independent retention switches for images and annotated video. |
| `storage.retain_uploads` | `true` | Keep server-generated uploaded videos for repeated runs; false discards them after each job and on orderly shutdown. |

The local model filenames and OSNet architecture remain selectable using the existing
dashboard command-line flags. The SegFormer checkpoint remains pinned to the documented
revision. Image retention switches are active; model-name and output directory entries
remain reference values, with checkpoint and output paths selected by launcher flags.
Current processing uses FP32 model inference; FP16 is not enabled.

## Local artifacts and access

Uploads are stored under `outputs/dashboard/uploads`. Each run receives an independent
directory under `outputs/dashboard` containing report.json, persons.json, persons.csv,
categories.csv, aggregates.csv, JSONL records, results.zip and enabled image/video
artifacts. See [storage and retention details](storage.md).
The archive excludes the original uploaded video. These are local private artifacts,
ignored by Git. Enabled artifact types are retained until you remove them. Stop analysis
before cleaning an active session. Model embeddings are never written to disk.

Live preview uses a latest-only JPEG held in memory (at most 960 pixels on either side
and 2 MiB of encoded data). The dashboard serves it through the existing authenticated
`preview.jpg` artifact URL. Status includes `preview_frame`, the zero-based source frame
of the last successful preview. The browser requests a new image only when that frame
changes. A slow HTTP reader retains its immutable image while processing continues.
If encoding fails, progress displays a warning and the previous preview remains available.

With `save_preview: true`, the preview remains available after completion, cancellation or failure until a new job
starts or the service exits. Earlier jobs have their own results and exports; their live
preview URLs return 404 after eviction. For completed runs and runs cancelled after
processing frames, the archive includes the last successfully encoded preview, if any,
as `preview.jpg`. With `save_preview: false`, live publication remains available during
processing, then the in-memory snapshot is released and no JPEG is archived.
The report records the last sampled source frame and whether it was saved. No standalone JPEG is written
for live preview publication. This avoids the Windows sharing violation that previously
occurred when replacing an open `preview.jpg` during an HTTP response.

The HTTP server binds only to 127.0.0.1, checks the Host and Origin, uses a same-site
session cookie, limits uploads, and serves only approved artifact names. It is a
local testing tool, not an internet-facing multi-user service. No new dependencies,
external fonts, analytics or remote UI assets are introduced.

## Validation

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

## Threading and performance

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
shoes). Coverage is not model confidence. Attribute flags and stored masks retain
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
