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

1. Check that all four model-readiness indicators say READY.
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
  Multi-worker queues, live cameras, audio preservation and cross-video galleries are
  not part of this test dashboard.

## Local artifacts and access

Uploads are stored under `outputs/dashboard/uploads`. Each run receives an independent
directory under `outputs/dashboard` containing annotated.webm, report.json, preview
images, selected clothing crop overlays, masks, JSONL records and results.zip.
The archive excludes the original uploaded video. These are local private artifacts,
ignored by Git. They are retained until you remove them; stop analysis before cleaning
up a run or its upload. Model embeddings are never written to disk.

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
