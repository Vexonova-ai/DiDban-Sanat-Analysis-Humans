# Tracking, appearance association and confirmation

The tracking guide maps to five implemented components. The collaborator supplied
PersonTracker, ReIDModel and IdentityManager in PR #9. Completion adds QualitySelector,
PersonBuffer and a synchronous TrackingStage, with cross-module integration tests.
Shared schemas and abstract method signatures remain unchanged. No identity data is
persisted across videos. Appearance matching is anonymous clothing/body appearance,
not facial recognition or real-world identity identification.

## Processing and session lifecycle

Pass every DetectionPacket, including empty frames, to TrackingStage.process.
It returns resolved TrackedPerson observations and newly ConfirmedPerson crops.
All visible tracks are reserved before appearance association, preventing a new
track from taking an identity whose owner returns later in the same frame batch.
Embeddings are refreshed according to IdentityConfig; unknown poor-quality crops
are withheld until a valid embedding can be extracted. New competing tracks that
resemble the same lost identity are still resolved in call order; this is not global
multi-object appearance assignment. Ambiguous gallery matches get new identities.
Explicit ByteTrack-only mode uses the track ID as the anonymous session person ID,
with no appearance-based reassociation. The same confirmation quality rules apply.

Call TrackingStage.reset before each video, and create a fresh MaskStorage session.
Stage instances belong to a single worker. The shared video runner owns bounded
thread queues, cancellation and session lifecycle. The legacy verification script
invokes the shared runner in sequential mode by default. See [the standalone CLI
guide](cli.md) for threaded and live usage.

## Buffer and quality policy

- Confirm after 15 valid distinct frame observations by default; observations need
  not be consecutive. The required count is configurable.
- Score valid observations at arrival. Retain the best independent crop, replacing
  it only for a strictly better score, so ties preserve the earliest observation.
  Transfer that crop with its original frame ID, timestamp and bbox on confirmation.
- Send each anonymous person ID only once per video, even after pending TTL expiry.
- Expire incomplete observations after 30 seconds without a valid observation.
  Empty packets advance expiration. Keep at most 256 incomplete identities by
  default and one best crop each; capacity eviction removes the least recently
  observed entry.
- Default validity requires at least 64 crop pixels. Sharpness uses grayscale
  Laplacian variance; score combines log sharpness and log area. Top/left border
  contact halves the score. The shared schema lacks original frame dimensions,
  so bottom/right truncation and actual whole-body visibility cannot be inferred.
- The minimum sharpness is provisionally zero. TTL, capacity, quality thresholds,
  cosine threshold and ambiguity margin need calibration on controlled videos.
  These are configurable engineering defaults, not accuracy claims.

The confirmation set grows with distinct confirmed people until reset; pending
crop storage is bounded. An identity forgotten beyond the ReID retention window
may later receive a new anonymous ID. Once-only confirmation is per assigned ID,
not a guarantee that a physical person is recognized after arbitrary disappearance.

## Dependencies and pretrained weights

Use Python 3.12 and the local PyTorch 2.9.0 / torchvision 0.24.0 installation workflow
in development_guide.md. Never use an unqualified sync on that environment.
The inference extra includes torchreid 0.2.5 and its otherwise undeclared gdown and
tensorboard imports. Lightweight CI excludes inference dependencies and explicitly
skips tensor-dependent ReID tests. Algorithm, buffer and mocked integration tests
remain runnable without model downloads. Run the full suite locally with inference
dependencies as well; skipped tensor tests are not evidence of a working model.

OSNet architecture and preprocessing follow the
[upstream implementation](https://github.com/KaiyangZhou/deep-person-reid) and its
[model zoo](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO).
torchreid is MIT licensed; verify the selected pretrained dataset/checkpoint terms
before deployment. A local person-ReID checkpoint matching the OSNet variant is
required. No implicit ImageNet download or random-weight fallback is permitted.
Loading uses weights-only deserialization and requires every feature tensor to have
the expected shape and finite values; the training classifier may differ.
Preprocessing converts BGR to RGB, resizes to 256x128, applies ImageNet channel
normalization, runs eval/inference mode, then returns a finite unit embedding.
Weights load once per instance. Do not commit weights, videos or embeddings.

## Validation and video run

```powershell
uv run --no-sync pytest -q
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
$env:REID_WEIGHTS_PATH = 'weights/osnet_x1_0_msmt17.pth'
uv run --no-sync pytest -q -o addopts= tests/unit/tracking/test_reid_model.py -k real_osnet
$env:RUN_PRETRAINED_INTEGRATION = '1'
uv run --no-sync pytest -q tests/integration/test_pretrained_tracking.py -o addopts=
uv run --no-sync python -m scripts.check_tracking authorized-video.mp4 --detector-weights weights/yolov8n.pt --reid-weights weights/osnet_x1_0_msmt17.pth
```

The video command requires local YOLO and person-ReID weights, plus the cached
SegFormer revision documented in fashion.md. It processes up to 300 frames by
default and writes annotated tracks, confirmed masks/JSONL and a runtime report to
an ignored unique outputs directory. It derives ByteTrack FPS from the video.
Fashion masks are drawn only on their selected source frame, never copied onto
unrelated later frames. Selected earlier-frame masks remain available in storage.

Synthetic integration exercises video decoding, injected detection inference,
real ByteTrack, identity association, confirmation, injected fashion inference,
rendering and persistence. It proves module compatibility, not detection, ReID or
parsing accuracy. An authorized labeled video is required for those measurements.

## Verified completion results

On 2026-12-16, the full inference environment passed 437 tests, including the real
OSNet smoke test. An additional opt-in test passed with real OSNet, ByteTrack,
identity association, confirmation, cached SegFormer and JSON/mask storage on a
synthetic crop. The lightweight suite passed 393 tests; tensor-only and pretrained
tests are explicitly skipped there. Ruff lint and formatting checks pass.
The original torch 2.9.0+cu128 and torchvision 0.24.0+cu128 remain installed;
native CPU/CUDA checks passed on the local RTX 4050.

The real checkpoint was the upstream model zoo's MSMT17-combineall OSNet x1.0 file,
[download source](https://drive.google.com/file/d/1IosIFlLiulGIjwW3H8uMRmx3MzPwf86x/view).
Its observed SHA-256 is
`48df972f72887b95cf3b43b3a07c3a7d2398381aea0f9cae64a7ef11d512b727`.
This records the downloaded artifact, not an independently published checksum.
Pretrained weights remain local and ignored by Git. The tests emitted upstream
warnings about optional Cython evaluation and the legacy SegFormer reduce_labels
setting; both inference checks completed. Phase 7 subsequently verified real YOLO, OSNet and SegFormer on generated sample-video sequences. Identity stability and parsing accuracy on labeled moving-person footage remain unmeasured. See [the final validation record](validation.md).
