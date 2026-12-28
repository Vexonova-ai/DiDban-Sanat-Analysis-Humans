# Implemented model registry

| Purpose | Model/backend | Default asset or setting |
| --- | --- | --- |
| Detection | Ultralytics YOLOv8n | `weights/yolov8n.pt`, person class 0, image size 640, confidence 0.1 |
| Tracking | ByteTrack (`trackers`) | Ordered frame updates; no separate weights |
| Appearance association | OSNet x1.0 (torchreid), MSMT17-combineall | `weights/osnet_x1_0_msmt17.pth`, refresh every 15 frames by default |
| Human parsing | SegFormer B2 Clothes (Transformers) | `mattmdjaga/segformer_b2_clothes`, revision `584abc1e1d260e23c0fc627c5217a09b2b461046` |

ByteTrack and OSNet are integrated by the tracking stage, with anonymous IDs scoped to a video session. Appearance association and human parsing are independently optional. See [tracking](tracking.md) and [fashion](fashion.md) for implementation and threshold details.

## Checkpoints and provenance

- YOLOv8n came from the [Ultralytics assets v8.3.0 release](https://github.com/ultralytics/assets/releases/tag/v8.3.0). Observed SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`.
- OSNet came from the [upstream model zoo](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO), [MSMT17-combineall checkpoint](https://drive.google.com/file/d/1IosIFlLiulGIjwW3H8uMRmx3MzPwf86x/view). Observed SHA-256 `48df972f72887b95cf3b43b3a07c3a7d2398381aea0f9cae64a7ef11d512b727`.
- The [SegFormer model card](https://huggingface.co/mattmdjaga/segformer_b2_clothes) describes ATR human parsing. Use the pinned cache revision above. The explicit `scripts.check_fashion` diagnostic can populate the cache; follow the [README setup](../README.md#model-downloads-and-configuration).

These hashes identify the artifacts observed during validation. They are not independently published vendor checksums. The repository excludes weights; model acquisition is an explicit setup action. The shared runtime loads existing local files and cached model assets only.

## Compatibility and interpretation

Phase 7 verified local CPU and CUDA inference using Python 3.12, torch 2.9.0+cu128 and torchvision 0.24.0+cu128. All four pretrained opt-in cases passed, including generated videos derived from a bundled sample image. See [PROGRESS.md](PROGRESS.md#phase-7-checkpoint---testing-and-integration) for the evidence and limitations. Thresholds, real-world identity accuracy and garment segmentation/color accuracy remain uncalibrated on labeled moving-person footage.

Review third-party software, checkpoint and dataset terms before deployment or redistribution. The SegFormer card declares an `other` license; verify the specific terms. Review Ultralytics licensing and OSNet model/dataset rights for the intended use. The repository MIT license does not license upstream assets.

Human parsing labels are segmentation classes. The system uses anonymous video-session identities, keeps ReID embeddings in memory and excludes facial recognition, cross-video identification and demographic inference. Use authorized footage and minimize retention.
