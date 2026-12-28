# Fashion / human parsing

This module extends the team's existing implementation in PR 12. It implements
IFashionModel without changing ConfirmedPerson, FashionResult or other shared contracts.

## Runtime and ownership

FashionModel loads AutoImageProcessor and AutoModelForSemanticSegmentation lazily on
the first valid prediction, prepares the device and eval mode once, and publishes
initialized state only after successful setup. Inputs are nonempty BGR uint8 HxWx3
crops. Prediction makes an independent RGB image, runs under torch.inference_mode,
resizes logits with bilinear interpolation and align_corners=False, then takes argmax.
Masks retain the selected crop dimensions and the source person/frame IDs. Invalid
images, unavailable CUDA, loading failures and malformed inference outputs use shared
exceptions. Use one model instance per fashion worker; concurrent initialization and
prediction on a shared instance are not supported.

Devices are cpu, cuda or auto (CUDA when available, otherwise CPU). A supplied model
and processor must be provided together. model_id accepts a Hugging Face identifier
or local checkpoint directory; revision can pin an upstream commit. Use
local_files_only=True for offline loading. Normal first-time pretrained loading may
download model files to the external Hugging Face cache. It never uploads input crops.
Importing the module or constructing it does not download weights.

## Masks and attributes

MaskExtractor uses the checkpoint's id2label mapping and emits only foreground
categories present in the prediction, as required by the HTML guide. It excludes
Background case-insensitively. All-background predictions return {}. Zero-sized input
maps are invalid; unknown IDs and duplicate category names are rejected. Boolean masks
are disjoint because they derive from one semantic class map. This intentionally
replaces the earlier PR behavior that included all-False masks for absent categories.
Consumers must treat missing labels as absent rather than index every model category.

AttributeExtractor preserves the existing flat JSON-compatible keys LABEL_present
and LABEL_coverage. Coverage is foreground pixels divided by crop pixels. Presence
requires positive coverage at least presence_threshold (default 0.01).
This threshold is a pixel-area ratio, not segmentation confidence; its default is
not tuned and can suppress small regions such as glasses or belts. Optional
colors=True adds LABEL_color for supported garment/accessory labels using masked HSV
votes with explicit red wraparound, hue intervals, neutral and dark-value handling,
and a brown low-value orange/yellow bin. Regions smaller than min_pixels (default 20)
return unknown. Body parsing regions retain presence and coverage without color
attributes. This is an appearance heuristic sensitive to lighting, shadows and
multicolored garments; ties use a deterministic bin order.
No fabric, pattern, fine garment subtype or personal identity is inferred.

Session outputs retain every predicted foreground mask's original label, pixel count,
crop-area coverage, presence flag, and optional garment color. A shared deterministic
category palette is used for both selected crop overlays and exact-source-frame video
rendering. The palette indicates category identity; the estimated garment color is a
separate attribute. Category masks are validated as disjoint and correctly sized before
session persistence. Historical selected crops are shown with their own frame metadata.
See [storage and structured session results](storage.md) for export and retention behavior.

```python
from src.fashion.attribute_extractor import AttributeExtractor
from src.fashion.fashion_model import FashionModel

model = FashionModel(device="auto", attributes=AttributeExtractor(colors=True))
# result = model.predict(confirmed_person)
```

## Validation and smoke test

Use the guarded environment procedure in development_guide.md. Never use an unqualified
uv sync in the supplied-wheel environment. Standard tests need no checkpoint or GPU:

```powershell
uv run --no-sync pytest -q
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
```

The optional real-checkpoint smoke test generates its own nonpersonal drawing and
writes input, masks, overlay and JSON measurements under ignored outputs/. The first
call includes loading time; the second records warm inference with CUDA synchronization.

```powershell
uv run --no-sync python -m scripts.check_fashion --device cpu --revision 584abc1e1d260e23c0fc627c5217a09b2b461046
uv run --no-sync python -m scripts.check_fashion --device cuda --offline --revision 584abc1e1d260e23c0fc627c5217a09b2b461046
```

Pass --model and --revision to select a verified checkpoint; --offline disables model
network access. The smoke test is a runtime compatibility check, not an accuracy test.
CI stays lightweight and skips the one real-PyTorch interpolation test when torch is
absent. Separate evaluation on authorized, manually annotated real crops remains needed.

## Model scope and licensing

The selected [model card](https://huggingface.co/mattmdjaga/segformer_b2_clothes) describes
ATR human parsing. Its [checkpoint configuration](https://huggingface.co/mattmdjaga/segformer_b2_clothes/blob/main/config.json)
contains 18 classes including Background; category names come from that configuration,
not an invented clothing taxonomy. Face is a segmentation region, not facial recognition.
The card declares an other license and points to upstream licensing; production use
and redistribution require model/dataset license review. No weights, source photos,
appearance embeddings or generated masks are committed. Tracking, identity association,
storage and worker orchestration remain outside this module's ownership.

## Verified execution on 2026-12-13

The upstream checkpoint revision 584abc1e1d260e23c0fc627c5217a09b2b461046 ran
successfully on CPU and CUDA with torch 2.9.0+cu128 and Transformers 4.57.6.
The generated 240x160 drawing produced six present foreground masks on each device;
every mask was Boolean and retained the crop dimensions. Person/frame IDs were preserved.
Warm single-call times were 3.679 seconds on CPU and 0.114 seconds on CUDA; these are
smoke-test measurements, not statistically sampled production benchmarks. CPU and CUDA
differed by a few boundary pixels, so bitwise cross-device reproducibility is not claimed.
Input, overlay, mask PNGs and full JSON reports remain in ignored local outputs/.

The full local suite passed 107 tests. A separately synchronized lightweight environment
passed 106 with the real-PyTorch interpolation test skipped as expected. Fashion-only
coverage was 94%; Ruff lint and formatting passed. No dependencies or shared dataclass
fields were changed. The checkpoint processor emits upstream warnings about its slow
processor default and an ignored legacy reduce_labels argument; both execution paths
completed successfully. Actual segmentation quality on real people remains unmeasured.
