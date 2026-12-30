# Storage and evaluation

Create one MaskStorage(root, session_id=None) per video session. A generated UUID is
used by default; existing session directories are rejected rather than overwritten.
Pass the same root and instance to DataStorage(root, mask_storage). Each save accepts
FashionResult, writes Boolean masks as single-channel 0/255 PNGs by default, and appends JSONL
with session, person_id, frame_id, attributes and relative paths. Duplicate person/frame
results are rejected. The low-level `save(result)` call persists JSONL metadata and masks.
The shared runner uses `save_person` to validate the confirmed source crop, frame, timestamp,
bbox and disjoint mask dimensions. Embeddings are held in session memory only.

Use a private, trusted output directory (not shared with untrusted writers). One
repository instance owns a session; concurrent processes are unsupported. Writes are
serialized within that instance. On ordinary write errors, the repository truncates
an incomplete JSONL append and removes the newly reserved masks and images, preserving
earlier records. Structured export failures remove newly created incomplete exports;
the ZIP is published after successful finalization. Power loss or a filesystem failure
during rollback can still leave incomplete artifacts, so inspect failed sessions.

## Per-person artifacts

Each confirmed identity has a `records/<person_id>/` directory within its run output.
Its selected observation lives under `records/<person_id>/<source_frame>/`. The runner
still selects one observation per confirmed identity. Storage can also retain different
source frames in separate observation directories.

| Observation artifact | Contents |
| --- | --- |
| `person.json` | Session and person IDs, selected source frame and time, bbox, confirmation frame, available class labels, attributes, and relative artifact paths. |
| `person.jpg` | Best full-person source crop according to the existing selection policy. |
| `person-overlay.jpg` | Existing segmentation visualization on the selected source crop. |
| `parsing.png` | Crop-aligned indexed parsing mask. Zero identifies unlabeled pixels. `artifacts.parsing_labels` maps nonzero values to the original labels. |
| `masks/<class>.png` | Lossless binary mask for each available class. |
| `parts/<class>.png` | Crop-aligned PNG with the original pixels for a nonempty class and transparent pixels outside it. |

Class filenames use lowercase filesystem-safe names such as `hair.png`,
`upper_clothes.png`, and `pants.png`. Names that normalize to the same stem receive
deterministic numeric suffixes within the observation. Metadata retains original labels.
The parsing adapter supplies masks and attributes but does not publish per-class
confidence scores. Detector confidence is available at detection time and is not carried
by the selected tracked observation. Exported attributes retain any confidence values
supplied by the parsing result.

Consumers should resolve the paths in the metadata from the session output root. Paths in
earlier exports remain valid for those sessions, including flat JPEGs and hashed PNGs.
`persons.json` adds `artifact_index`, keyed by anonymous person ID and source frame, to
find each observation's `person.json` directly.

VideoRenderer.render accepts FrameData, a list of same-frame TrackedPerson objects,
and optionally a list of same-frame FashionResult objects. It copies the image and
requires exact crop dimensions and valid original-frame bounds. It does not infer
motion or transfer selected masks onto other frames. Category colors match the crop
overlay and its legend in metadata. It does not encode output video.

## Structured session outputs

Every run that reaches processing uses a unique anonymous `session_id`. Person IDs
are meaningful only inside that session. The session directory contains:

| File | Contents |
| --- | --- |
| `persons.json` | Versioned metadata for all observed anonymous IDs, including unconfirmed and fashion-disabled people, state, processed frame count, confirmation source metadata, associated fashion observation, artifact index and aggregates. |
| `persons.csv` | One row per observed person with first/last frame and timestamp, observation count, track IDs, selected source bbox/frame/time, confirmation frame, analysis flag and retained crop/overlay references. |
| `categories.csv` | One row per predicted category on an analyzed person, joined by session/person/source frame. Includes garment flag, pixel count, coverage, presence, approximate garment color and optional mask path. |
| `aggregates.csv` | Category, category/color, garment-color and distinct-person/color counts with explicit denominators and ratios. |
| `records/results.jsonl` | Existing per-fashion-result records with flat attributes and PNG paths, plus actual `session_id`, selected source crop geometry/time, confirmation trigger, categories, palette and optional JPEG paths. The original `session` field identifies the mask folder. |
| `report.json` / `results.zip` | Processing statistics, gallery records/aggregates, export filenames and packaged session artifacts after completion or cooperative cancellation. |

Coverage is mask pixels divided by original selected crop area. The `present` flag
uses the extractor's coverage threshold (default 1%). Category aggregates count each
analyzed identity at most once per predicted garment/accessory label; prevalence uses
all analyzed people, including all-background results. Mean coverage uses present
people only. Below-threshold predictions remain in category records and their present
count is zero. Category/color counts use present people for that garment, overall
garment-color counts use all present person/category observations, and person-color
counts deduplicate a color within each analyzed person. Unknown colors have an explicit
bucket. Body categories retain masks and coverage but are excluded from garment totals.
Unconfirmed or fashion-disabled people are recorded with null analysis; they are outside
the analyzed-person denominator. These are model predictions and appearance heuristics.

The selected source frame and timestamp can precede the confirmation trigger frame.
Historical fashion observations keep their selected bbox and crop dimensions; masks
are applied to video only when the source frame and the current tracked bbox match.
One fashion result per confirmed anonymous identity remains the default policy.

## Retention controls

Existing default image retention is preserved. Use `--metadata-only` in the standalone
CLI to omit retained PNG masks, source crops, overlays, preview JPEG, and annotated
video; or choose `--no-save-masks`, `--no-save-crops`, `--no-save-overlays`,
`--no-save-preview` and `--no-export` independently. Corresponding YAML settings
are `storage.save_masks`, `save_crops`, `save_overlays`, `save_preview` and `save_video`.
The mask switch controls both indexed and binary masks. Part images require both crop
and mask retention. When fashion analysis is disabled, confirmed people still have
metadata and an optional source crop. Omitted image paths are null or absent from the
relevant path mappings. Live previews remain bounded in memory during processing
and are released at session end if `save_preview` is false. A headless run without
a preview consumer skips preview JPEG encoding when retention is disabled. CLI input
files are never deleted or copied into session outputs. Set `storage.retain_uploads: false` in a dashboard
configuration to discard server-generated uploads when jobs stop, and unused registered
uploads on orderly server shutdown. The user's original local video remains untouched.
The results archive excludes uploaded input. Keep all retained artifacts private.

Cooperative cancellation finalizes the completed portion of the session. A processing
failure preserves already committed records and attempts to export metadata marked
`failed` with the processed-frame count; tracking observations delivered before an
error can include a frame whose processing did not finish. An incomplete archive is
removed. A failed runtime job remains explicitly failed.

Annotated video selection uses `storage.video_format`, `storage.video_encoder` and
`storage.ffmpeg_path`. The output is finalized and verified at its source playback
rate and submitted frame count before the annotated artifact is published. An
encoding or playback-verification failure removes the incomplete video. The report
records the codec, backend, hardware status, encoder timing, file size and verified
frame count. Completed video is stored in the ZIP without redundant deflation.

Evaluator.evaluate accepts frame-record dictionaries with session, frame_id,
elapsed_seconds, optional stage_seconds, identities and masks. identities maps a
manually matched annotation identity to the predicted anonymous person ID; masks
maps manually matched region labels to Boolean arrays. Ground-truth records identify
session/frame, a list of annotation identities, and expected masks. Example:

```python
records = [
    {
        "session": "example",
        "frame_id": 0,
        "elapsed_seconds": 0.1,
        "stage_seconds": {"detection": 0.03},
        "identities": {"annotation-1": 7},
    }
]
truth = [{"session": "example", "frame_id": 0, "identities": ["annotation-1"]}]
```

FPS is frame count divided by summed processing durations, not concurrent wall-clock
throughput. ID switches compare consecutive observed assignments within each session,
including gaps. Only explicitly annotated identities are scored. Missing predicted
masks count as empty; empty/empty IoU is one. Unmatched predictions are not a detection
precision metric. Reports include sample counts and limitations. Without ground truth,
quality metrics are unavailable rather than fabricated. No automatic association,
tracking, neural inference, or full application pipeline is implemented here.

Run `uv run --no-sync pytest -o addopts= tests/unit/storage -v`. Tests round-trip real PNG and
JSONL files and exchange synthetic contracts through rendering/storage/evaluation.
Phase 7 verified real-model session exports; labeled moving-person accuracy remains unverified.
