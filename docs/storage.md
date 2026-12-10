# Storage and evaluation

Create one MaskStorage(root, session_id=None) per video session. A generated UUID is
used by default; existing session directories are rejected rather than overwritten.
Pass the same root and instance to DataStorage(root, mask_storage). Each save accepts
FashionResult, writes Boolean masks as single-channel 0/255 PNGs, and appends JSONL
with session, person_id, frame_id, attributes and relative paths. Labels are hashed
for filenames, so arbitrary category names cannot traverse directories. Duplicate
person/frame results are rejected. No source image, crop or embedding is persisted.

Use a private, trusted output directory (not shared with untrusted writers). One
repository instance owns a session; concurrent processes are unsupported. Writes are
serialized within that instance. This is not a transactional database: power failure
or a failed JSON append can leave unreferenced masks or a partial final JSONL line.
Inspect/recover such sessions explicitly; do not silently retry duplicate results.
Retention and consent decisions remain the caller's responsibility.

VideoRenderer.render accepts FrameData, a list of same-frame TrackedPerson objects,
and optionally a list of same-frame FashionResult objects. It copies the image and
requires exact crop dimensions and valid original-frame bounds. It does not infer
motion or transfer selected masks onto other frames. It does not encode output video.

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

Run `uv run --no-sync pytest tests/unit/storage -v`. Tests round-trip real PNG and
JSONL files and exchange synthetic contracts through rendering/storage/evaluation.
Full application evaluation on authorized manually labeled video remains pending the
other engineering modules and their integration.
