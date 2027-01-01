# Human Analytics Feature Release

These instructions describe the tested [integration candidate](https://github.com/Vexonova-ai/DiDban-Sanat-Analysis-Humans/pull/28). At the documentation checkpoint, `develop` and `main` still had the same pre-feature tree. The live-source flags, Person Explorer, and nested artifact layout apply after integration. The existing [file CLI](cli.md) and [dashboard guide](dashboard.md) cover the baseline.

## Person artifacts and retention

The session output root contains `records/<person_id>/<source_frame>/`. IDs are anonymous and meaningful only within a session. Each confirmed person has one selected source observation in normal runs. Separate observations use separate frame directories. Duplicate person/frame writes fail.

| Path within the observation | Contents |
| --- | --- |
| `person.json` | Available source timestamp and frame, bounding box, confirmation frame, classes, attributes, and relative paths |
| `person.jpg` | Selected source crop |
| `person-overlay.jpg` | Segmentation overlay |
| `parsing.png` | Indexed parsing map. Zero marks unlabeled pixels. `artifacts.parsing_labels` maps nonzero values to exact labels. |
| `masks/<class>.png` | Lossless binary class mask |
| `parts/<class>.png` | Crop-aligned class pixels in a transparent image |

Semantic names use lowercase filesystem-safe stems, such as `upper_clothes.png`. Collisions receive deterministic numeric suffixes within the observation. Original labels remain in metadata. Detector confidence is outside the confirmed-source contract. Any confidence supplied by parsing is retained in its attributes.

Resolve paths from the session output root. In `persons.json`, `artifact_index` maps person ID and source frame to the corresponding `person.json`. Existing JSONL and CSV fields remain available. The session ZIP carries the stored relative paths. Earlier sessions can retain flat JPEGs and hash-named masks.

Use `storage.save_crops`, `save_masks`, `save_overlays`, `save_preview`, and `save_video` for file-run retention. The CLI also exposes `--save-crops`, `--save-masks`, `--save-overlays`, `--save-preview`, `--export`, their negative forms, and `--metadata-only`. Parts require both crop and mask retention. The mask switch also controls the indexed map. Live CLI and dashboard runs default to metadata-only retention. Set the relevant flags or dashboard controls explicitly to save visuals. Use a private local output directory.

## Cameras and streams

```powershell
uv run --no-sync python -m scripts.analyze_video --camera 0 --live
uv run --no-sync python -m scripts.analyze_video --stream --headless --read-timeout 5 --reconnect-attempts 2
```

The positional file input remains available. Choose one source. `--camera INDEX` uses the OpenCV device index. `--stream [URL]` accepts authorized RTSP, HTTP, or HTTPS video supported by OpenCV's FFmpeg backend. Omit the URL to use the private terminal prompt. `--live` controls the display window. Use Q, Esc, or Ctrl+C to stop.

Use the following section in a copy of `configs/pipeline.yaml` on the candidate.

```yaml
live:
  open_timeout: 8.0
  read_timeout: 5.0
  reconnect_attempts: 2
  fallback_fps: 30.0
```

The CLI overrides are `--open-timeout`, `--read-timeout`, `--reconnect-attempts`, and `--fallback-fps`. Timeouts are in seconds. Retries share one session budget. Live input has unknown duration and runs until stopped or the reconnect budget is exhausted. In the loopback dashboard, select the camera or stream under **Input source**, then select **Start Analysis**. Use **Stop live analysis** to cancel. Capture delivery rate, processing throughput, and export playback rate are separate measurements.

## Person Explorer and troubleshooting

Open **Person Explorer** beneath the gallery. Choose the active run or a saved dashboard session from the configured output root. Combine a person-ID search with a semantic category, then select a person to inspect provenance, available attributes, thumbnails, original images, and artifact folders. **Download person ZIP** packages the available files for that person. Active results update through dashboard polling.

- **Camera fails to open.** Check the index, OS camera permissions, and whether another app holds the device.
- **Stream fails or disconnects.** Confirm the authorized URL and supported codec. Check connectivity and the configured timeouts. Reconnect exhaustion ends the run and preserves the processed prefix when available.
- **Preview is blank.** Select **Analysis** and check that the preview update rate is above zero.
- **Images or sessions are missing.** Check retention, the selected person, and the dashboard output root. Older sessions only show the artifacts they saved. Use **Refresh sessions** after copying a supported session into that root.

## Validation and promotion

```powershell
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest -q
node --test tests/frontend/test_person_explorer.cjs
```

The Node test applies to the candidate. Use existing environments and local checkpoints as described in the [development guide](development_guide.md). Use the [benchmark guide](benchmark.md) for matched tests and [the latest checkpoint](PROGRESS.md) for remaining validation.

### Proposed release PR summary

Promote the reviewed artifact storage, semantic filenames, live input, and Person Explorer changes from `develop` to `main`. Related issues are [#18](https://github.com/Vexonova-ai/DiDban-Sanat-Analysis-Humans/issues/18), [#19](https://github.com/Vexonova-ai/DiDban-Sanat-Analysis-Humans/issues/19), [#20](https://github.com/Vexonova-ai/DiDban-Sanat-Analysis-Humans/issues/20), [#21](https://github.com/Vexonova-ai/DiDban-Sanat-Analysis-Humans/issues/21), [#22](https://github.com/Vexonova-ai/DiDban-Sanat-Analysis-Humans/issues/22), and [#23](https://github.com/Vexonova-ai/DiDban-Sanat-Analysis-Humans/issues/23).

Candidate evidence includes 601 Python tests passed with 8 expected skips, four offline pretrained tests, two frontend tests, and passing hosted infrastructure CI. The matched retained-media CUDA run measured 32.51 to 31.19 sequential FPS and 44.70 to 42.38 threaded FPS, with verified 25 FPS playback in both builds. The additional artifacts increase storage work. The [integration report](https://github.com/Vexonova-ai/DiDban-Sanat-Analysis-Humans/pull/28) records latency, memory, queue utilization, and hardware limits. Existing file commands, export fields, and earlier session paths remain supported. Recheck these results against the integrated release head before opening the promotion PR.

The current package version is `0.1.0`. Prepare the promotion PR after the
integration is merged and verified on `develop`. The project leader must
personally review the dashboard and explicitly authorize the merge into `main`.
Tagging and publishing are outside this checkpoint. The
[release-source check rollout](https://github.com/Vexonova-ai/DiDban-Sanat-Analysis-Humans/pull/24)
has its own verification step.
