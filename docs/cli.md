# Standalone video analysis

The standalone CLI uses the same three-stage `VideoRunner` as the local dashboard.
Run the commands below from the repository root with the documented local inference
environment and authorized input/checkpoints. Follow [the development guide](development_guide.md)
for the guarded PyTorch installation and [dashboard model setup](dashboard.md) for local weights.
Replace `data/authorized-video.mp4` with your own input video path.

## Commands

```powershell
# See all arguments.
uv run --no-sync python -m scripts.analyze_video --help

# Process the entire video without opening a window or exporting a video.
uv run --no-sync python -m scripts.analyze_video data/authorized-video.mp4 --headless

# Show the annotated frames in an OpenCV window.
uv run --no-sync python -m scripts.analyze_video data/authorized-video.mp4 --live --device auto

# Headless CUDA processing with annotated WebM export.
uv run --no-sync python -m scripts.analyze_video data/authorized-video.mp4 --headless --device cuda --export

# Use the optional standalone FFmpeg executable discovered on PATH.
uv run --no-sync python -m scripts.analyze_video data/authorized-video.mp4 --headless --device cuda --export --format mp4 --encoder auto

# Live visualization and MJPG AVI export, limited to 300 frames.
uv run --no-sync python -m scripts.analyze_video data/authorized-video.mp4 --live --export --format avi --max-frames 300

# Explicit CPU and custom configuration, detector settings and output directory.
uv run --no-sync python -m scripts.analyze_video data/authorized-video.mp4 --device cpu --config configs/pipeline.yaml --image-size 320 --confidence 0.2 --output outputs/cli

# Explicit ByteTrack-only processing with clothing inference disabled.
uv run --no-sync python -m scripts.analyze_video data/authorized-video.mp4 --no-reid --no-fashion
```

## Controls and statistics

### Camera and network streams

Choose one source. The existing positional argument opens a local file. `--camera 0`
selects the first local OpenCV device. `--stream URL` selects an authorized RTSP, HTTP,
or HTTPS video stream. Omit the URL after `--stream` to enter it without terminal echo
or saving it in shell history. Network capture uses the OpenCV FFmpeg backend.

```powershell
uv run --no-sync python -m scripts.analyze_video --camera 0 --live --max-frames 300
uv run --no-sync python -m scripts.analyze_video --stream --headless --read-timeout 5 --reconnect-attempts 2
```

Launching either command opens the selected source. Ctrl+C cancels headless capture.
In the OpenCV window, Q, Esc, or closing the window stops capture. Live processing defaults
to a 300-frame limit and metadata-only retention. Explicit `--save-*` or `--export` flags
enable the selected outputs. Limits range from 1 to 20,000 frames per live session.

Set `live.open_timeout`, `live.read_timeout`, `live.reconnect_attempts`, and
`live.fallback_fps` in the pipeline YAML or override them with `--open-timeout`,
`--read-timeout`, `--reconnect-attempts`, and `--fallback-fps`. Timeouts are in seconds.
Reconnections use one total budget per run. A failed connection reports a redacted error.
An interruption after processing starts preserves the completed prefix and reports a failure
if the reconnect budget is exhausted. Live sources have no reported frame count. Frame
indices begin at zero and capture timestamps measure monotonic elapsed time from the first
delivered frame, including gaps during reconnection.

Capture delivery FPS measures frames pulled from OpenCV, including backpressure and
connection gaps. Processing FPS measures completed frames per processing second.
The nominal rate reported by OpenCV, or the configured fallback, drives tracking and
constant-rate playback when video export is enabled. Export playback has its own FPS metric.

### File and live display controls

| Key/action | Effect |
| --- | --- |
| Space | Pause or resume at a frame boundary. |
| Q or Esc | Request cancellation. |
| Close the window | Request cancellation. |
| Ctrl+C | Request cancellation in either mode. |

The native OpenCV window remains on the calling thread, while the pipeline runs on
its own job thread. Pause holds the current frame at the display boundary; the two
bounded queues apply backpressure upstream. An inference operation already in progress
finishes before its worker stops. Quit or close releases the waiting display callback
and joins the pipeline workers. Video playback is at the rate frames are processed;
the CLI does not impose source-rate playback or preserve source audio.

Frames show bounding boxes, tracker IDs and anonymous session person IDs. Clothing
masks are painted only on their matching source frame. The live display also shows
processed frame progress, source FPS, actual processing FPS, and device. Headless runs
show periodic progress in the console. The final report records decoded, detected,
tracked, processed and abandoned frame counts, people/confirmation counts, the
resolved device, options, processing elapsed time and FPS. Live `display_wait_seconds`
measures time spent in the synchronized display callback, including pauses. The
processing wall time and FPS include that waiting. Source FPS is file metadata or the live
source's nominal rate.
Upstream inference can overlap display waiting, so subtracting the display wait from
wall time would not establish isolated inference throughput.

`displayed_frames` counts unique annotated images presented through OpenCV's GUI event
loop. `display_fps` is the number of intervals between the first and last such image
divided by their monotonic time span, or null if fewer than two images were presented.
Headless runs report zero displayed frames and null display FPS. The optional exported
video uses `output_playback_fps` at source rate. For controlled per-stage latency and
sequential/threaded comparisons, use [the benchmark command](benchmark.md).

## Argument reference

| Argument | Behavior |
| --- | --- |
| `video` | Required local input video path. |
| `--live` / `--headless` | OpenCV display or console-only operation (default), independent of input type. |
| `--camera INDEX` / `--stream [URL]` | Explicit live input for the analysis CLI. The legacy checker and benchmark accept local files. |
| `--export` / `--no-export` | Write or omit annotated video export (standalone default: omit). |
| `--format webm\|avi\|mp4` | Export format, configured WebM (VP8) by default, AVI (MJPG), or MP4 (H.264). |
| `--encoder auto\|software\|nvenc\|opencv` | Encoder preference, configured auto by default. Explicit NVENC requires a successful runtime probe and MP4 output. |
| `--ffmpeg-path PATH` | Optional path to a standalone FFmpeg executable, discovered on PATH when unset. |
| `--output PATH` | Parent session directory, default `outputs/cli`. |
| `--output-width 0\|640\|1280\|1920` | Maximum rendered width, default 1280; 0 preserves source size. |
| `--max-frames N` | Optional limit from 1 to 20,000; omission processes the entire decodable input. |
| `--device auto\|cpu\|cuda` | Override the configured device. Auto resolves to CUDA when available. |
| `--config PATH` | Runtime YAML, default `configs/pipeline.yaml`. |
| `--detector-weights PATH` | Local YOLO checkpoint, default `weights/yolov8n.pt`. |
| `--reid-weights PATH` / `--reid-model NAME` | Local OSNet weights and model variant. |
| `--fashion-model ID` / `--fashion-revision REV` | Override the default pinned local SegFormer model and revision; cached weights required. |
| `--no-reid` / `--no-fashion` | Disable optional appearance association or clothing analysis. |
| `--execution-mode threaded\|sequential` / `--queue-size N` | Override stage execution mode or bounded queue capacity. |
| `--image-size N` / `--confidence FLOAT` | Override detector inference settings. |
| `--confirmation-frames N` / `--buffer-ttl SEC` / `--min-sharpness FLOAT` | Override confirmation/buffer quality settings. |
| `--reid-refresh-frames N` | Override appearance refresh frequency. |
| `--metadata-only` | Omit all retained image/video artifacts while preserving metadata. |
| `--save-masks` / `--no-save-masks` | Override PNG mask retention. |
| `--save-crops` / `--no-save-crops` | Override selected source crop retention. |
| `--save-overlays` / `--no-save-overlays` | Override selected overlay retention. |
| `--save-preview` / `--no-save-preview` | Override final archived preview retention. |
| `--preview-max-side N` / `--preview-fps FPS` | Independent preview size and live publication cap. Headless CLI retains only the final JPEG when enabled. |
| `--warmup-models` / `--no-warmup-models` | Enable or disable synthetic inference warm-up before the first compatible session. |

The remaining stage settings follow [the runtime configuration guide](dashboard.md#runtime-configuration).
The default confirmation count is 15 distinct valid observations. Local model files
are checked before inference begins; unavailable CUDA, decoding, codec or path errors
are reported explicitly.

## Outputs and exit status

Each run creates a unique `session-<id>` directory under `--output` with its report,
`persons.json`, `persons.csv`, `categories.csv`, `aggregates.csv`, session JSONL records,
optional masks/crops/overlays, and the results ZIP archive. The archive can contain the
final sampled preview JPEG.
`--export` additionally writes `annotated.webm`, `annotated.avi` or `annotated.mp4` at the source FPS.
The writer selects a format-compatible backend, verifies the completed file and records
the selected encoder, submission time, finalization time, playback verification and
fallback diagnostics. A cancelled run finalizes its completed frame prefix. If the
encoder fails mid-run or the output video fails frame-count verification, the incomplete
video is discarded and the run reports failure. See [encoder selection and measurements](PERFORMANCE_OPTIMIZATION.md).
Without export, the report's `video` field is null and no annotated video file is created.
Use `--metadata-only` to disable retained images and video, or individual flags above
to select image retention. CLI `--export` / `--no-export` controls video export independently
of dashboard YAML settings; `--metadata-only` overrides all image/video flags. See
[the storage guide](storage.md) for field definitions and retention. Keep session directories
private and outside Git. On cancellation after processing starts, partial results and
an optional partial video are finalized. Exit codes are 0 for completion, 130 for
cooperative cancellation, 2 for invalid arguments/configuration, and 1 for runtime failure.

When decoding stops before the positive source frame count and before the requested
frame limit, the session fails with `decoder_ended_before_reported_count`. Any verified
video and structured results cover the processed prefix. The CLI exits with code 1.
Reaching the configured frame limit exits with code 0. OpenCV reports EOF and some
decoding errors using the same return value, and container counts can be inaccurate.
The report's `source_frame_count_status` identifies matched, unavailable, underreported,
unverified, or potentially overreported/incomplete metadata. EOF with unavailable
metadata produces a warning if at least one frame was decoded. A source-open failure,
raised decoder failure, or other processing exception exits with code 1 and an explicit
reason. An input with no decodable frames also fails.

The existing sequential diagnostic command remains available and delegates to the same
runner, preserving its 300-frame, original-resolution AVI export defaults, required
checkpoint use, and `outputs/tracking-check-<id>` session naming. Its report now includes
the richer shared session statistics and results archive.

```powershell
uv run --no-sync python -m scripts.check_tracking data/authorized-video.mp4 --detector-weights weights/yolov8n.pt --reid-weights weights/osnet_x1_0_msmt17.pth
```

## Detector precision and live buffering

The CLI and benchmark accept `--detector-precision fp32` (default) or
`--detector-precision fp16`. The YAML equivalent is `detection.precision`.
Only YOLO uses the experimental half-precision setting. Validate identity,
selected observations and mask differences on representative footage before use.
The [dashboard guide](dashboard.md) describes fallback and live buffering.
