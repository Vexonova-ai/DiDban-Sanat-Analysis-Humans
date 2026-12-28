# Video encoding optimization

## Scope and original observations

This phase follows the completed human analytics upgrade on
`feature/human-analytics-v2`. It addresses annotated video export through the
shared runner. YOLOv8n, ByteTrack, OSNet, SegFormer, FP32 inference, identity
confirmation, source provenance and the two bounded FIFOs retain their existing
behavior.

The supplied performance observations used `data/video2.mp4`, with 401
source frames at 30 FPS. They provide the starting hypothesis, with the original
run settings and system load only partially specified.

| Supplied observation | Result |
| --- | ---: |
| Headless CUDA, no export | 33.54 FPS, 11.96 s (401 frames) |
| Headless WebM export | 5.81 FPS, 68.99 s (401 frames) |
| OpenCV live mode | 14.87 FPS |
| Sequential benchmark with export disabled | 26.88 FPS |
| Threaded benchmark with export disabled | 45.41 FPS, 1.689× speedup |
| Dashboard with original defaults | 2.4 FPS, 123.8 s (300 frames) |
| Dashboard with all export and retention disabled | 13.9 FPS, 21.6 s (300 frames) |
| Original dashboard encoding | 358.3 ms per call |
| Warm threaded fashion inference | Approximately 62 ms per person |

## Encoder investigation

The initial runner called `cv2.VideoWriter` in the third pipeline stage for
each rendered BGR frame, synchronously on the consuming thread. It selected
`VP80` for WebM and `MJPG` for AVI, with no explicit encoder parameters.
The installed OpenCV 4.14.0 build reports FFmpeg video I/O
(libavcodec 61.19.100, libavformat 61.7.100), Media Foundation and DirectShow.
It has no CUDA video-encoding module. Runtime probes at 1280 × 720 and 30 FPS
opened both legacy writers using the FFmpeg backend, with hardware acceleration
reported as disabled.

| Legacy format | Actual output and configuration |
| --- | --- |
| WebM | VP8, libvpx 1.16.0, YUV420P. FFmpeg debug output identified a build compiled with multithreading disabled, one encoder thread, a 55,296 kbit/s target and quantizer bounds 3–63 at the tested dimensions. Actual stream bitrate was about 23.8 Mbit/s. |
| AVI | Baseline MJPEG, YUVJ420P, approximately 28.0 Mbit/s. The writer received no quality override. OpenCV reported zero for its quality property on both FFmpeg writers, so an effective MJPEG quality-scale value was unavailable. |

The WebM warning about the VP80 container tag and codec ID 139 reflects
FFmpeg's container tag negotiation. Decoding the finalized files confirmed
that VP8 was retained, including all source frames and the 30 FPS playback rate.
The single-threaded software encoder is consistent with the very high
measured write times.

The source is 2560 × 1440 H.264/YUV420P with audio. OpenCV decodes into host
BGR uint8 images. Rendering makes an independent original-frame copy, paints
aligned masks and tracking annotations, and resizes once to 1280 × 720 when the
default width limit applies. A 1280 × 720 packed BGR frame is 2,764,800 bytes.
FFmpeg converts this to the codec's YUV format internally. The renderer also
supports the existing JPEG preview cadence and crop retention, which have
separate measured stages. Exported video has no audio and uses the source
constant frame rate.

The original video writer blocked the consuming stage while encoding/muxing,
allowing the tracking and detection FIFOs to fill and apply backpressure.
OpenCV's internal allocation/copy count is unavailable from the Python API.
The baseline had no application-level encoding queue or explicit
GPU encoding. It also recompressed the encoded video while making the ZIP.

### NVIDIA runtime capability

The CUDA inference environment remained intact (Python 3.12, PyTorch
2.9.0+cu128, torchvision 0.24.0+cu128, NVIDIA GeForce RTX 4050 Laptop GPU,
6 GB VRAM, driver 621.14). No working dependencies were synchronized or
reinstalled.

| Candidate | Runtime evidence |
| --- | --- |
| OpenCV FFmpeg H.264 with hardware request | Failed to create the encoder using an actual 1280 × 720 H.264 writer and CUDA hardware preference. A subsequent software probe also failed because the OpenH264 DLL was missing. |
| OpenCV Media Foundation H.264 | Wrote and decoded ten frames in MP4 at 30 FPS. An explicit D3D11 writer acceleration request was rejected. Its actual hardware usage is unverified. |
| Existing standalone FFmpeg 4.0 | Listed h264_nvenc, libx264 and libvpx. A ten-frame NVENC test failed with unsupported preset parameter (12), including with the default preset. Software VP8 encoded successfully. |
| Portable FFmpeg 7.1 | A ten-frame NVENC test with preset p4, VBR/CQ 23, no B-frames and YUV420P succeeded and produced H.264 MP4. The shared runner subsequently verified the full output using this implementation. |

The portable FFmpeg 7.1 essentials build was extracted from the Windows wheel
of [imageio-ffmpeg 0.6.0](https://pypi.org/project/imageio-ffmpeg/0.6.0/)
under the ignored local outputs directory. Its wheel SHA-256 matched the
PyPI artifact metadata. The direct distribution download timed out.
The portable build required no installation, PATH modification, Python
dependency addition, or system-wide change. It is an optional runtime executable.
FFmpeg lists encoder implementations at build time, so each session additionally
tests the actual driver, encoder, muxer and decoder at its requested geometry.
See the [OpenCV hardware acceleration notes](https://github.com/opencv/opencv/wiki/Video-IO-hardware-acceleration)
and [FFmpeg distribution information](https://ffmpeg.org/download.html).

## Technical decisions

- `src/storage/video_encoder.py` owns encoder selection, frame submission,
  finalization and playback validation. The video runner still writes in its
  ordered third stage, with two bounded transport queues and no additional
  Python encoding worker.
- `auto` prefers NVENC H.264 for MP4, then standalone libx264, then OpenCV
  H.264 where available. OpenCV Media Foundation is the final MP4 alternative
  with unknown hardware status. WebM uses real-time standalone libvpx when
  available and falls back to OpenCV VP8. AVI uses the existing OpenCV MJPEG
  path, with the OpenCV MJPEG backend as an additional alternative.
- `software` bypasses NVENC and unverified Media Foundation acceleration.
  `opencv` selects the OpenCV implementations. Explicit `nvenc` requires
  MP4 and a successful hardware probe. Auto/software fallback stays within
  the requested format. An unsupported format/backend combination fails
  with the attempted encoder diagnostics.
- Standalone FFmpeg accepts one contiguous BGR memoryview through a blocking
  raw-video pipe. Short writes are retried using the frame's existing memoryview.
  FFmpeg performs color
  conversion and any hardware upload. The pipe and native encoder buffering
  are bounded by those implementations. An odd-sized frame receives right
  or bottom edge padding of at most one pixel per dimension. Even-sized frames
  retain their existing resolution.
- A one-frame synthetic probe at the requested dimensions/FPS verifies an
  encoder before selecting it. Standalone probes have a 20-second timeout.
  At the end of a run the writer flushes, validates codec, dimensions and
  playback FPS, and decodes the complete submitted frame prefix before
  renaming the partial file to its public artifact name. A subprocess flush
  has a 30-second timeout. Any frame submission, finalization or verification
  failure discards the incomplete file and fails the run. Mid-stream encoder
  switching would require retaining/replaying prior frames and is excluded.
- Cancellation preserves the completed frame prefix. Analysis frame ordering,
  source-frame provenance and abandoned-frame accounting remain independent of
  encoding. Disabling video export skips all encoder setup and submission. Image
  retention and a supplied dashboard preview store remain independent. Headless
  runs with preview retention disabled avoid the preview JPEG work as well.
- Video members of the session ZIP use stored compression, avoiding redundant
  deflation of already compressed video. MP4 is served with the same terminal
  artifact readiness and HTTP range behavior as WebM/AVI.

| Encoder | Selected codec settings |
| --- | --- |
| Standalone NVENC | H.264, preset p4, VBR, CQ 23, bitrate auto, zero B-frames, YUV420P, MP4 fast start |
| Standalone libx264 | H.264, veryfast, CRF 20, four encoder threads, YUV420P, MP4 fast start |
| Standalone libvpx | VP8, real-time deadline, CPU-used 5, four encoder threads, no lookahead, CRF 12, 8 Mbit/s target, YUV420P |
| OpenCV VP8/MJPEG/H.264 | Default quality and backend settings |

These are distinct codec quality/rate-control choices. Exported image quality
and output size can differ across implementations, while analysis inference and
annotated-frame geometry are unchanged.

### Configuration and use

The default container remains WebM. Set the desired `storage.video_format`,
`storage.video_encoder` and optional `storage.ffmpeg_path` in a local YAML
configuration for dashboard, CLI and benchmark use. The executable is discovered
on PATH when the setting is null. The shared CLI also accepts the following:

```powershell
# Supply a trusted local executable if FFmpeg is not already on PATH.
$encoderExe = Read-Host "Path to standalone FFmpeg executable"
uv run --no-sync python -m scripts.analyze_video data/video2.mp4 --headless --device cuda --export --format mp4 --encoder auto --ffmpeg-path $encoderExe
uv run --no-sync python -m scripts.analyze_video data/video2.mp4 --headless --device cuda --export --format webm --encoder auto --ffmpeg-path $encoderExe
uv run --no-sync python -m scripts.analyze_video data/video2.mp4 --headless --device cuda --export --format mp4 --encoder software --ffmpeg-path $encoderExe
uv run --no-sync python -m scripts.analyze_video data/video2.mp4 --headless --device cuda --export --format avi
uv run --no-sync python -m scripts.analyze_video data/video2.mp4 --headless --device cuda --no-export
```

MP4 with automatic selection is appropriate for the verified NVIDIA setup.
Real-time VP8 supports browser-compatible WebM when hardware H.264 is unavailable
or WebM is required. AVI retains a fast software encoder without an external
executable. The session's `encoding` field identifies the actual selected
implementation, fallback reasons, codec settings, output size and verified
frame count. Its timing fields distinguish setup, frame submission, encoder
close and full playback verification.

## Reproduced full-pipeline measurements

The original implementation at commit `aca8224` and the optimized implementation
were measured via the same headless `VideoRunner` entry point on the authorized
representative video. Each implementation used one 90-frame, export-disabled
warm-up, which confirmed six people and ran fashion inference. All measured
trials reused its warmed local model runtime and fresh per-video tracker/buffer.
There were two trials per variant, with the variant order reversed for the
second repetition. Baseline trials ran before code changes. Optimized MP4 added
automatic NVENC and explicit libx264 comparison variants.

The settings were CUDA/FP32, threaded execution, queue capacity eight, no frame
limit, 640 detector size, confidence 0.1, ReID enabled, 15 confirmation frames,
fashion enabled, default 1280 output width, and all default image/preview
retention enabled. Input, checkpoints and configuration were identical apart from
encoder selection and export on/off. A `RunProfiler` measured stage service times,
processing and total runner wall time with CUDA synchronization at processing
boundaries (per-stage synchronization disabled). `ResourceSampler` used a
one-second requested interval. There was no live display or browser.

Every trial completed 401 decoded, detected, tracked and processed frames,
six confirmed people, zero skipped frames and zero abandoned frames. Every
export was independently decoded to 401 frames at 1280 × 720, 30 FPS
(approximately 13.37 seconds of playback). Encoding-disabled trials created
no annotated video and had zero encode calls. Times and throughput below are
actual measured wall-clock values, independently of the source playback rate.

| Implementation / format | Trial | Processing FPS | End-to-end FPS | Processing s | Total s | Mean encode call ms | Video MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original, no export | 1 | 12.95 | 12.71 | 30.97 | 31.56 | — | — |
| Original, no export | 2 | 15.90 | 15.48 | 25.22 | 25.90 | — | — |
| Original, OpenCV VP8/WebM | 1 | 2.79 | 2.72 | 143.65 | 147.19 | 334.40 | 37.96 |
| Original, OpenCV VP8/WebM | 2 | 2.68 | 2.63 | 149.37 | 152.25 | 350.56 | 37.96 |
| Original, OpenCV MJPEG/AVI | 1 | 15.28 | 13.06 | 26.25 | 30.69 | 16.56 | 44.54 |
| Original, OpenCV MJPEG/AVI | 2 | 15.87 | 13.44 | 25.27 | 29.84 | 16.24 | 44.54 |
| Optimized, no export | 1 | 14.68 | 14.38 | 27.32 | 27.89 | — | — |
| Optimized, no export | 2 | 15.62 | 15.34 | 25.68 | 26.14 | — | — |
| Optimized, FFmpeg real-time VP8/WebM | 1 | 14.30 | 13.58 | 28.04 | 29.52 | 1.50 | 10.76 |
| Optimized, FFmpeg real-time VP8/WebM | 2 | 14.40 | 13.67 | 27.86 | 29.34 | 1.58 | 10.77 |
| Optimized, OpenCV MJPEG/AVI | 1 | 14.47 | 13.09 | 27.72 | 30.64 | 16.59 | 44.54 |
| Optimized, OpenCV MJPEG/AVI | 2 | 15.80 | 14.18 | 25.37 | 28.28 | 16.09 | 44.54 |
| Optimized, FFmpeg NVENC H.264/MP4 | 1 | 13.79 | 12.92 | 29.09 | 31.03 | 1.57 | 9.75 |
| Optimized, FFmpeg NVENC H.264/MP4 | 2 | 14.82 | 13.90 | 27.05 | 28.85 | 1.42 | 9.75 |
| Optimized, FFmpeg libx264 H.264/MP4 | 1 | 13.46 | 12.72 | 29.80 | 31.54 | 1.81 | 6.84 |
| Optimized, FFmpeg libx264 H.264/MP4 | 2 | 14.03 | 13.27 | 28.58 | 30.22 | 1.71 | 6.84 |

Original WebM averaged 2.74 processing FPS and 2.68 end-to-end FPS. Optimized
WebM averaged 14.35 and 13.63 respectively, a 5.24× processing and 5.09×
end-to-end improvement in these two-repetition trials. Average processing
time fell from 146.51 to 27.95 seconds. NVENC MP4 averaged 14.30 processing
FPS and 13.41 end-to-end FPS. Libx264 MP4 averaged 13.74 and 12.99 respectively.
The AVI processing and end-to-end rates remained in the same range as the
original, with full playback verification now included in finalization.

The no-export results varied from 12.95 to 15.90 FPS across original and
optimized trials. The previously supplied 33.54 FPS headless no-export
observation remains unverified in this environment. The configured models, workload,
retention and measurement policy were held constant in this phase. The
conditions of the earlier observation and the cause of the absolute-rate
difference are unknown. The newly measured original WebM latency
(334–351 ms) is close to the supplied dashboard encoding time (358.3 ms).
The matched local trials establish the export improvement.

### Encoding versus overall processing

The original OpenCV stage included lazy writer setup in its first encoding
call. The optimized profiler samples synchronous frame submissions and
records setup and close/verification independently. A blocking raw-video
pipe write may finish while FFmpeg is still encoding that frame. This metric
measures submission latency including pipe backpressure.

| Optimized format | Setup s (trials 1 / 2) | Total write s | Close s | Verification s |
| --- | ---: | ---: | ---: | ---: |
| VP8/WebM | 0.162 / 0.150 | 0.601 / 0.632 | 0.016 / 0.010 | 0.885 / 0.893 |
| MJPEG/AVI | 0.068 / 0.062 | 6.649 / 6.448 | 0.002 / 0.004 | 2.093 / 2.111 |
| NVENC MP4 | 0.461 / 0.367 | 0.625 / 0.566 | 0.137 / 0.162 | 1.142 / 0.993 |
| libx264 MP4 | 0.240 / 0.171 | 0.722 / 0.683 | 0.176 / 0.176 | 1.019 / 0.938 |

Processing time covers the ordered pipeline, including encoder setup and
submission. Total wall time additionally includes runner setup, encoder
close, verification and session ZIP finalization. The measured no-export
throughput is an empirical reference for the non-video-export workload.
For example, optimized NVENC detection calls averaged 52.8–56.1 ms, tracking
35.2–35.9 ms and fashion approximately 163–209 ms per confirmed person in its
two trials. Stage calls can overlap and their times cannot be added to
derive a throughput estimate.

### Resource usage

The following ranges are the means of each of the two trials (peak VRAM is
the largest sampled whole-device allocation). Process CPU percentages use
one core as 100%. System CPU percentages use all logical cores. FFmpeg CLI
runs use a separate process, so the parent-Python CPU column excludes that
child's CPU time. System usage includes the child and other host activity.
GPU utilization and VRAM measure the physical device as a whole.

| Variant | Parent CPU % | System CPU % | GPU utilization % | Peak VRAM MiB |
| --- | ---: | ---: | ---: | ---: |
| Original no export | 180.3–184.7 | 32.5–35.3 | 10.7–27.0 | 2428 |
| Original VP8/WebM | 126.1–126.9 | 27.2–28.5 | 7.3–7.3 | 2038 |
| Original MJPEG/AVI | 190.9–194.9 | 28.8–33.3 | 20.6–21.8 | 1030 |
| Optimized no export | 179.6–184.5 | 28.2–29.6 | 17.7–27.2 | 2441 |
| Optimized VP8/WebM | 177.2–179.5 | 32.1–32.9 | 15.8–24.9 | 2441 |
| Optimized MJPEG/AVI | 190.2–198.0 | 30.1–31.3 | 14.3–28.6 | 2441 |
| Optimized NVENC MP4 | 176.6–181.5 | 32.9–34.0 | 18.0–20.8 | 2541 |
| Optimized libx264 MP4 | 171.2–172.6 | 31.6–32.7 | 21.0–25.4 | 2441 |

An additional one-second NVIDIA driver sampling pass during the optimized trials
observed nonzero encoder-engine utilization only for the two NVENC runs:
means 1.0% and 2.7%, peaks 5% and 16%, over 29 and 27 samples.
The device encoder is active but lightly loaded at the measured pipeline rate.
The sampled software and AVI runs reported zero encoder-engine utilization.
The software WebM CPU bottleneck was associated with low overall GPU
utilization in the original runs, consistent with FIFO backpressure.

### Isolated encoder throughput and quality check

To distinguish pipe submission time from actual encoder throughput, a separate
single trial per encoder used the same first 60 decoded BGR frames of the
original annotated AVI. Frames were loaded before timing. Encoder service
throughput uses the sum of submission and close time, excluding runtime
probing and post-encode decode verification. All outputs independently
decoded to 60 frames at 30 FPS.

| Encoder | Submission + close s | Encoder service FPS | Mean BGR PSNR against the input frames (dB) |
| --- | ---: | ---: | ---: |
| OpenCV VP8 | 16.627 | 3.61 | 39.46 |
| OpenCV MJPEG | 1.026 | 58.49 | 47.70 |
| FFmpeg real-time VP8 | 0.539 | 111.28 | 35.59 |
| FFmpeg NVENC H.264 | 0.385 | 156.04 | 36.89 |
| FFmpeg libx264 H.264 | 0.335 | 179.19 | 35.57 |

This short encoder-only measurement demonstrates real-time capacity at 720p
for the selected accelerated and software alternatives. The PSNR calculation
uses the already lossy decoded AVI as the common input reference and describes
compression differences only. It also shows the quality/rate trade-off of the
new VP8 settings. This trial cannot rank sustained encoder speeds, quantify
subjective export quality, or establish a change in model accuracy. The full
analysis/export pipeline remained below 30 FPS even with these faster encoders.

## Validation and integrity

The archive CRC check passed for all 16 measured sessions. The exported video
member size matched the decoded output's file size and optimized exports used
the ZIP stored method. Frame counts, number of tracked observations, person
counts and confirmation source-frame IDs had one identical workload signature
across the 16 trials.

| Validation | Actual result |
| --- | --- |
| Targeted encoder, configuration, integration and dashboard tests with standalone FFmpeg 4.0 software encoding | 88 passed in 26.08 s. |
| Real standalone CLI smoke on `video2.mp4`, `--max-frames 45 --format mp4 --encoder auto` with FFmpeg 7.1 | Completed 45 frames, selected NVENC, verified all 45 frames at 30 FPS and valid ZIP CRC. Cold-run processing 10.72 s (4.20 FPS), end-to-end 17.64 s (2.55 FPS). |
| Real shared benchmark smoke, `--max-frames 25 --warmup-frames 25 --repeats 1 --export --format mp4 --encoder auto` with FFmpeg 7.1 | Both sequential and threaded trials completed with NVENC, 25 verified frames and zero abandoned frames each. Benchmark report contained encoder details and valid workload comparison. The single pair measured 5.47 and 8.51 processing FPS (1.557×). |
| Runtime small-dimension MP4 fallback | NVENC rejected 128 × 72 on this GPU. Auto selected FFmpeg libx264 and verified the three-frame output at 30 FPS. |
| Runtime MP4 fallback with missing standalone executable | Auto attempted the standalone encoders and OpenCV FFmpeg, then selected Media Foundation. Its three-frame output decoded at 30 FPS. Hardware status remained unknown. |
| Real NVENC cooperative cancellation at frame 20 | Report state cancelled. 38 frames decoded, 20 processed and 18 abandoned due to cancellation. The H.264 MP4 contained exactly the 20 processed frames at 30 FPS. ZIP CRC passed. |
| Inference profile `uv run --no-sync pytest -q` with `TEST_FFMPEG_PATH` and `TEST_NVENC_FFMPEG_PATH` set to FFmpeg 7.1 | 570 passed, 4 skipped in 38.00 s. The skips are existing opt-in pretrained tests. The initial suite run had one NVENC test-fixture failure because 128 × 72 is below the GPU encoder's supported minimum. The fixture was corrected to 640 × 480 and the entire suite passed. |
| Lightweight profile with `UV_PROJECT_ENVIRONMENT=.venv-ci`, `uv run --no-sync pytest -q` | 524 passed, 8 skipped in 25.94 s. Three standalone FFmpeg/NVENC tests were opt-in. The remaining skips are existing pretrained/model-dependent tests. Both profiles passed 100% measured core coverage. |
| `uv run --no-sync ruff check .`, `uv run --no-sync ruff format --check .` in both profiles | Passed. 105 files formatted. |
| CLI and benchmark help, dashboard JavaScript syntax, `git diff --check` | Passed. |

Deterministic tests cover ordered decoded frames, odd-dimension padding,
non-contiguous input, optional encoder discovery, NVENC preference and
software fallback, strict NVENC failure, short pipe writes, broken pipes,
silent missing-frame detection, bad frame shapes, cancel/failure cleanup,
disabled video/preview encoding and MP4 artifact range delivery. The optional
standalone tests can be exercised using the same local executable path:

```powershell
$env:TEST_FFMPEG_PATH = $encoderExe
$env:TEST_NVENC_FFMPEG_PATH = $encoderExe
uv run --no-sync pytest -q -o addopts= tests/unit/test_video_encoder.py tests/integration/test_video_runner.py
```

Individual trial reports, video outputs, isolated encoder measurements and
console logs remain in the ignored local `outputs/encoding-optimization/`
directory. The repository retains aggregate measurements only.

## Remaining work and checkpoint

- The full 401-frame export pipeline reached approximately 14–15 FPS during
  these trials, below the input's 30 FPS. Isolated encoding throughput
  indicates capacity for additional analysis-stage throughput. A subsequent
  authorized phase could investigate detection, tracking, host work and
  device utilization under controlled run conditions.
- The standalone encoders use distinct compression settings. Extended
  quality studies, sustained encoding and thermal/resource soak testing
  across more videos and resolutions remain open.
- Encoder availability is dependent on the supplied FFmpeg build, driver,
  frame dimensions, hardware resources and platform. The runtime probe
  handles initialization failures, while a later stream failure is reported
  and its partial video removed. Cooperative cancellation waits for active
  native inference and a blocking submission to finish. Abrupt process or
  storage failure and an indefinitely stalled native write require recovery
  outside the normal cooperative lifecycle.
- Output remains constant-rate annotated video without source audio.
  Real-world model accuracy and browser-specific H.264 playback under
  different platform codecs remain unverified. The generated full files
  were checked through actual native decoding.

This video encoding optimization phase is complete at the local checkpoint.

## Phase 2 - Dashboard and inference runtime optimization

### Scope and measurement protocol

Phase 2 investigates the supplied headless CUDA rate of 33.54 FPS, dashboard
rate of 13.9 FPS with all retention disabled, warmed threaded benchmark
rate of 45.41 FPS, and reported live-mode slowdown near frame 300.

The original implementation is commit `83955c4`. The measurements use the
authorized `data/video2.mp4` (2560 × 1440 at 30 FPS, 401 source frames).
Except for the explicitly described warm-up, live and isolated tests, every
comparison processed the first 300 frames with the same CUDA device,
1280-pixel output width, detector size 640, confidence 0.1, OSNet, ByteTrack,
15-frame confirmation, SegFormer and FP32 precision. Both bounded FIFOs
retained capacity eight. Video export, masks, crops, overlays, final preview
and upload retention were disabled.

For both implementations, one runtime processed a 90-frame warm-up prefix
before the measured warm trials. The actual loopback dashboard received the
video through its HTTP upload route and used the shared runner. An HTTP
client reproduced the visible browser's 500 ms incremental status polling
and downloaded a JPEG only when its source frame changed. The idle dashboard
variant made no such requests. A sampler-only headless trial used the
existing one-second resource sampling interval. Two cold tests created new
model runtimes in the same process, and the native OpenCV live test processed
all 401 frames. Each run recorded stage service times, wall-clock throughput,
queue wait/occupancy, completed frames, model reuse and memory use.
Per-stage CUDA synchronization was disabled. The profiler synchronized the
processing boundaries. Actual browser DOM rendering and input video playback
cost were outside this HTTP client measurement.

### Original and optimized measurements

The first matched runs occurred under a relatively slow execution condition.
The table gives measured processing and total runner rates. Warm headless
and actively polled dashboard rows are means of two trials. The other rows
are single diagnostic trials, including cold setup where applicable.

| Variant | Original processing / total FPS | Optimized processing / total FPS | Original processing / total s | Optimized processing / total s |
| --- | ---: | ---: | ---: | ---: |
| Warm headless | 14.25 / 14.09 | 14.84 / 14.68 | 21.05 / 21.29 | 20.23 / 20.45 |
| Warm dashboard, active polling | 13.56 / 13.41 | 14.67 / 14.48 | 22.13 / 22.38 | 20.51 / 20.77 |
| Warm headless with resource sampler | 13.91 / 13.76 | 14.58 / 14.38 | 21.57 / 21.80 | 20.57 / 20.87 |
| Warm dashboard, no consumer | 13.73 / 13.60 | 14.00 / 13.82 | 21.85 / 22.07 | 21.43 / 21.71 |
| Cold headless | 13.36 / 12.92 | 18.37 / 16.50 | 22.46 / 23.22 | 16.33 / 18.18 |
| Cold dashboard | 13.80 / 13.31 | 14.62 / 13.29 | 21.75 / 22.54 | 20.52 / 22.57 |
| Live, 401 frames | 14.32 / 14.20 | 21.95 / 21.79 | 28.01 / 28.23 | 18.27 / 18.41 |

Original warm headless trials measured 14.46 and 14.04 FPS. Original polled
dashboard trials measured 13.33 and 13.79 FPS. Optimized warm headless trials
measured 14.50 and 15.18 FPS. Optimized polled dashboard trials measured
13.92 and 15.41 FPS. Their means improved 4.1% and 8.2% respectively. The
original dashboard/headless difference was approximately 4.9%, much smaller
than the difference between the supplied manual observations. Cold and
live rates varied considerably, including changes in inference service
times across runs. Their rate differences cannot be attributed solely to
the code changes.

A subsequent real shared benchmark with metadata-only output, 300 measured
frames, a 90-frame warm-up and one sequential/threaded pair reached 37.19
sequential and 47.97 threaded processing FPS (1.290×). Its comparison was
eligible with identical workloads. The threaded detection, tracking and
fashion service means were 14.71 ms, 9.99 ms and 66.24 ms respectively.
The earlier 45.41 FPS threaded benchmark observation is consistent with
this faster execution condition.

To check the dashboard comparison under these conditions, the original
commit was extracted into a local ignored directory and run again using
the same installed environment, original source, model settings and
resource clock monitor. The optimized runtime was then run with the
variant order reversed. Each runtime had a 90-frame warm-up before the
following additional single-trial measurements:

| Variant | Processing FPS | Total FPS | Processing s | Total s | Render calls / s | JPEG calls / s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original headless | 47.61 | 46.54 | 6.30 | 6.45 | 300 / 1.310 | 0 / 0.000 |
| Original dashboard | 46.80 | 45.65 | 6.41 | 6.57 | 300 / 1.263 | 62 / 0.303 |
| Optimized headless | 47.87 | 46.91 | 6.27 | 6.40 | 0 / 0.000 | 0 / 0.000 |
| Optimized dashboard, 960 px at 2 FPS | 48.97 | 47.73 | 6.13 | 6.29 | 11 / 0.031 | 11 / 0.112 |
| Optimized dashboard, 640 px at 2 FPS | 48.13 | 46.87 | 6.23 | 6.40 | 11 / 0.033 | 11 / 0.045 |

The original dashboard already approached the original headless rate when
both were tested in the same faster conditions. The optimized dashboard
improved 4.7% relative to the original dashboard in this additional pair,
with a much smaller rendering and preview workload. A single pair is
limited evidence for throughput differences within the faster regime.
In both the original and optimized implementations, matched dashboard and
headless results were much closer than comparisons between the slow and
fast execution conditions.

The additional trials sampled NVIDIA graphics clocks from 855 to 2490 MHz,
predominantly P0 during processing, with occasional P4/P5 transition samples.
The active Windows power scheme was Balanced. The earlier trials lacked
clock samples, so the cause of the absolute-rate variation is unresolved.
No power setting or device configuration was changed. The large cross-run
variance is evident in the measured detection/decode and tracking service
times even with identical analysis settings.

### Overhead findings and changes

| Area | Measured evidence and decision |
| --- | --- |
| Rendering and repeated copies | Original slow warm headless rendered all 300 frames, spending 3.251 s in render service despite disabled visual outputs. An original full-resolution BGR frame is 11,059,200 bytes. An isolated copy of that geometry averaged 1.83 ms. The optimized runner renders only for export, native display, due JPEG publication or the final retained JPEG. It preserves independent model-input and crop ownership where required. No-consumer, non-retaining headless/dashboard runs made zero render calls. |
| Preview generation and resizing | Original active dashboard encoded 62 JPEGs in each slow trial (1.274 s average preview service), including publications between browser downloads. Optimized active dashboard encoded 23 and 22 JPEGs (0.867 s mean total service), and the idle dashboard encoded zero. The JPEG receives the original rendered image, so preview sizing is independent of the export/display resize. At 960 pixels, direct area resampling of the full-resolution image costs more per JPEG than resampling the previously resized output, while demand and cadence reduce the total work. The isolated 960- and 640-pixel JPEG tests averaged 9.46 and 3.62 ms, with 86,286 and 45,840 mean encoded bytes. The fast 640-pixel dashboard trial spent 45 ms in preview encoding versus 112 ms for 960 pixels. |
| HTTP and browser polling | Slow original active trials made 45/44 status and 28/30 preview requests. Optimized trials made 43/39 status and 23/22 preview requests. Original status request means were 7.27/6.28 ms and optimized means were 8.37/7.08 ms. Original JPEG response means were 7.32/6.75 ms and optimized means were 6.92/6.06 ms. HTTP transfers occur on request threads, using immutable encoded snapshots. A three-second preview-interest lease gates new publications while the analysis tab is visible and needed. |
| Progress and serialization | Progress remained at first frame, every fifth frame and confirmation boundaries, protecting existing progress/cancellation behavior. Its measured dashboard service total was approximately 5 ms per 300-frame slow trial. Incremental gallery reads were already supported. Snapshot references are captured under the manager lock and detached/serialized outside it, reducing the duration of lock ownership. An isolated 500-iteration measurement on the six-person report measured 37,006-byte full JSON, 0.666 ms deep copy and 0.244 ms JSON serialization. An incremental status-shaped payload measured 4,483 bytes, 0.072 ms copy and 0.027 ms serialization. These small session measurements do not identify serialization as a dominant bottleneck. |
| Resource monitoring | The one-second sampler-only headless variant originally reached 13.91 FPS versus 14.25 FPS mean headless. Variation between runs prevents assigning this difference wholly to monitoring. The sampler itself ran outside the analysis pipeline. The optimized dashboard samples every two seconds by default, configurable via YAML. Measured sampling-service means were about 74–95 ms, including the subprocess and host sampling. The faster dashboard trials each recorded four samples. |
| Disk operations | Real upload requests took 42–78 ms in the slow comparisons outside runner wall time. All measured image and video retention was disabled. Six metadata storage calls averaged roughly 5 ms each in warm slow trials, and original/optimized finalization was about 0.1–0.2 s. The session JSON/CSV/ZIP remain available. No live JPEG is written to disk. |
| Model initialization and placement | Ultralytics 8.4.220 creates a separate fused predictor from the CPU checkpoint. Inspecting only the checkpoint gave a misleading CPU device report. Active predictor parameters, OSNet and SegFormer parameters were verified on `cuda:0` with FP32 in both old and new fast-regime runs. Model load and synthetic warm-up are reported separately from frame processing. |

The new preview settings are `pipeline.preview_max_side` (default 960,
160–1920 pixels) and `pipeline.preview_fps` (default 2, 0–10 FPS).
The dashboard exposes them in its existing controls and requests interest
only while its analysis view is visible. A zero rate disables live preview.
A final JPEG is generated from the last processed frame when retention is
enabled, independently of live rate and demand. Live image bytes remain
latest-only and bounded by 2 MiB. A slow HTTP reader retains its immutable
snapshot and never holds the publisher lock while transmitting it. No
analysis frames are skipped by the preview policy.

The optimized slow, idle and headless trials increased consumer waits on
the tracking FIFO because work no longer accumulated in rendering. For
example, in the first warm polled pair, outgoing queue consumer-wait time
increased from 15.91 to 18.53 s, while mean queue depth fell from 0.66 to
0.29 packets. The detector/decode stage remained the main throughput
constraint. Original slow dashboard decode/detection averaged 15.56/58.86
ms in trial 1, with outgoing queue full only about 2% of observed time.
The queue capacity remains eight.

### Model lifecycle and resource bounds

The shared runner already cached compatible inference objects. Phase 2
adds configurable synthetic warm-up for a new runtime and retains one
compatible model set, preserving the cache when the next session has
matching effective device, weights and model settings. Warm-up exercises
the detector at source geometry, OSNet on its configured input geometry
and SegFormer on an artificial crop. It creates no tracking observations
or session results. Each session still creates independent tracker,
identity manager and confirmation buffer instances. After a run, the
YOLO predictor releases its last batch, dataset, results and plotted-image
references, while the initialized inference network remains reusable.
Failed warm-up invalidates the cache. Warm-up may be disabled using
`pipeline.warmup_models: false` or `--no-warmup-models`.

The first original slow 90-frame warm-up had 6.02 s of startup and 13.02 s
processing, including lazy fashion initialization. Its total was 19.23 s.
The optimized run recorded 3.66 s of model loading and 5.77 s of synthetic
warm-up within 10.26 s startup, 6.99 s processing and 17.35 s total.
In the additional fast trials, the original/optimized warm-up sessions
took 6.62/6.24 s in total, respectively. Their processing times were
3.64/1.97 s. Subsequent compatible runs reported zero model load and
warm-up time. These measurements separate startup relocation from total
time savings. Warm-up introduces an up-front cost for a video that never
confirms a person.

After the warm-up and the first shape variations, sampled PyTorch
allocated memory was approximately 226.4 MiB across the repeated optimized
slow sessions, with reserved memory stable at 786 MiB. End-of-run process
RSS ranged from about 1487 to 1531 MiB across the warm optimized trials.
Original allocated memory similarly stabilized near 226.4 MiB and reserved
memory near 768 MiB. These observations cover the measured short repeat
sessions only. PyTorch retains its allocator cache for compatible sessions.
The standalone CLI now uses aggregate profiling with real counts, totals
and means, avoiding growing per-frame timing and queue sample lists on
unlimited-length CLI runs. The dashboard and benchmark retain detailed
profiles for their bounded frame-limit workloads.

### Transformers processor and separate FP16 experiments

Installed Transformers 4.57.6 supports both `SegformerImageProcessor` and
`SegformerImageProcessorFast` for the pinned model. Six exact selected
source crops from the representative video were re-extracted from their
original frame coordinates. Each fashion candidate processed them three
times after an initial warm-up. Mask comparisons use the existing FP32
slow processor prediction as the reference, with pixel agreement and
per-class intersection-over-union on the crop-sized output.

| Fashion candidate | Mean service ms | Mean pixel agreement | Mean class IoU per crop (averaged) | Minimum class IoU |
| --- | ---: | ---: | ---: | ---: |
| FP32, slow processor | 104.09 | Reference | Reference | Reference |
| FP32, fast processor | 87.44 | 99.9946% | 0.99926 | 0.98214 |
| FP16, slow processor | 103.88 | 99.9849% | 0.99840 | 0.98214 |

Both candidates retained the same label sets on all six crops, but
produced small pixel-level mask and attribute differences on every crop.
The fast processor changed normalized input tensor values by mean absolute
errors from approximately 0.0000015 to 0.0000163, with maximum error 0.01751.
The fast processor provided an isolated fashion service-time improvement.
On this six-person clip the impact on whole-video throughput is small.
The project explicitly selects `use_fast=False` to preserve the qualified
slow masks and avoid the implicit-default Transformers warning. The
checkpoint's separate unused `reduce_labels` configuration warning remains.

FP16 was evaluated independently for all three models:

| Model | Actual evidence | Decision |
| --- | --- | --- |
| YOLOv8n | Active CUDA predictor confirmed FP32 and FP16 parameter dtypes. On 16 predecoded frames, average detector call time was 12.80 ms FP32 and 11.53 ms FP16. FP32 internal preprocess/inference/postprocess means were 1.02/5.55/3.11 ms, and FP16 means 1.10/5.90/1.68 ms. Detection counts agreed on all 16 frames, while no frame had an identical ordered bounding-box list. A full warmed 300-frame FP16-detector trial used the same six identities, 1617 tracked observations and confirmation source frames, with differences in the complete crop/garment result signature. Throughput was 14.08 FPS in the slow regime. | Retain FP32. The numerical coordinates changed and the full pipeline exhibited no measurable gain over the matched slow FP32 headless mean. |
| OSNet | On the six source crops, isolated FP32/FP16 embedding service means were 52.99/61.37 ms. Minimum matching cosine similarity was 0.999911 and maximum pairwise similarity delta was 0.003049. A 300-frame trial with only OSNet converted to FP16 matched the original full workload and garment result signature, at 13.25 FPS. | Retain FP32, which was faster in these measurements. |
| SegFormer | Actual FP16 model and input tensors produced valid masks but changed some pixels and attributes, with the isolated results above. Mean service time was similar to FP32. | Retain FP32 pending broader segmentation qualification. |

These are relative numerical/behavioral comparisons against FP32 on one
unlabeled video. They establish compatibility and observed differences, while
tracking and fashion accuracy against ground truth remain open. No lower
precision or fast preprocessing was enabled in the production pipeline.

The original local OpenCV thread setting after importing Ultralytics was
one, despite OpenCV reporting 16 threads before the inference imports.
Controlled 120-frame native thread-count trials at one, two and four threads
remained in the same slow throughput range (approximately 12.90–14.28 FPS).
The runtime retained the existing native thread configuration.

### Live mode around frame 300

The full native OpenCV runs completed and displayed all 401 frames. Their
processing rates over frames 1–100, 101–200, 201–300 and 301–400 were
12.02/14.31/15.08/16.60 FPS originally and 14.57/31.86/21.34/28.18 FPS
after the changes. The reported sudden decline after frame 300 was absent
in both reproductions. Original mean display-wait time was about 40 ms
per presentation, including 40.20 ms over frames 301–400. The optimized
run averaged 28.14 ms for that window. The faster run's outgoing queue
was full about 47% of the observation time, consistent with the native
display's deliberate one-frame acknowledgement backpressure. Inference
speed varied substantially between runs. The GUI pacing, frame-order
semantics and queue capacity are preserved.

### Validation and integrity

Across 21 full 300-frame FP32 sessions in the initial and additional matched
measurements, the workload and complete confirmation/category/attribute
signature (excluding session identifiers) was identical. All completed
300 decoded/detected/tracked/processed frames with 1617 observations, six
confirmed identities, zero skipped or abandoned analysis frames, valid
archive CRCs and zero retained JPEG/PNG/video members when retention was off.
The benchmark pair also completed matched valid workloads.

| Validation | Actual result |
| --- | --- |
| Initial focused preview/configuration/dashboard/fashion/integration suite | 122 passed, two failed because the first snapshot refactor omitted its return for an older job without an active preview. Corrected the return path before full validation. |
| Full inference suite with optional standalone FFmpeg and NVENC paths | 585 passed, 4 skipped in 19.76 s. The remaining skips are existing opt-in pretrained tests. |
| Full lightweight suite | 539 passed, 8 skipped in 16.73 s. Both environments passed 100% measured core coverage. |
| Real standalone CLI on CUDA with NVENC MP4, 30 frames, 1280 × 720 output, preview side 640 and live rate zero | Completed and verified 30 frames at 30 playback FPS. The archived final JPEG decoded to 640 × 360 from source frame 29. All three active inference networks reported CUDA and FP32. Processing 0.99 s, startup 5.68 s including 1.63 s model load and 1.68 s warm-up, finalization 0.24 s, CLI end-to-end 6.91 s. |
| Real shared benchmark with 90-frame warm-up and 300 measured frames per mode, one pair, metadata only | Completed, eligible comparison. Sequential 37.19 FPS and threaded 47.97 FPS, both active CUDA FP32. |
| Ruff lint/format in both profiles, CLI/benchmark help, dashboard JavaScript syntax, Git diff validation | Passed. 105 Python files formatted. |

Added deterministic regression coverage for preview leases, wall-clock
cadence, independent JPEG dimensions, consumer-free rendering, final
retention at zero live rate, preview interest requested during analysis,
status interest validation, one-time compatible warm-up, warm-up failure
cleanup, active predictor placement and aggregate CLI profiling. Existing
tests continue to exercise slow HTTP readers, job isolation, cancellation
and output integrity.

Raw diagnostics and generated session outputs stay in the ignored
`outputs/runtime-optimization/` directory. The cross-condition original
implementation was extracted locally using Git archive and used the
existing environment. No working dependencies or checkpoints were replaced.

### Remaining limitations and checkpoint

Matched dashboard versus headless comparisons establish a relatively small
dashboard throughput difference under the same runtime conditions. Preview
and rendering workloads decreased substantially. Large rate variations
between the slow and fast execution conditions require further host/device
investigation under controlled power, temperature and background-load
measurements. The earlier 33.54 FPS headless observation is within the
range of rates seen during this phase, while its specific conditions and
the cause of the manual dashboard gap remain unknown.

The short repeated sessions support bounded model reuse and latest-only
image storage. Extended soak tests, broader labeled model-precision
qualification and actual browser DOM/rendering performance remain open.
Dashboard session metadata remains proportional to the retained job history.
Cooperative cancellation continues to wait for active native operations.

Phase 2 is complete at the local checkpoint. Await authorization before any
further optimization phase.

## Phase 4 - Correctness, robustness and model-output validation

The Phase 3 checkpoint (`83bc6b3`) was the starting point for this validation.
The acceptance findings in the Phase 4 request, the dashboard's region-inspection
notes and the earlier fashion smoke and dashboard checks informed the tests.
The runtime used the existing local PyTorch 2.9.0+cu128, YOLOv8n, ByteTrack, OSNet,
and pinned SegFormer checkpoint on the RTX 4050 Laptop GPU. All active CUDA models
reported FP32. The three-stage execution, model settings and one-time selection
of a confirmed fashion observation remain in use.

### Decoder termination and failure handling

Previously, `decoder_ended_before_reported_count` was assigned to the report's
termination reason, while the terminal state was still `completed` and the CLI
returned 0. OpenCV's `VideoCapture.read()` can return false for both EOF and a
decoding problem. A container's reported frame count can also be incorrect.
The shared runner now fails conservatively when the decoder stops before both
the available positive count and the configured frame limit. The fully processed
prefix is finalized, including any independently verified annotated video. Its
report, structured metadata and archive identify the failed state. The dashboard
shows the failure, allows downloading the partial artifacts and distinguishes
those artifacts from a completed session. The benchmark excludes failed trials
from a speedup comparison.

| Condition | State | Termination reason | CLI exit |
| --- | --- | --- | ---: |
| EOF at reported count | Completed | `decoder_end` | 0 |
| Requested limit reached | Completed | `frame_limit` | 0 |
| Cooperative user cancellation | Cancelled | `cancelled` | 130 |
| EOF before available count and limit | Failed | `decoder_ended_before_reported_count` | 1 |
| No decoded frames with unavailable count | Failed | `no_decodable_frames` | 1 |
| Source probe or raised decoder error | Failed | `source_probe_failed` / `decoder_failure` | 1 |
| Other runtime exception | Failed | `processing_failure` | 1 |
| Nonempty EOF with unavailable or underreported count | Completed with metadata warning | `decoder_end` | 0 |
| Invalid arguments or missing required local CLI file | Argument error | CLI validation | 2 |

The additive `source_frame_count_status` field uses `matched`, `not_verified`,
`unavailable`, `underreported` or `overreported_or_incomplete`. A limit or
cancellation cannot verify the entire source. A count mismatch can indicate
inaccurate metadata or a damaged source. A decoded count exceeding the metadata
proves that the reported count was too small. When the metadata is unavailable,
successful nonempty EOF is qualified by a warning. A false decoder return at
the reported count is still only as reliable as the container and backend.
The counters continue to distinguish successfully decoded frames from actually
processed frames and abandoned decoded frames.

Actual input validation used a generated 25-frame, 30 FPS MJPEG AVI and shortened
copies of its bytes. The 60%-length copy opened with a reported count of 25 and
delivered 14 frames. The CLI returned 1, wrote a failed report and finalized an
OpenCV/FFmpeg MJPG AVI verified at 14 frames. With the same truncated source and
a 10-frame limit, the CLI completed ten frames and returned 0. A severely
truncated copy could not be opened and returned 1 (`source_probe_failed`), and a
missing detector checkpoint returned 2 during CLI validation. The loopback HTTP
dashboard independently returned the failed 14-frame job and downloadable ZIP
with valid CRCs, then a failed unreadable-input job, then a successful 25-frame
blank-input job using the cached CUDA models. All three dashboard upload copies
were removed with retention disabled.

### Anonymous tracking observations

Two representative local clips were inspected from the original footage and
the actual detector/tracker output. Diagnostic instrumentation recorded boxes,
frame IDs, confirmation events and association decisions in ignored local
outputs. Selected annotated frames and crowded or transition frames were
reviewed visually. There are no labeled per-frame object annotations, and the
observations below are a manual audit of these clips.

| Clip | Source | Detector boxes | Resolved observations | Confirmed IDs | Visual observation |
| --- | --- | ---: | ---: | ---: | --- |
| `video2.mp4` | 401 frames, 30 FPS, 2560×1440 | 1,873 | 1,827 | 6 | Three people and their three mirror reflections |
| `video3.mp4` | 496 frames, 24 FPS, 2560×1440 | 991 | 932 | 4 | Two people, each assigned a new ID after obstruction |

In `video2.mp4`, the reflective wall produces three simultaneous, spatially
distinct reflected detections. These account for three of the six confirmed
IDs. All six anonymous IDs had exactly one ByteTrack ID. Tracks first resolved
at frame 4 and confirmed at frame 18 after 15 distinct valid observations.
Each selected source frame preceded confirmation and was among those observations.
One track missed frame 339 and resumed at frame 340 with the same ID. Reflected
tracks left the image earlier than the actual people. The six IDs remained
associated with the same direct or reflected subjects in the inspected frames.
Extra low-confidence partial detections appeared on frames 203–207 and 235 near
the clipped reflections at the left edge, without creating additional confirmed
IDs. No pair of returned detection boxes reached IoU 0.7 in either clip
(maximum approximately 0.498 in each). There were no duplicate resolved person
IDs within any delivered frame. This overlap check cannot detect separate
reflection boxes as duplicates of physical people.

In `video3.mp4`, overlapping boxes remained associated with their respective
subjects during the unobstructed walk. Near frame 430, the foreground obstruction
masked portions of both people. The original tracks last resolved at frames 419
and 448. New tracks resolved at frames 458 and 463, respectively, and each
confirmed after 15 valid observations (frames 472 and 477). Manual review of the
emerging subjects shows fragmentation of the original two identities. An
independent repeat recorded the two new association decisions as
`new_below_threshold`. Their best cosine similarities were 0.672 and 0.622,
below the configured 0.75 threshold. For the first new track, the strongest
candidate was the other person's old identity. Decreasing the threshold could
therefore create incorrect associations. The current thresholds and anonymous
session constraints remain in place. Reflection handling and appearance matching
through severe occlusion need labeled validation before model or association
tuning. These clips establish specific observed limitations, with no formal
ID-switch, recall or precision estimate.

### Segmentation, clothing attributes and source provenance

The pinned SegFormer processor uses RGB input, 512×512 preprocessing, ImageNet
mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`, and
`do_reduce_labels=False`. Inference used the qualified slow `SegformerImageProcessor`.
The legacy ignored `reduce_labels` warning still occurs. All 18 class IDs were
read from the checkpoint configuration, including Background (0), Left-shoe (9),
Right-shoe (10), Left-leg (12), Right-leg (13), Left-arm (14), and Right-arm (15).
For all six selected `video2.mp4` crops, the actual input tensors matched the
processor's independent OpenCV BGR-to-RGB conversion path exactly. Independent
model inference using the processor's semantic-segmentation postprocessing
reproduced every retained foreground class mask at original crop size. The
production implementation resizes logits with bilinear interpolation before
argmax. Foreground masks were non-overlapping Boolean arrays with background
and unpredicted classes omitted.

The six lossless selected source arrays matched their original decoded bounding-box
slices exactly. All 53 saved mask PNGs matched the in-memory Boolean masks, and
each recorded pixel count and coverage matched the decoded PNG and selected crop
area. The four selected `video3.mp4` crops and their 43 PNG masks also matched
their original source slices and in-memory masks exactly. All 29 predicted
`video2.mp4` garment regions passed an independent masked BGR-to-HSV
dominant-color vote check. Colors are coarse image estimates affected by lighting,
reflections and segmentation error. Color extraction returns `unknown` below 20
masked pixels, independently of the garment presence threshold. The JSON, JSONL,
persons CSV and category CSV preserved the selected source frame, bounding box and
separate confirmation frame. Aggregate category counts, ratios, garment colors
and identity color counts agreed with the underlying records. In the retained
session, there were six person rows, 53 category rows and 29 aggregate rows, with
valid archive CRCs. Source comparison was done before JPEG compression. A visual
review of source crops and gallery overlays showed broadly aligned clothing
regions with some imperfect part boundaries and accessory/footwear classifications.
Anatomical left/right accuracy cannot be established without labeled masks.

The disputed shoe counts are reproduced exactly. The presence threshold is 1%
of the entire selected crop, including background. All six selected crops had
nonempty masks for both shoe classes. The left-shoe coverage range was
0.768–1.985%, so five of six met the threshold (83.33% prevalence). Right-shoe
coverage ranged from 0.340–0.996%, so none met the threshold (0% prevalence).
These are session-ID statistics and include reflections. The 0.996% region can
round to 1.0% at one decimal place while failing the threshold. Right-shoe masks
and estimated colors correctly remain available in segmentation details and CSV
records, while the presence and garment-color aggregates exclude those regions.
The dashboard now labels below-threshold predictions and shows coverage to three
decimal places in the segmentation details. No class remapping, threshold
change or model accuracy claim is justified by these observations.

### Runtime isolation and refresh decision

Three full 401-frame CUDA sessions of `video2.mp4` yielded the same observation,
confirmation, selected-source and garment attribute signatures, independent
session IDs, and no skipped or abandoned frames. The two metadata-only repeats
reused the warmed models. A 25-frame black video produced no detections,
confirmed IDs or clothing results. Cancellation on the progress callback at
frame 20 processed 20 frames and abandoned eight decoded frames; the next
independent 50-frame session confirmed six IDs again with the cached models.
An explicit CPU run of the black video processed five frames, with all three
models reporting CPU FP32. Device-resolution tests exercise Auto's CPU fallback
when CUDA is unavailable, including error handling for an explicit CUDA request.

| Run | Processing FPS | Wall time (s) | Processed / decoded | Abandoned | Confirmed / analyzed |
| --- | ---: | ---: | --- | ---: | --- |
| `video2.mp4`, cold diagnostic trace and retained crops/masks | 13.15 | 44.22 | 401 / 401 | 0 | 6 / 6 |
| `video2.mp4`, first warmed metadata-only repeat | 22.30 | 18.15 | 401 / 401 | 0 | 6 / 6 |
| `video2.mp4`, second warmed metadata-only repeat | 45.76 | 8.88 | 401 / 401 | 0 | 6 / 6 |
| `video3.mp4`, cold diagnostic trace and retained crops/masks | 21.63 | 36.73 | 496 / 496 | 0 | 4 / 4 |
| `video3.mp4`, warmed decision trace, metadata only | 17.06 | — | 496 / 496 | 0 | 4 / 4 |
| Blank CUDA, warmed, metadata only | 98.66 | 0.31 | 25 / 25 | 0 | 0 / 0 |
| Cancelled CUDA, metadata only | 20.28 | 1.09 | 20 / 28 | 8 | 6 / 6 |
| Restart CUDA, 50-frame limit, metadata only | 36.23 | 1.47 | 50 / 50 | 0 | 6 / 6 |
| Blank CPU, cold, five-frame limit, metadata only | 21.48 | 1.94 | 5 / 5 | 0 | 0 / 0 |

The trace runs include local diagnostic copies, and retention and startup states
differ from metadata-only runs. The rates demonstrate actual execution under
varying runtime conditions, with no controlled before-and-after speedup claim.
At the end of the three 401-frame sessions, the CUDA allocator reported 193.42 MiB
allocated and 736 MiB reserved each time. Process RSS was 1,531.68, 1,514.20 and
1,514.68 MiB, respectively, including the diagnostic process. The short repeats
show consistent post-session GPU allocation and no upward RSS trend. Extended
soak behavior on long, busy videos remains unverified.

Periodic fashion refresh is deferred. The confirmation buffer intentionally
emits one selected crop per anonymous identity, session metadata accepts one
fashion record, and crop/overlay artifacts are immutable. Supporting periodic
updates safely requires revision and aggregation contracts, provenance-aware
retention and a bounded inference schedule. The Phase 2 warm SegFormer calls
took approximately 62–66 ms per person in the fast regime, with slower calls
under other runtime conditions. Repeated inference on several visible tracks
could increase output-stage latency. No refresh throughput qualification was
performed. The efficient default and source-frame-only overlay restriction stay
in effect. Future refresh work requires separate authorization and comparison.

All diagnostic traces, crops, masks and generated events remain in ignored
`outputs/phase4-validation/`. The repository records aggregate measurements and
decisions only. No pretrained weights or dependencies were changed.

### Regression and workflow checks

| Check | Result |
| --- | --- |
| Initial focused runner, decoder, storage, dashboard and profiling suite | 92 passed in 27.63 s. |
| Full Windows inference suite, including opt-in pretrained CPU/CUDA, OSNet, FFmpeg and NVENC cases | 612 passed in 121.17 s, 100% measured core coverage. |
| Full lightweight suite | 562 passed, 8 skipped in 35.79 s, 100% measured core coverage. Skips require the inference environment or optional encoders. |
| Ruff lint/format (both environments), dashboard JavaScript syntax, Git diff checks | Passed. |
| Actual loopback dashboard in an isolated headless Chrome profile | Failed 14-frame truncated input displayed the error and partial results download. A subsequent 50-frame CUDA run completed, showed six confirmed IDs and the expected left/right shoe statistics, with below-threshold region labels. No uncaught browser exceptions. |

New regression cases cover both execution modes on premature EOF, zero decoded
frames, unknown and underestimated source counts, configured limits, verified
partial export, CLI error/cancellation exit status, dashboard HTTP failure state
and artifact download, benchmark rejection, empty decoded images, people-free
videos and distinct left/right shoe presence flags at the 1% boundary. Existing
tests cover invalid boxes and crops, missing assets, distinct valid confirmation
observations, lost-track lifetime and reuse, same-frame identity reservation,
tracker/session reset, storage rollback and current-frame mask alignment.

The initial diagnostic script incorrectly expected foreground masks to cover
every crop pixel, then stopped at its assertion. Correcting the diagnostic to
permit background pixels allowed the complete trace and all subsequent checks.
The production masks followed the documented foreground-only contract.

Phase 4 closes the decoder completion defect and records the model-output
limitations observed on representative clips. Quantitative accuracy, safe
reflection rejection, severe occlusion recovery, longer-running resource
measurements, and optional fashion refresh remain open for a future authorized
phase.

## Phase 5 - Final acceptance and release preparation

### Trial conditions and results

The acceptance matrix ran on Windows with Python 3.12, PyTorch 2.9.0+cu128,
torchvision 0.24.0+cu128, an RTX 4050 Laptop GPU with 6 GiB VRAM and driver 621.14,
and the existing portable FFmpeg 7.1 essentials build. Every trial used the first
300 frames of the authorized 2560 × 1440, 30 FPS clip. Rendered video and live
display input used a width limit of 1280 (1280 × 720). The browser presets retained
their distinct preview dimensions, refresh rates and artifact settings. Detection
size 640, confidence 0.1, FP32, ByteTrack, OSNet, 15 valid observations to confirm,
SegFormer and FIFO capacity eight were common across conditions. Headless, live
and encoder comparisons disabled retained images. The CPU runner used the same
models and frame limit.

There were three warmed trials per condition. A cache-cold 300-frame trial for
each device included model load and synthetic warm-up before its processing timer,
and served as the priming run for the same compatible model cache. The CPU
cache-cold run followed CUDA and reused the Python process. The CUDA matrix used
forward, reverse and rotated condition order. The browser matrix ran afterward
with the same warmed CUDA models, alternating preset order. CPU trials followed
the browser. Each run reset tracking and confirmation state. Detailed profiling
synchronized CUDA at processing boundaries. Resource sampling requested two-second
intervals. No inference tests ran alongside the matrix.

The tables report medians across the three trials or the single cold trial.
Runner end-to-end includes startup and artifact finalization. Browser wall time
starts at the Run click and includes upload and terminal polling. Frame latency
runs from decode through completed analysis and includes queue residence and
synchronous display or encoder backpressure where present. Percentile columns are
medians of per-trial percentiles. Submission times are host-observed service,
including possible pipe backpressure. Queue occupancy refers to detection-to-tracking
(Q1) and tracking-to-output (Q2). CPU and GPU utilization and memory peaks are
sampled, with Python CPU expressed relative to one core. Host RAM and physical
VRAM include other applications, display and any resident allocations. GPU usage
during CPU trials reflects activity on the physical adapter.

| Condition | Individual processing FPS | Median processing FPS | Runner E2E FPS | Startup s | Processing s | Finalize s | Runner wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA headless (cache-cold) | 17.09 | 17.09 | 10.11 | 12.01 | 17.55 | 0.11 | 29.67 |
| CPU headless (cache-cold) | 0.77 | 0.77 | 0.75 | 8.36 | 392.03 | 0.15 | 400.54 |
| CUDA sequential | 35.85 / 11.52 / 11.41 | 11.52 | 11.41 | 0.10 | 26.03 | 0.14 | 26.28 |
| CUDA threaded headless | 47.02 / 13.30 / 13.10 | 13.30 | 13.16 | 0.11 | 22.55 | 0.12 | 22.80 |
| CPU threaded headless | 1.39 / 0.79 / 0.78 | 0.79 | 0.79 | 0.09 | 381.14 | 0.17 | 381.39 |
| CUDA OpenCV live | 26.72 / 29.91 / 30.05 | 29.91 | 29.58 | 0.05 | 10.03 | 0.05 | 10.14 |
| Dashboard Performance | 11.96 / 12.19 / 12.33 | 12.19 | 12.07 | 0.10 | 24.62 | 0.13 | 24.85 |
| Dashboard Visual Analysis | 12.44 / 12.71 / 11.76 | 12.44 | 12.21 | 0.11 | 24.12 | 0.35 | 24.57 |
| Dashboard Full Export | 11.61 / 12.50 / 11.80 | 11.80 | 11.07 | 0.11 | 25.43 | 1.59 | 27.10 |
| WebM software VP8 | 14.33 / 11.75 / 12.11 | 12.11 | 11.60 | 0.09 | 24.77 | 1.00 | 25.86 |
| AVI MJPEG | 12.49 / 13.12 / 11.92 | 12.49 | 11.43 | 0.09 | 24.02 | 2.13 | 26.24 |
| MP4 software H.264 | 11.49 / 11.53 / 11.91 | 11.53 | 10.97 | 0.08 | 26.02 | 1.26 | 27.35 |
| MP4 NVENC H.264 | 12.54 / 12.34 / 12.19 | 12.34 | 11.63 | 0.09 | 24.31 | 1.29 | 25.78 |

| Condition | Mean ms | P50 ms | P95 ms | P99 ms | Encode s | Display wait s | Presentation FPS | Browser wall s | Browser E2E FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA headless (cache-cold) | 213.54 | 108.83 | 577.53 | 839.95 | 0.00 | 0.00 | — | — | — |
| CPU headless (cache-cold) | 10396.93 | 12620.23 | 19088.96 | 38179.53 | 0.00 | 0.00 | — | — | — |
| CUDA sequential | 86.11 | 59.50 | 378.32 | 419.79 | 0.00 | 0.00 | — | — | — |
| CUDA threaded headless | 282.98 | 195.50 | 687.38 | 940.01 | 0.00 | 0.00 | — | — | — |
| CPU threaded headless | 10148.31 | 12497.71 | 18646.12 | 35581.84 | 0.00 | 0.00 | — | — | — |
| CUDA OpenCV live | 560.39 | 576.50 | 675.73 | 768.13 | 0.00 | 7.22 | 30.28 | — | — |
| Dashboard Performance | 312.40 | 210.88 | 770.60 | 1115.89 | 0.00 | 0.00 | — | 25.33 | 11.85 |
| Dashboard Visual Analysis | 346.86 | 257.74 | 822.81 | 1264.55 | 0.00 | 0.00 | 1.83 | 25.08 | 11.96 |
| Dashboard Full Export | 436.22 | 398.90 | 898.45 | 1563.76 | 0.50 | 0.00 | 1.11 | 27.88 | 10.76 |
| WebM software VP8 | 358.02 | 311.33 | 761.50 | 976.50 | 0.45 | 0.00 | — | — | — |
| AVI MJPEG | 465.55 | 444.34 | 800.11 | 1191.25 | 6.03 | 0.00 | — | — | — |
| MP4 software H.264 | 370.17 | 336.88 | 743.89 | 988.78 | 0.54 | 0.00 | — | — | — |
| MP4 NVENC H.264 | 352.37 | 315.66 | 765.93 | 1041.12 | 0.44 | 0.00 | — | — | — |

| Condition | Q1 mean % | Q2 mean % | Q1 full % | Q2 full % | System CPU avg/peak % | Python CPU avg % | GPU avg/peak % | RSS peak MiB | System RAM peak MiB | VRAM peak MiB | Samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA headless (cache-cold) | 22.9 | 1.4 | 0.2 | 1.1 | 31.7/41.9 | 143.5 | 15.1/44.0 | 1901.3 | 14395.4 | 2707.0 | 15.0 |
| CPU headless (cache-cold) | 73.9 | 0.0 | 59.2 | 0.0 | 28.3/56.5 | 321.9 | 0.3/4.0 | 2954.3 | 14500.4 | 1366.0 | 187.0 |
| CUDA sequential | — | — | — | — | 26.1/30.3 | 138.8 | 25.4/42.0 | 1856.0 | 13576.6 | 1364.0 | 13.0 |
| CUDA threaded headless | 24.4 | 1.3 | 0.9 | 1.1 | 29.3/34.1 | 192.9 | 23.8/39.0 | 1906.8 | 13584.6 | 1364.0 | 11.0 |
| CPU threaded headless | 74.4 | 0.0 | 59.8 | 0.0 | 31.5/51.3 | 324.4 | 0.3/4.0 | 2787.7 | 14618.9 | 1366.0 | 178.0 |
| CUDA OpenCV live | 82.3 | 89.7 | 57.4 | 72.6 | 34.1/37.9 | 198.4 | 23.8/44.0 | 2140.5 | 13772.1 | 1364.0 | 5.0 |
| Dashboard Performance | 25.2 | 1.3 | 0.5 | 1.1 | 27.6/32.5 | 173.4 | 22.9/38.0 | 1955.2 | 13963.2 | 1366.0 | 12.0 |
| Dashboard Visual Analysis | 25.5 | 5.7 | 1.3 | 3.3 | 27.7/33.7 | 190.6 | 23.0/41.0 | 1938.7 | 13873.0 | 1366.0 | 12.0 |
| Dashboard Full Export | 25.3 | 14.6 | 2.2 | 5.6 | 28.7/34.9 | 192.4 | 22.1/44.0 | 1963.7 | 14240.2 | 1466.0 | 13.0 |
| WebM software VP8 | 23.0 | 6.8 | 0.9 | 1.0 | 32.3/38.2 | 190.7 | 26.9/100.0 | 1951.0 | 13626.8 | 1364.0 | 13.0 |
| AVI MJPEG | 24.6 | 21.2 | 1.4 | 3.1 | 30.5/39.9 | 205.0 | 23.0/42.0 | 1949.4 | 13547.7 | 1364.0 | 13.0 |
| MP4 software H.264 | 21.0 | 8.5 | 0.7 | 1.3 | 32.1/37.6 | 188.6 | 29.5/100.0 | 1941.1 | 13649.1 | 1364.0 | 13.0 |
| MP4 NVENC H.264 | 22.8 | 7.4 | 0.6 | 1.4 | 31.3/47.2 | 191.6 | 20.6/42.0 | 1953.1 | 13800.1 | 1464.0 | 13.0 |

| Condition | Encoder | File MiB | Setup s | Submission s | Mean submission ms/frame | Close s | Verification s | Verified frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dashboard Full Export | h264_nvenc | 8.21 | 0.37 | 0.50 | 1.65 | 0.16 | 0.89 | 300 |
| WebM software VP8 | libvpx | 9.05 | 0.16 | 0.45 | 1.50 | 0.02 | 0.82 | 300 |
| AVI MJPEG | OpenCV MJPG | 39.83 | 0.07 | 6.03 | 20.10 | 0.00 | 1.72 | 300 |
| MP4 software H.264 | libx264 | 5.91 | 0.19 | 0.54 | 1.80 | 0.26 | 0.82 | 300 |
| MP4 NVENC H.264 | h264_nvenc | 8.21 | 0.38 | 0.44 | 1.45 | 0.15 | 0.92 | 300 |

Every measured matrix run completed 300 decoded, detected, tracked and processed
frames with 1,617 resolved observations, six confirmed/analyzed IDs and zero
abandoned or skipped frames. Output archives passed ZIP CRC checks. All 15 exports
decoded to 300 frames at 1280 × 720 and 30 FPS. Chrome loaded the three Full Export
MP4 files successfully. Performance Mode produced no retained images or video.
Visual Analysis retained source JPEGs, overlays and a final preview. Full Export
also retained masks and video. Browser cancellation processed 32 of 33 decoded
frames, abandoned one, and discarded the uploaded copy. A subsequent 50-frame
run completed with six confirmed IDs. The browser and its loopback server then
shut down. Actual NVENC output verified hardware support on this GPU/build at
the tested geometry. MP4 auto selected NVENC on each Full Export trial. Other
working implementations were FFmpeg libx264 and libvpx, and OpenCV/FFmpeg MJPG.

### Provided baseline versus final measurements

| Historical observation | Baseline FPS | Final comparable mode | Final median processing FPS |
| --- | ---: | --- | ---: |
| Dashboard with full export | 2.40 | Full Export, H.264 NVENC | 11.80 |
| Dashboard with export and retention disabled | 13.90 | Performance, preview disabled | 12.19 |
| Headless CUDA | 33.54 | Warm threaded CUDA, metadata only | 13.30 |
| Headless WebM export | 5.81 | Warm threaded CUDA, FFmpeg VP8 | 12.11 |
| OpenCV live | 14.87 | Warm CUDA, OpenCV live | 29.91 |
| Sequential benchmark | 26.88 | Warm CUDA sequential, metadata only | 11.52 |
| Threaded benchmark | 45.41 | Warm CUDA threaded, metadata only | 13.30 |

The historical measurements have partially specified settings and timing
boundaries. Headless CUDA and WebM historical runs used all 401 frames, whereas
the matrix uses 300. Full Export now uses a different codec and backend.
Preview demand, image retention, startup, instrumented timing and host load
can also differ. These comparisons show observed rates under their respective
conditions. The matched Phase 1 before-and-after WebM trials above remain the
direct evidence for a 5.24× processing and 5.09× end-to-end improvement with the
optimized encoder. Phase 2's matched runs also measured reduced render and JPEG
work. The Phase 5 CUDA threaded results span 13.10–47.02 FPS. In trials one and two,
mean CUDA detector service increased from 15.00 to 59.69 ms and mean decode service
from 6.04 to 14.97 ms with the same configuration. The cause of the runtime variation
remains open. The 1.15× ratio of the sequential and threaded medians is descriptive
of this matrix and subject to that variation. It also comes with higher frame
latency for the warmed threaded median. OpenCV live had deliberate display
backpressure and ran under faster observed inference conditions. Native display
presented all 300 frames each time. Export preview presentation FPS and 30 FPS
encoded playback describe separate rates.

Separate fresh-process CLI smoke runs processed all 401 frames. Headless CUDA
metadata-only reached 15.73 processing FPS and 10.01 end-to-end FPS (40.05 s).
Software VP8 export reached 14.31 processing FPS and 9.30 end-to-end FPS
(43.11 s), with 401 verified frames and an approximately 10.76 MiB output.
These are single cold CLI runs, outside the warmed matrix.
### Manual acceptance commands (PowerShell)

Run the following from the repository root in the existing Python 3.12 inference
environment. Use a trusted local FFmpeg executable with the desired encoders.
Keep the input and all generated outputs local. For the CUDA checks, ensure the
environment checker reports CUDA availability and retains the required PyTorch
and torchvision versions.

```powershell
$videoPath = 'data/video2.mp4'
$encoderExe = Read-Host 'Absolute path to the standalone FFmpeg executable'
$common = @($videoPath, '--device', 'cuda', '--max-frames', '300', '--output-width', '1280', '--output', 'outputs/acceptance-manual')
$noImages = @('--no-save-masks', '--no-save-crops', '--no-save-overlays', '--no-save-preview')
uv run --no-sync python scripts/check_environment.py --inference
uv run --no-sync python -m scripts.check_fashion --device auto --offline --revision 584abc1e1d260e23c0fc627c5217a09b2b461046
uv run --no-sync python -m scripts.benchmark $videoPath --device cuda --max-frames 300 --output-width 1280 --warmup-frames 60 --repeats 3 --sample-interval 2 --metadata-only --output outputs/acceptance-manual/benchmarks
uv run --no-sync python -m scripts.benchmark $videoPath --device cpu --max-frames 300 --output-width 1280 --warmup-frames 60 --repeats 3 --sample-interval 2 --metadata-only --output outputs/acceptance-manual/benchmarks
uv run --no-sync python -m scripts.analyze_video @common --headless --metadata-only
uv run --no-sync python -m scripts.analyze_video @common --live --metadata-only
uv run --no-sync python -m scripts.analyze_video @common --export --format webm --encoder software --ffmpeg-path $encoderExe @noImages
uv run --no-sync python -m scripts.analyze_video @common --export --format avi --encoder software @noImages
uv run --no-sync python -m scripts.analyze_video @common --export --format mp4 --encoder software --ffmpeg-path $encoderExe @noImages
# Run explicit NVENC only when the runtime probe succeeds on a supported system.
uv run --no-sync python -m scripts.analyze_video @common --export --format mp4 --encoder nvenc --ffmpeg-path $encoderExe @noImages
```

The paired benchmark independently warms each sequential and threaded trial.
CLI invocations use a new process and therefore include cold initialization.
To repeat warm encoder comparisons using the standard paired benchmark, retain
the same width, frame limit, model settings and disabled image retention:

```powershell
foreach ($format in @('webm', 'avi', 'mp4')) {
    uv run --no-sync python -m scripts.benchmark $videoPath --device cuda --max-frames 300 --output-width 1280 --warmup-frames 60 --repeats 3 --sample-interval 2 --export --format $format --encoder software --ffmpeg-path $encoderExe @noImages --output outputs/acceptance-manual/benchmarks
}
uv run --no-sync python -m scripts.benchmark $videoPath --device cuda --max-frames 300 --output-width 1280 --warmup-frames 60 --repeats 3 --sample-interval 2 --export --format mp4 --encoder nvenc --ffmpeg-path $encoderExe @noImages --output outputs/acceptance-manual/benchmarks
```

For fresh-clone dashboard acceptance, create a local YAML copy of the pipeline
configuration with the same encoder executable and start the dashboard:

```powershell
New-Item -ItemType Directory -Force outputs/acceptance-manual | Out-Null
uv run --no-sync python -c 'import sys,yaml; from pathlib import Path; config=yaml.safe_load(Path("configs/pipeline.yaml").read_text()); config["storage"]["ffmpeg_path"]=sys.argv[1]; Path("outputs/acceptance-manual/pipeline.yaml").write_text(yaml.safe_dump(config),encoding="utf-8")' $encoderExe
uv run --no-sync python -m scripts.dashboard --config outputs/acceptance-manual/pipeline.yaml --port 8766 --output outputs/acceptance-manual/dashboard
```

Open `http://127.0.0.1:8766`. Select the authorized clip, CUDA, width 1280
and a frame limit of 300. For a cold-start observation, run Performance Mode
first. Then perform three rounds of Performance, Visual Analysis and Full Export
Mode, reversing the order in round two. Inspect the terminal metrics; download
the reports and check the Full Export MP4 playback. Verify that Performance
Mode creates no image or video artifacts, Visual Analysis shows demand-driven
previews and appropriate crops, and Full Export includes the verified video.
Cancel an additional run, check its partial results, then restart a session.
Shut down the server using Ctrl+C after any active native operation completes.

```powershell
$env:RUN_PRETRAINED_INTEGRATION = '1'
$env:YOLO_WEIGHTS_PATH = (Resolve-Path weights/yolov8n.pt).Path
$env:REID_WEIGHTS_PATH = (Resolve-Path weights/osnet_x1_0_msmt17.pth).Path
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:TEST_FFMPEG_PATH = $encoderExe
# Set this variable only for an encoder executable with working NVIDIA NVENC.
$env:TEST_NVENC_FFMPEG_PATH = $encoderExe
uv run --no-sync pytest -q -rs
uv run --no-sync pytest -q -o 'addopts=' tests/integration
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
```

Use a separate PowerShell session to test the lightweight environment without the
opt-in inference environment variables. If the environment has already been
created with the documented locked lightweight setup:

```powershell
$env:UV_PROJECT_ENVIRONMENT = '.venv-ci'
uv run --no-sync pytest -q -rs
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
Remove-Item Env:UV_PROJECT_ENVIRONMENT
```

### Release handoff

| Check | Local result |
| --- | --- |
| Full inference pytest suite, with pretrained and optional encoder tests enabled | 612 passed in 111.63 s. |
| Integration suite | 59 passed in 81.90 s. |
| Focused pretrained suite | Four passed in 72.64 s, including CPU and CUDA. |
| Lightweight pytest suite | 562 passed with eight expected skips in 29.29 s. |
| Ruff lint and format | Passed in both environments. |
| Dashboard | Three repeated runs of each preset, verified playback readiness, cancellation/restart and loopback shutdown. |
| CLI smoke | Full-file headless and WebM, 30-frame CPU and OpenCV live, explicit NVENC and libx264 MP4, ByteTrack-only, legacy MJPEG AVI and an eligible paired benchmark. All session archives passed CRC checks. |
| Environment | Guarded lock and sync checks passed. Existing inference and lightweight environments were used. |

The focused checks include cases already counted in the full inference suite.
Both full suites passed the 100% measured shared-core coverage gate. Warnings
included optional OSNet Cython acceleration and the cached SegFormer processor's
legacy `reduce_labels` argument. OpenCV VP8 tag warnings appeared in integration
tests that use the compatibility writer. Playback and integrity checks passed.
Hosted CI and hardware outside the local test machine remain unverified.
Setup and model-download commands were checked against the local tooling and
the guarded sync configuration. The offline SegFormer diagnostic ran against
the pinned cached weights. Installation and network downloads were unnecessary.

| Local checkpoint | Commit |
| --- | --- |
| Completed human analytics upgrade | `aca8224` |
| Video encoding optimization | `83955c4` |
| Dashboard preview and inference runtime | `a81f0a6` |
| Presets and visualization controls | `83bc6b3` |
| Decoder and model-output validation | `5a3cb13` |
| Final acceptance and usage | `docs(release): record final acceptance and usage` |

Branch `feature/human-analytics-v2` is locally prepared for a feature PR targeting
`develop`, subject to project review and required CI. No release was created.
Raw trial reports, the local automation, screenshots and demo outputs remain in
ignored `outputs/phase5-acceptance/`. Authorization is required before publishing
footage or artifacts. Remaining issues are runtime variability, false positives
on reflections, identity fragmentation under occlusion, labeled model accuracy,
and long-duration resource qualification. Optional periodic clothing refresh
remains deferred. The measured export workload can fall below real-time speed.
