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
