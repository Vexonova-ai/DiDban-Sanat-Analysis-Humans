# Detection module

Use VideoReader as a context manager, pass its FrameData objects through
DetectionStage(PersonDetector(local_checkpoint), FramePreprocessor()), and retain
empty packets for tracking. The reader defaults to constant-rate timestamps.
For VFR set variable_frame_rate=True; non-increasing backend timestamps are rejected.
OpenCV cannot reliably distinguish EOF from all decoder failures; failed reads end
the stream. No frame-rate guessing or manual resizing is performed.

PersonDetector requires an existing authorized checkpoint and loads it once. It never
automatically downloads weights. Inject a model for isolated tests. YOLO receives
person class 0, configured confidence and image size, and a copy of the input image.
Floating boxes are rounded outward and clipped before independent crops are produced.

Run `uv run --no-sync pytest -o addopts= tests/unit/detection -v`. CI installs the lightweight
vision-tests group for codec tests; it does not install torch or run neural inference.
The synthetic three-frame video verifies decoding and ordering, not detection accuracy.
Phase 7 verified real YOLO inference on generated sample videos; labeled moving-person accuracy remains unverified. No tracking,
buffering, worker orchestration or application entry point is supplied by this module.
