# Implemented architecture

The [release candidate](FEATURE_RELEASE.md) adds a pull-based OpenCV capture process
for cameras and network streams at the input boundary. It hands off one frame at a
time to the existing ordered stages. Person Explorer reads saved manifests and the
dashboard's published gallery records through the loopback service.

The local dashboard implements ordered bounded worker queues.

```mermaid
flowchart TD
  A[Input Video] --> B[VideoReader]
  B --> C[FramePreprocessor]
  C --> D[YOLOv8 PersonDetector]
  D --> E[PersonCropper]
  E --> F[DetectionPacket]
  F --> Q1[Bounded Queue 1]
  Q1 --> G[ByteTrack]
  G --> H[OSNet ReID]
  H --> I[IdentityManager]
  I --> J[PersonBuffer: 15 valid observations]
  J --> K[QualitySelector]
  K --> L[ConfirmedPerson]
  I --> Q2[Bounded Queue 2: tracked frame and confirmations]
  L --> Q2
  Q2 --> M[SegFormer B2 Clothes when confirmed]
  M --> N[MaskExtractor]
  N --> O[AttributeExtractor]
  O --> P[FashionResult]
  P --> R[Storage and rendering]
  Q2 --> R
  R --> S[Session exports and preview]
```

Three application worker threads have these responsibilities:

1. Detection: video reading, frame preparation, detection and cropping.
2. Tracking: ByteTrack, OSNet, identity management, buffer and quality selection.
3. Fashion and Storage: segmentation, masks, attributes and persistence.

Two bounded queues each hold one waiting packet by default. Backpressure bounds packet
counts, not total bytes: frames and crops vary in size. Ordered processing and empty
detection packets preserve tracker progression. Library-internal threads are separate
from the three application workers.

Published arrays must not be mutated. Define ownership and copy boundaries. Workers
must propagate exceptions, unblock waiting peers, release resources and coordinate
end-of-stream and shutdown without deadlocks. The transport uses an end sentinel, timed queue operations and a shared stop event.
Worker errors reach the job manager; consumer errors stop producers. Both producers
are joined before tracker reset. Cancellation waits for current native inference.
The job thread owns fashion, storage and rendering; dedicated threads own detection
and tracking. Frames are never dropped to improve reported throughput.

## Implemented buffer policy

Count valid observations from distinct frames, require fifteen, and initially allow
non-consecutive observations. Select a suitable source crop while retaining its frame
and timestamp. Confirm each anonymous identity once per video session. Explicit reset
clears session state. Preserve a session confirmation record beyond temporary buffer
expiration to prevent duplicate confirmation. Configurable quality thresholds, expiration periods,
memory limits, duplicate-frame handling and reappearance behavior have regression
tests. The implemented buffer policy is described in tracking.md.

Use object-oriented adapters, SOLID responsibility boundaries and dependency inversion
through shared ABCs. Keep model inference, identity logic, persistence and orchestration
separate. Shared exceptions preserve FashionVisionError for specification compatibility.
