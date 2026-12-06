from dataclasses import dataclass

import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

from src.core.interfaces import IPersonTracker
from src.core.schemas import DetectionPacket, TrackedPerson


@dataclass
class ByteTrackConfig:
    """
    Args:
        1. lost_track_buffer = 50: A value of 50 is sufficient to prevent a person from being lost in most situations, while remaining short enough to minimize the risk of assigning an existing ID to a different person.
        2. frame_rate = 30.0: A suitable value that matches the frame rate requirements of the project.
        3. track_activation_threshold = 0.55: This value avoids being overly restrictive when selecting bounding boxes, allowing the tracker to detect as many clearly identifiable people as possible.
        4. minimum_consecutive_frames = 5: This value ensures more reliable person tracking by requiring consecutive detections and helps reduce noise and false tracks.
        5. minimum_iou_threshold = 0.4: A threshold of 40% allows most reasonable matches with previously tracked bounding boxes while rejecting clearly incorrect associations.
        6. high_conf_det_threshold = 0.7: The default value provides satisfactory results for the project's tracking requirements.
    """

    lost_track_buffer: int = 50  # default = 30
    frame_rate: float = 30.0  # default = 30.0
    track_activation_threshold: float = 0.55  # default = 0.7
    minimum_consecutive_frames: int = 5  # default = 2
    minimum_iou_threshold: float = 0.4  # default = 0.1
    high_conf_det_threshold: float = 0.6  # default = 0.6


class PersonTracker(IPersonTracker):
    def __init__(self, config: ByteTrackConfig | None = None):

        # Configuring parameters and building the model
        self._config = config or ByteTrackConfig()
        self._tracker = self._build_tracker()

    def _build_tracker(self) -> ByteTrackTracker:
        c = self._config
        return ByteTrackTracker(
            lost_track_buffer=c.lost_track_buffer,
            frame_rate=c.frame_rate,
            track_activation_threshold=c.track_activation_threshold,
            minimum_consecutive_frames=c.minimum_consecutive_frames,
            minimum_iou_threshold=c.minimum_iou_threshold,
            high_conf_det_threshold=c.high_conf_det_threshold,
        )

    # Resets the tracker memory for new videos or situations.
    def reset(self):
        self._tracker = self._build_tracker()

    # Main function for tracking and result creation
    def update(self, packet: DetectionPacket) -> list[TrackedPerson]:
        """
        Update the tracker with a new detection packet.
        Args:
            packet (DetectionPacket): The detection packet containing detected people.
        Returns:
            list[TrackedPerson]: A list of tracked people after updating the tracker.
        """

        # Input Values
        frame_id = packet.frame.frame_id
        timestamp = packet.frame.timestamp
        image = packet.frame.image
        detections = packet.detections

        h, w = image.shape[:2]  # for bounding box (used below)
        output: list[TrackedPerson] = []

        if detections:
            bbox = np.array([det.bbox for det in detections], dtype=np.float32)
            conf = np.array([det.confidence for det in detections], dtype=np.float32)
            sv_detections = sv.Detections(xyxy=bbox, confidence=conf)

        else:
            sv_detections = sv.Detections.empty()

        sv_detections = self._tracker.update(detections=sv_detections)

        for sv_bbox, tid in zip(sv_detections.xyxy, sv_detections.tracker_id):
            if (tid is None) or (int(tid) < 0):
                continue  # Nothing has been identified yet

            x1, y1, x2, y2 = (int(b) for b in sv_bbox)

            # Preventing bad bounding box or unusual detection
            x1, y1 = max(x1, 0), max(y1, 0)
            x2, y2 = min(x2, w), min(y2, h)
            if (x1 >= x2) or (y1 >= y2):
                continue

            output.append(
                TrackedPerson(
                    frame_id=frame_id,
                    timestamp=timestamp,
                    track_id=int(tid),
                    person_id=int(tid),
                    bbox=(x1, y1, x2, y2),
                    crop=image[y1:y2, x1:x2].copy(),
                )
            )
            # Here, both `person_id` and `track_id` simply represent the IDs assigned to individuals by the ByteTrack algorithm.
            # Therefore, it is expected that `person_id`, just like `track_id`, may change multiple times.
            # However, `person_id` becomes meaningful during the **ReIDModel** and **IdentityManager** stages.

        return output





# uv run python -m src.tracking.person_tracker
