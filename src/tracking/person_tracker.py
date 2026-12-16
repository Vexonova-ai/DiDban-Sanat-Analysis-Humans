import math
from dataclasses import dataclass, fields, replace
from numbers import Integral, Real

import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

from src.core.interfaces import IPersonTracker
from src.core.schemas import DetectionPacket, TrackedPerson


@dataclass
class ByteTrackConfig:
    """
    Settings of the ByteTrack adapter (`trackers` library, version locked in uv.lock).

    How confidence is used (checked against the locked version by the unit tests):
        * confidence >= `high_conf_det_threshold`: "high" detection. It is matched
          to existing tracks first and may start a NEW track.
        * confidence <  `high_conf_det_threshold`: "low" detection. It is matched
          only to tracks that already exist (second stage), so it can keep an
          already-tracked person alive, but it can never start a track.
        * A new track needs confidence >= BOTH `track_activation_threshold` and
          `high_conf_det_threshold`; the stricter one wins. Keep
          `high_conf_det_threshold <= track_activation_threshold`, otherwise the
          activation value is silently overridden.


    Args:
        lost_track_buffer: Frames a lost track is remembered, counted at 30 FPS.
            Real frames = ceil(frame_rate / 30 * lost_track_buffer), so 60 means
            2 s of video at any frame rate. Long enough to bridge short occlusions,
            short enough to avoid giving an old ID to a different person.
        frame_rate: Frames per second of the video that is being processed.
            It only scales `lost_track_buffer` (timestamps are not passed to ByteTrack).
        track_activation_threshold: Minimum confidence to start a new track. 0.7 is
            the library default and, with `high_conf_det_threshold` = 0.6, it is
            the value that really decides whether a new person is accepted.
        minimum_consecutive_frames: Detections in a row before a track gets an ID
            (and is returned). Reduces noise and false positives.
        minimum_iou_threshold: Minimum IoU for matching a detection to an existing
            track; rejects clearly wrong associations.
        high_conf_det_threshold: Border between "high" and "low" detections (see above).


    How the values reach this class:
        ``PersonTracker`` does not read videos or project settings itself. The code
        that opens the video (pipeline / integration) reads the real FPS and the
        shared project settings and builds the config *before* creating the tracker::

            cfg = ByteTrackConfig()
            update_config(cfg, frame_rate=video_fps, **project_settings["tracker"])
            tracker = PersonTracker(cfg)

        The tracker copies the values when it is built. Changing `cfg` later has no
        effect until ``tracker.reset()`` (the start of the next video) is called.

    The defaults are practical starting values for the MVP, not tuned on data.
    """

    # NOTE: The selected values may not be optimal, and different values might be more
    # suitable in certain situations. However, in my opinion, they provide a good starting
    # point for testing the MVP version. Therefore, these values are currently based on
    # practical assumptions rather than empirical evidence.
    # Also a function is implemented below for changing its parameters.

    lost_track_buffer: int = 60  # library default = 30
    frame_rate: float = 30.0  # library default = 30.0
    track_activation_threshold: float = 0.7  # library default = 0.7
    minimum_consecutive_frames: int = 5  # library default = 2
    minimum_iou_threshold: float = 0.4  # library default = 0.1
    high_conf_det_threshold: float = 0.6  # library default = 0.6


def update_config(config: ByteTrackConfig, **kwargs: int | float) -> ByteTrackConfig:
    """
    Update values of a ByteTrackConfig instance in place.

    All-or-nothing: if any name is unknown or any value is invalid, an
    exception is raised and `config` keeps its old values.
    """
    valid_names = {f.name for f in fields(config)}

    for key in kwargs:
        if key not in valid_names:
            raise AttributeError(
                f"'{key}' is not a valid ByteTrackConfig parameter. "
                f"Valid parameters: {sorted(valid_names)}"
            )

    # Check the new values on a copy first, so a bad value can never leave
    # `config` half-updated.
    _validate(replace(config, **kwargs))

    for key, value in kwargs.items():
        setattr(config, key, value)
    return config


# Rejects bad values (None, text, bool, NaN, infinity, non-integer counts, out of range)
# before they reach ByteTrack.
def _validate(config: ByteTrackConfig) -> None:
    """Check config values; raise ValueError for the first bad one."""
    for f in fields(config):
        value = getattr(config, f.name)
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{f.name} must be a finite number, got {value!r}")

    for name in ("lost_track_buffer", "minimum_consecutive_frames"):
        value = getattr(config, name)
        if not isinstance(value, Integral):
            raise ValueError(f"{name} must be an integer, got {value!r}")

    if config.lost_track_buffer <= 0:
        raise ValueError("lost_track_buffer must be > 0")
    if config.frame_rate <= 0:
        raise ValueError("frame_rate must be > 0")
    if config.minimum_consecutive_frames < 1:
        raise ValueError("minimum_consecutive_frames must be >= 1")

    for name in ("track_activation_threshold", "minimum_iou_threshold", "high_conf_det_threshold"):
        value = getattr(config, name)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1, got {value}")


class PersonTracker(IPersonTracker):
    def __init__(self, config: ByteTrackConfig | None = None) -> None:
        """Initialize the tracker with the given configuration.
        Args:
            config: Tracker settings. If None, default values are used.
        """

        # Configuring parameters and building the model
        self._config = config or ByteTrackConfig()
        self._tracker = self._build_tracker()

    def _build_tracker(self) -> ByteTrackTracker:
        """Build a fresh ByteTrack from the current config values.

        Used by both ``__init__`` and ``reset()``, so the config is validated every
        time, even if someone changed its fields directly.

        Raises:
            ValueError: If a config value is invalid.
        """
        _validate(self._config)
        c = self._config
        return ByteTrackTracker(
            lost_track_buffer=c.lost_track_buffer,
            frame_rate=c.frame_rate,
            track_activation_threshold=c.track_activation_threshold,
            minimum_consecutive_frames=c.minimum_consecutive_frames,
            minimum_iou_threshold=c.minimum_iou_threshold,
            high_conf_det_threshold=c.high_conf_det_threshold,
        )

    def reset(self) -> None:
        """Reset the tracker memory (start of a new video).

        The tracker is rebuilt from the CURRENT values of the config object. If they are
        invalid, ValueError is raised and the old tracker (with its memory) stays in place.
        """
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
            # Preserve boundary values such as Python float 0.7; rounding to
            # float32 before the backend's scalar comparison can reject equality.
            conf = np.array([det.confidence for det in detections], dtype=np.float64)
            sv_detections = sv.Detections(xyxy=bbox, confidence=conf)

        else:
            sv_detections = sv.Detections.empty()

        sv_detections = self._tracker.update(detections=sv_detections)

        if sv_detections.tracker_id is None or sv_detections.tracker_id.size == 0:
            return output

        for sv_bbox, tid in zip(sv_detections.xyxy, sv_detections.tracker_id, strict=True):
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
            # `person_id` and `track_id` are both just the id that ByteTrack gave this person,
            # so `person_id` may change many times, exactly like `track_id`.
            # It becomes meaningful later, in the ReIDModel and IdentityManager stages.

        return output


# uv run python -m src.tracking.person_tracker
