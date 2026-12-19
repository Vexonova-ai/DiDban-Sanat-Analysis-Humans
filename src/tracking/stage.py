"""Compose tracking, anonymous session identity and confirmation for one packet."""

from dataclasses import replace
from typing import Protocol

import numpy as np

from src.buffer.person_buffer import PersonBuffer
from src.core.schemas import ConfirmedPerson, DetectionPacket, TrackedPerson
from src.tracking.identity_manager import IdentityManager
from src.tracking.person_tracker import PersonTracker


class AppearanceExtractor(Protocol):
    """Appearance embedding boundary for a pretrained extractor."""

    def extract(self, person_image: np.ndarray) -> np.ndarray:
        """Return an appearance vector."""
        ...


class TrackingStage:
    """Single-owner synchronous stage; worker lifecycle remains with integration."""

    def __init__(
        self,
        tracker: PersonTracker,
        reid: AppearanceExtractor | None,
        identities: IdentityManager,
        buffer: PersonBuffer,
    ) -> None:
        self.tracker, self.reid = tracker, reid
        self.identities, self.buffer = identities, buffer

    def reset(self) -> None:
        """Reset all session state together before processing another video."""
        self.tracker.reset()
        self.identities.reset()
        self.buffer.reset()

    def process(
        self,
        packet: DetectionPacket,
    ) -> tuple[list[TrackedPerson], list[ConfirmedPerson]]:
        """Return resolved observations and newly confirmed source crops.

        Poor unknown crops are withheld until an appearance vector is available.
        With ReID explicitly disabled, ByteTrack IDs are the session person IDs.
        Empty packets still advance tracker, gallery and buffer expiration.
        """
        tracks = self.tracker.update(packet)
        if self.reid is not None:
            self.identities.begin_frame(packet.frame.frame_id, [t.track_id for t in tracks])
        self.buffer.expire(packet.frame.timestamp)
        resolved, confirmed = [], []
        for track in tracks:
            if self.reid is None:
                person = replace(track, person_id=track.track_id)
            else:
                embedding = None
                if (
                    self.identities.needs_embedding(track.track_id, track.frame_id)
                    and self.buffer.selector.score(track) is not None
                ):
                    embedding = self.reid.extract(track.crop)
                if embedding is None and not self.identities.is_known(
                    track.track_id, track.frame_id
                ):
                    continue
                pid = self.identities.resolve(track.track_id, embedding, track.frame_id)
                person = replace(track, person_id=pid)
            resolved.append(person)
            result = self.buffer.update(person)
            if result is not None:
                confirmed.append(result)
        return resolved, confirmed
