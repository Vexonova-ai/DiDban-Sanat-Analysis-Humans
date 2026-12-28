"""Bounded pending observations and once-per-session confirmation."""

import math
from dataclasses import dataclass, replace
from numbers import Integral

from src.buffer.quality_selector import QualitySelector
from src.core.interfaces import IPersonBuffer
from src.core.schemas import ConfirmedPerson, TrackedPerson


@dataclass
class _PendingPerson:
    """Distinct-frame count and the highest-scoring independently owned observation."""

    count: int
    last_frame: int
    last_time: float
    best: TrackedPerson
    best_score: float


class PersonBuffer(IPersonBuffer):
    """Confirm after distinct valid observations, which need not be consecutive.

    Only the best crop is retained; ties keep the earliest valid observation.
    TTL applies only to incomplete observations. Sent identities remain recorded
    until reset, so expiration cannot cause duplicate confirmations. Limits are
    provisional configuration, not measured tracking-quality guarantees.
    """

    def __init__(
        self,
        selector: QualitySelector | None = None,
        required: int = 15,
        *,
        ttl_seconds: float = 30.0,
        max_pending: int = 256,
    ) -> None:
        for name, value in (("required", required), ("max_pending", max_pending)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be finite and positive")
        self.selector = selector if selector is not None else QualitySelector()
        self.required, self.ttl_seconds, self.max_pending = required, ttl_seconds, max_pending
        self.reset()

    def reset(self) -> None:
        """Start a new video, discarding crops and all confirmation history."""
        self._pending: dict[int, _PendingPerson] = {}
        self._sent: set[int] = set()
        self._latest_time = -1.0
        self._latest_frame = -1

    def expire(self, timestamp: float) -> None:
        """Advance video time even on empty frames; reject backwards timestamps."""
        if not math.isfinite(timestamp) or timestamp < 0 or timestamp < self._latest_time:
            raise ValueError("timestamp must be finite, nonnegative and ordered")
        if timestamp == self._latest_time:
            return
        self._latest_time = timestamp
        for pid in [
            pid
            for pid, pending in self._pending.items()
            if timestamp - pending.last_time > self.ttl_seconds
        ]:
            del self._pending[pid]

    def update(self, person: TrackedPerson) -> ConfirmedPerson | None:
        """Copy valid crops and preserve the selected observation's complete metadata."""
        for name in ("person_id", "track_id", "frame_id"):
            value = getattr(person, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if person.frame_id < self._latest_frame:
            raise ValueError("frame_id must be ordered; reset before a new video")
        self.expire(person.timestamp)
        self._latest_frame = person.frame_id
        pid = person.person_id
        pending = self._pending.get(pid)
        if pid in self._sent or (pending is not None and pending.last_frame == person.frame_id):
            return None
        score = self.selector.score(person)
        if score is None:
            return None
        if pending is None:
            if len(self._pending) >= self.max_pending:
                oldest = min(self._pending, key=lambda key: self._pending[key].last_time)
                del self._pending[oldest]
            pending = _PendingPerson(
                1,
                person.frame_id,
                person.timestamp,
                replace(person, crop=person.crop.copy()),
                score,
            )
            self._pending[pid] = pending
        else:
            pending.count += 1
            pending.last_frame = person.frame_id
            pending.last_time = person.timestamp
            if score > pending.best_score:
                pending.best = replace(person, crop=person.crop.copy())
                pending.best_score = score
        if pending.count < self.required:
            return None
        best = pending.best
        result = ConfirmedPerson(
            pid, best.frame_id, best.timestamp, self.required, best.bbox, best.crop
        )
        self._sent.add(pid)
        del self._pending[pid]
        return result
