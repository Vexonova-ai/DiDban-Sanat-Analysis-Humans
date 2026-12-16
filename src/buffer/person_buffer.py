"""Bounded pending observations and once-per-session confirmation."""

import math
from dataclasses import replace
from numbers import Integral

from src.buffer.quality_selector import QualitySelector
from src.core.interfaces import IPersonBuffer
from src.core.schemas import ConfirmedPerson, TrackedPerson


class PersonBuffer(IPersonBuffer):
    """Confirm after distinct valid observations, which need not be consecutive.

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
        self._pending: dict[int, dict[int, TrackedPerson]] = {}
        self._last_seen: dict[int, float] = {}
        self._sent: set[int] = set()
        self._latest_time = -1.0
        self._latest_frame = -1

    def expire(self, timestamp: float) -> None:
        """Advance video time even on empty frames; reject backwards timestamps."""
        if not math.isfinite(timestamp) or timestamp < 0 or timestamp < self._latest_time:
            raise ValueError("timestamp must be finite, nonnegative and ordered")
        self._latest_time = timestamp
        for pid in list(self._pending):
            if timestamp - self._last_seen[pid] > self.ttl_seconds:
                del self._pending[pid], self._last_seen[pid]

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
        if pid in self._sent or self.selector.score(person) is None:
            return None
        if pid not in self._pending:
            if len(self._pending) >= self.max_pending:
                oldest = min(self._last_seen, key=self._last_seen.get)
                del self._pending[oldest], self._last_seen[oldest]
            self._pending[pid] = {}
        items = self._pending[pid]
        if person.frame_id in items:
            return None
        items[person.frame_id] = replace(person, crop=person.crop.copy())
        self._last_seen[pid] = person.timestamp
        if len(items) < self.required:
            return None
        best = self.selector.select(list(items.values()))
        result = ConfirmedPerson(
            pid, best.frame_id, best.timestamp, self.required, best.bbox, best.crop.copy()
        )
        self._sent.add(pid)
        del self._pending[pid], self._last_seen[pid]
        return result
