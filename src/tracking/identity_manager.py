import math
from collections import deque
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np


@dataclass
class IdentityConfig:
    """
    Settings of the IdentityManager.

    All "frames" values are measured in the same units as the `frame_id` values that are
    passed to ``resolve()``. If the pipeline skips frames, scale them accordingly
    (for example 10 seconds at 30 FPS = 300 frames).

    Args:
        match_threshold: Minimum cosine similarity between a new track and a lost person to
            reuse that person's id. Higher = safer (more new ids, fewer wrong merges).
        ambiguity_margin: The best candidate must beat the second best by at least this much,
            otherwise the match is ambiguous and a NEW id is created. 0 disables the check.
        min_gap_frames: A person whose track was seen less than this many frames ago is
            treated as still active and can never be taken over. It must be >= 2, because
            a track seen in the previous frame has not been resolved yet in the current frame
            when the order of ``resolve()`` calls inside one frame is arbitrary.
        max_gap_frames: A lost person is only remembered, and can only be matched, for this
            many frames. After that the person is forgotten.
        gallery_size: How many recent embeddings are kept per person. The similarity between
            a new track and a person is the BEST similarity to any of them, so different
            views of the same person (front, side, back) can all be recognized.
        gallery_update_interval: While a track is known, ``needs_embedding()`` becomes True
            again after this many frames, so the pipeline can add a fresh embedding to the
            gallery. Without this the gallery would hold only the first view of a person.

    The defaults are practical starting values for the MVP, not tuned on data. Cosine
    similarity values depend strongly on the ReID weights, so ``match_threshold`` and
    ``ambiguity_margin`` must be calibrated on the team's controlled test videos
    (``manager.last_decision`` shows the similarity values behind every decision).
    """

    match_threshold: float = 0.75
    ambiguity_margin: float = 0.05
    min_gap_frames: int = 2
    max_gap_frames: int = 300
    gallery_size: int = 10
    gallery_update_interval: int = 15


def _validate(config: IdentityConfig) -> None:
    """Check config values; raise ValueError for the first bad one."""
    for name in ("match_threshold", "ambiguity_margin"):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number, got {value!r}")

    for name in ("min_gap_frames", "max_gap_frames", "gallery_size", "gallery_update_interval"):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"{name} must be an integer, got {value!r}")

    if not 0.0 <= config.match_threshold <= 1.0:
        raise ValueError(f"match_threshold must be between 0 and 1, got {config.match_threshold}")
    if not 0.0 <= config.ambiguity_margin <= 1.0:
        raise ValueError(f"ambiguity_margin must be between 0 and 1, got {config.ambiguity_margin}")
    if config.min_gap_frames < 2:
        raise ValueError("min_gap_frames must be >= 2")
    if config.max_gap_frames < config.min_gap_frames:
        raise ValueError("max_gap_frames must be >= min_gap_frames")
    if config.gallery_size < 1:
        raise ValueError("gallery_size must be >= 1")
    if config.gallery_update_interval < 1:
        raise ValueError("gallery_update_interval must be >= 1")


def _as_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class IdentityDecision:
    """Why ``resolve()`` returned what it returned (for debugging and threshold tuning).

    Attributes:
        person_id: The id that was returned.
        reason: One of
            "continuing"           - the track was already known, nothing was decided.
            "matched"              - a new track took over a lost person.
            "new_no_candidates"    - nobody is remembered yet, so a new id was created.
            "new_below_threshold"  - the best similarity was under `match_threshold`.
            "new_best_is_active"   - the best match is a person who was seen too recently
                                     (or is visible right now), so it cannot be taken.
            "new_ambiguous"        - the second best was too close to the best.
        best_similarity: Cosine similarity to the most similar remembered person (or None).
        runner_up_similarity: Similarity to the second most similar person (or None).
        best_person_id: Who that most similar person is (or None).
        best_gap_frames: How many frames ago that person was last seen (or None).
    """

    person_id: int
    reason: str
    best_similarity: float | None = None
    runner_up_similarity: float | None = None
    best_person_id: int | None = None
    best_gap_frames: int | None = None


@dataclass
class _Person:
    """What the manager remembers about one person (one id)."""

    owner_track: int  # the track that currently carries this person id
    last_frame: int  # last frame in which the owner track was resolved
    last_embedding_frame: int  # last frame in which an embedding was added
    gallery: deque[np.ndarray]  # recent L2-normalized embeddings (newest last)

    def similarity(self, vector: np.ndarray) -> float:
        """Best cosine similarity between `vector` and any embedding of this person."""
        return float(np.max(np.stack(self.gallery) @ vector))


class IdentityManager:
    """
    Gives every track a ``person_id`` that is stable inside one video.

    Rules:
        * A track keeps the same person_id for as long as it exists.
        * A NEW track may take over the id of a person who disappeared recently, but only if
          that person is clearly the most similar one (cosine similarity above the threshold
          AND clearly better than the second best). Anything unclear gets a brand new id.
        * Two tracks that are active at the same time never share a person_id. When a new
          track takes over an id, the old track loses it (it would get a new id if it ever
          came back).

    The decision is made once, when the track is first seen, and never changes, so the
    downstream PersonBuffer can count observations per person_id safely.

    Every person keeps a small gallery of embeddings. The pipeline feeds it by passing an
    embedding whenever ``needs_embedding()`` is True (new track, or a known track whose
    gallery has not been refreshed for `gallery_update_interval` frames). Only pass
    embeddings of GOOD crops (fully visible person, not tiny, not cut by the image border):
    a bad embedding in the gallery hurts every later match.

    Typical use (the pipeline owns the loop)::

        manager = IdentityManager(IdentityConfig())
        # for every TrackedPerson of every frame:
        emb = None
        if manager.needs_embedding(t.track_id, t.frame_id) and crop_is_good(t):
            emb = reid.extract(t.crop)
        if emb is not None or manager.is_known(t.track_id, t.frame_id):
            person_id = manager.resolve(t.track_id, emb, t.frame_id)
        # at the start of the next video: manager.reset()

    Known limitation: two new tracks that appear in the same frame and look like the same
    lost person are handled in call order: the first one wins, the second gets a new id.
    """

    last_decision: IdentityDecision | None
    _track_to_person: dict[int, int]
    _persons: dict[int, _Person]
    _next_person_id: int
    _latest_frame: int
    _dim: int | None

    def __init__(self, config: IdentityConfig | None = None) -> None:
        """
        Args:
            config: Manager settings. If None, default values are used.

        Raises:
            ValueError: If a config value is invalid.
        """
        self._config = config or IdentityConfig()
        self.reset()

    def reset(self) -> None:
        """Forget everything (start of a new video). Person ids start again from 0.

        The config is validated again, using its CURRENT values. If they are invalid,
        ValueError is raised and the old memory stays in place.
        """
        _validate(self._config)
        self._track_to_person = {}
        self._persons = {}
        self._next_person_id = 0
        self._latest_frame = -1
        self._dim = None
        self.last_decision = None
        self._active_tracks: set[int] = set()
        self._active_frame = -1

    def begin_frame(self, frame_id: int, track_ids: list[int]) -> None:
        """Reserve every visible track before resolving any crop in a batch.

        This prevents a new track stealing an existing identity when the old
        owner returns after a gap later in the same frame's iteration order.
        Call on empty frames as well to expire the in-memory gallery.
        """
        frame_id = _as_int(frame_id, "frame_id")
        ids = [_as_int(tid, "track_id") for tid in track_ids]
        if frame_id < 0 or frame_id < self._latest_frame or any(tid < 0 for tid in ids):
            raise ValueError("Frame and track IDs must be nonnegative and ordered")
        if len(set(ids)) != len(ids):
            raise ValueError("A frame cannot contain duplicate track IDs")
        self._forget_stale(frame_id)
        self._latest_frame = frame_id
        self._active_frame, self._active_tracks = frame_id, set(ids)

    def is_known(self, track_id: int, frame_id: int) -> bool:
        """True if the track already has a person_id (and was not forgotten)."""
        track_id = _as_int(track_id, "track_id")
        frame_id = _as_int(frame_id, "frame_id")
        return self._is_known(track_id, frame_id)

    def needs_embedding(self, track_id: int, frame_id: int) -> bool:
        """True if the manager wants an embedding for this track in this frame.

        That is the case for a new (or forgotten) track, and for a known track whose gallery
        was last refreshed `gallery_update_interval` or more frames ago.
        """
        track_id = _as_int(track_id, "track_id")
        frame_id = _as_int(frame_id, "frame_id")
        if not self._is_known(track_id, frame_id):
            return True
        person = self._persons[self._track_to_person[track_id]]
        return frame_id - person.last_embedding_frame >= self._config.gallery_update_interval

    def resolve(self, track_id: int, embedding: np.ndarray | None, frame_id: int) -> int:
        """
        Return the person_id of a track in a frame.

        Args:
            track_id: ByteTrack id of the track.
            embedding: 1-D embedding of the track's crop (any non-zero scale). It may be None
                only for a track that is already known (``is_known()``). For a known track
                a given embedding is added to the person's gallery.
            frame_id: Frame number (from 0, never going backwards inside one video).

        Returns:
            The person_id (an int, unique inside the video). ``last_decision`` tells why.

        Raises:
            ValueError: If an argument is invalid (bad ids, frame_id going backwards, a
                non-finite / zero / wrongly sized embedding, a missing embedding for a new
                track). The manager state is not changed when this happens.
        """
        track_id = _as_int(track_id, "track_id")
        frame_id = _as_int(frame_id, "frame_id")
        if frame_id < 0:
            raise ValueError(f"frame_id must be >= 0, got {frame_id}")
        if frame_id < self._latest_frame:
            raise ValueError(
                f"frame_id went backwards ({frame_id} after {self._latest_frame}); "
                "call reset() at the start of every new video"
            )

        known = self._is_known(track_id, frame_id)
        if not known and embedding is None:
            raise ValueError(f"track {track_id} is new, so an embedding is required")
        vector = None if embedding is None else self._check_embedding(embedding)

        # Everything is validated; from here on the state may change.
        if frame_id > self._latest_frame:
            self._forget_stale(frame_id)
            known = self._is_known(track_id, frame_id)
        self._latest_frame = frame_id

        if known:
            return self._update_known(track_id, vector, frame_id)

        if vector is None:  # cannot happen: "not known" was checked above, kept as a safety net
            raise ValueError(f"track {track_id} is new, so an embedding is required")
        return self._assign_new(track_id, vector, frame_id)

    # ------------------------------------------------------------------ helpers

    def _is_known(self, track_id: int, frame_id: int) -> bool:
        person_id = self._track_to_person.get(track_id)
        if person_id is None:
            return False
        return frame_id - self._persons[person_id].last_frame <= self._config.max_gap_frames

    def _check_embedding(self, embedding: np.ndarray) -> np.ndarray:
        """Validate an embedding and return a normalized float64 copy of it."""
        if not isinstance(embedding, np.ndarray) or embedding.ndim != 1 or embedding.size == 0:
            raise ValueError("embedding must be a non-empty 1-D numpy array")
        if not np.issubdtype(embedding.dtype, np.floating):
            raise ValueError(f"embedding must be a float array, got dtype {embedding.dtype}")
        vector = embedding.astype(np.float64)  # a copy, so the caller's array is never touched
        if not np.all(np.isfinite(vector)):
            raise ValueError("embedding contains NaN or infinity")
        norm = float(np.linalg.norm(vector))
        if not math.isfinite(norm) or norm < 1e-12:
            raise ValueError("embedding is all zeros")
        if self._dim is not None and vector.size != self._dim:
            raise ValueError(f"embedding size {vector.size} differs from earlier size {self._dim}")
        return vector / norm

    def _forget_stale(self, frame_id: int) -> None:
        """Drop persons (and their track binding) that were lost for too long."""
        limit = self._config.max_gap_frames
        for person_id in [
            pid for pid, p in self._persons.items() if frame_id - p.last_frame > limit
        ]:
            person = self._persons.pop(person_id)
            self._track_to_person.pop(person.owner_track, None)

    def _update_known(self, track_id: int, vector: np.ndarray | None, frame_id: int) -> int:
        person_id = self._track_to_person[track_id]
        person = self._persons[person_id]
        person.last_frame = frame_id
        if vector is not None:
            person.gallery.append(vector)
            person.last_embedding_frame = frame_id
        self.last_decision = IdentityDecision(person_id, "continuing")
        return person_id

    def _assign_new(self, track_id: int, vector: np.ndarray, frame_id: int) -> int:
        self._dim = vector.size
        match, decision = self._find_match(vector, frame_id)

        if match is None:
            person_id = self._next_person_id
            self._next_person_id += 1
            gallery: deque[np.ndarray] = deque([vector], maxlen=self._config.gallery_size)
            self._persons[person_id] = _Person(track_id, frame_id, frame_id, gallery)
        else:
            # Take over the lost person; the previous owner track loses the binding so that
            # two tracks can never carry the same person_id. The old gallery is kept.
            person_id = match
            person = self._persons[person_id]
            self._track_to_person.pop(person.owner_track, None)
            person.owner_track = track_id
            person.last_frame = frame_id
            person.last_embedding_frame = frame_id
            person.gallery.append(vector)

        self._track_to_person[track_id] = person_id
        self.last_decision = IdentityDecision(
            person_id,
            decision.reason,
            decision.best_similarity,
            decision.runner_up_similarity,
            decision.best_person_id,
            decision.best_gap_frames,
        )
        return person_id

    def _find_match(self, vector: np.ndarray, frame_id: int) -> tuple[int | None, IdentityDecision]:
        """Person id to reuse for a new track (or None) and the numbers behind the choice."""
        c = self._config
        scored = sorted(
            ((p.similarity(vector), pid) for pid, p in self._persons.items()),
            key=lambda item: (-item[0], item[1]),
        )
        if not scored:
            return None, IdentityDecision(-1, "new_no_candidates")

        best_similarity, best_id = scored[0]
        runner_up = scored[1][0] if len(scored) > 1 else None
        gap = frame_id - self._persons[best_id].last_frame

        def decision(reason: str) -> IdentityDecision:
            return IdentityDecision(-1, reason, best_similarity, runner_up, best_id, gap)

        if best_similarity < c.match_threshold:
            return None, decision("new_below_threshold")
        # Active (or just seen) persons take part in the comparison but can never be taken.
        if gap < c.min_gap_frames or (
            self._active_frame == frame_id
            and self._persons[best_id].owner_track in self._active_tracks
        ):
            return None, decision("new_best_is_active")
        # Ambiguous: another known person looks almost as similar.
        if runner_up is not None and best_similarity - runner_up < c.ambiguity_margin:
            return None, decision("new_ambiguous")
        return best_id, decision("matched")
