"""Distinct observations, expiration, crop ownership and selection acceptance."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from src.buffer.person_buffer import PersonBuffer
from src.buffer.quality_selector import QualitySelector
from src.core.schemas import TrackedPerson
from src.tracking.identity_manager import IdentityManager


def observation(frame: int, pid: int = 0) -> TrackedPerson:
    image = np.random.default_rng(frame).integers(0, 256, (32, 16, 3), dtype=np.uint8)
    return TrackedPerson(frame, frame / 30, pid, pid, (10, 10, 26, 42), image)


def test_fifteenth_distinct_nonconsecutive_observation_confirms_once() -> None:
    buffer = PersonBuffer()
    for frame in range(0, 28, 2):
        assert buffer.update(observation(frame)) is None
        assert buffer.update(observation(frame)) is None
    result = buffer.update(observation(28))
    assert result is not None and result.confirmed_frames == 15
    assert result.frame_id in range(0, 29, 2)
    assert result.timestamp == result.frame_id / 30
    assert result.bbox == observation(result.frame_id).bbox
    np.testing.assert_array_equal(result.image, observation(result.frame_id).crop)
    assert buffer.update(observation(30)) is None
    buffer.expire(100)
    assert buffer.update(observation(3000)) is None
    assert not buffer._pending


def test_independent_people_and_reset() -> None:
    buffer = PersonBuffer(required=2)
    assert buffer.update(observation(0, 1)) is None
    assert buffer.update(observation(0, 2)) is None
    assert buffer.update(observation(1, 1)).person_id == 1
    assert buffer.update(observation(1, 2)).person_id == 2
    buffer.reset()
    assert buffer.update(observation(0, 1)) is None
    assert buffer.update(observation(1, 1)).person_id == 1


def test_expiration_on_empty_frames_discards_incomplete_history() -> None:
    buffer = PersonBuffer(required=2, ttl_seconds=1)
    buffer.update(observation(0))
    buffer.expire(2)
    assert not buffer._pending
    assert buffer.update(observation(60)) is None
    assert buffer.update(observation(61)) is not None


def test_pending_limit_and_crop_ownership() -> None:
    buffer = PersonBuffer(required=2, max_pending=1)
    source = observation(0)
    buffer.update(source)
    source.crop[:] = 0
    assert buffer._pending[0][0].crop.any()
    buffer.update(observation(1, 1))
    assert set(buffer._pending) == {1}
    assert buffer.update(observation(2, 0)) is None


def test_invalid_crops_never_count_and_order_is_checked() -> None:
    buffer = PersonBuffer(required=2)
    bad = replace(observation(0), crop=np.zeros((0, 0, 3), dtype=np.uint8))
    assert buffer.update(bad) is None
    assert buffer.update(observation(1)) is None
    with pytest.raises(ValueError, match="ordered"):
        buffer.update(observation(0))
    assert buffer.update(observation(2)) is not None


def test_quality_prefers_sharp_and_preserves_metadata() -> None:
    sharp = observation(0)
    blurred = replace(observation(1), crop=cv2.GaussianBlur(sharp.crop, (15, 15), 4))
    selector = QualitySelector()
    assert selector.score(sharp) > selector.score(blurred)
    assert selector.select([blurred, sharp]) is sharp
    border = replace(sharp, bbox=(0, 0, 16, 32))
    assert selector.score(border) < selector.score(sharp)
    with pytest.raises(ValueError):
        selector.select([])
    assert selector.score(replace(sharp, bbox=(10, 10, 30, 50))) is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"required": 0},
        {"required": True},
        {"max_pending": 0},
        {"ttl_seconds": float("nan")},
        {"ttl_seconds": -1},
    ],
)
def test_invalid_buffer_configuration(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        PersonBuffer(**kwargs)


def test_returning_owner_is_reserved_before_new_track_in_same_frame() -> None:
    manager = IdentityManager()
    vector = np.array([1.0, 0.0])
    old_id = manager.resolve(1, vector, 0)
    manager.begin_frame(10, [2, 1])
    assert manager.resolve(2, vector, 10) != old_id
    assert manager.resolve(1, None, 10) == old_id
    manager.begin_frame(400, [])
    assert not manager.is_known(1, 400)
