import numpy as np
import pytest

from src.tracking.identity_manager import IdentityConfig, IdentityManager

DIM = 16


def unit(*values: float) -> np.ndarray:
    """Unit vector in DIM dimensions from its first coordinates."""
    v = np.zeros(DIM, dtype=np.float32)
    v[: len(values)] = values
    return v / np.linalg.norm(v)


def person(i: int) -> np.ndarray:
    """A 'person' = one basis direction. Different persons have cosine similarity 0."""
    v = np.zeros(DIM, dtype=np.float32)
    v[i] = 1.0
    return v


def noisy(v: np.ndarray, seed: int = 0, scale: float = 0.05) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = v + rng.normal(0, scale, size=v.shape).astype(np.float32)
    return (out / np.linalg.norm(out)).astype(np.float32)


@pytest.fixture
def manager() -> IdentityManager:
    return IdentityManager(IdentityConfig(max_gap_frames=10))


# ---------------------------------------------------------------- basic behaviour


def test_track_keeps_the_same_person_id(manager):
    first = manager.resolve(1, person(0), 0)
    for frame in range(1, 20):
        assert manager.resolve(1, noisy(person(0), frame), frame) == first
    # also without an embedding
    assert manager.resolve(1, None, 20) == first


def test_different_tracks_get_different_ids(manager):
    ids = {manager.resolve(t, person(t), 0) for t in range(5)}
    assert len(ids) == 5


def test_person_ids_start_at_zero_and_increase(manager):
    assert manager.resolve(7, person(0), 0) == 0
    assert manager.resolve(9, person(1), 0) == 1


def test_two_active_tracks_never_share_an_id_even_with_identical_embeddings(manager):
    a = manager.resolve(1, person(0), 0)
    b = manager.resolve(2, person(0), 0)
    assert a != b
    for frame in range(1, 10):
        assert manager.resolve(1, None, frame) == a
        assert manager.resolve(2, None, frame) == b


# ---------------------------------------------------------------- re-identification


def test_new_track_gets_the_id_of_the_right_lost_person(manager):
    x = manager.resolve(1, person(0), 0)  # person X
    y = manager.resolve(2, person(1), 0)  # person Y
    for frame in range(1, 6):  # X and Y are both visible
        manager.resolve(1, None, frame)
        manager.resolve(2, None, frame)
    for frame in range(6, 12):  # X disappears, Y stays
        assert manager.resolve(2, None, frame) == y

    # X comes back as a brand new track (new ByteTrack id)
    assert manager.resolve(3, noisy(person(0), 1), 12) == x
    # Y is still active, so a look-alike of Y must not take Y's id
    new_y = manager.resolve(4, noisy(person(1), 2), 12)
    assert new_y != y and new_y != x
    assert manager.resolve(2, None, 12) == y


def test_taken_over_id_is_removed_from_the_old_track(manager):
    x = manager.resolve(1, person(0), 0)
    assert manager.resolve(2, person(0), 5) == x  # track 2 takes over X
    # the old track 1 shows up again: it must not share X's id with track 2
    old = manager.resolve(1, person(0), 6)
    assert old != x
    assert manager.resolve(2, None, 6) == x


def test_below_threshold_gets_a_new_id(manager):
    x = manager.resolve(1, person(0), 0)
    # cosine similarity ~0.6 < 0.75
    other = manager.resolve(2, unit(0.6, 0.8), 5)
    assert other != x


def test_ambiguous_match_gets_a_new_id(manager):
    a = manager.resolve(1, person(0), 0)
    b = manager.resolve(2, unit(1.0, 0.1), 0)  # very similar to person 0
    assert a != b
    # both are lost; the new track is almost equally close to both -> ambiguous
    new = manager.resolve(3, person(0), 6)
    assert new not in (a, b)


def test_clear_best_match_is_accepted_even_with_a_second_candidate(manager):
    a = manager.resolve(1, person(0), 0)
    manager.resolve(2, person(1), 0)
    assert manager.resolve(3, noisy(person(0), 3), 6) == a


def test_new_track_is_not_matched_to_a_recently_seen_track_in_either_call_order():
    for new_first in (True, False):
        manager = IdentityManager(IdentityConfig(max_gap_frames=10))
        a = manager.resolve(1, person(0), 10)
        if new_first:
            b = manager.resolve(2, person(0), 11)
            a_now = manager.resolve(1, None, 11)
        else:
            a_now = manager.resolve(1, None, 11)
            b = manager.resolve(2, person(0), 11)
        assert a_now == a
        assert b != a


def test_two_new_tracks_cannot_take_the_same_lost_person(manager):
    x = manager.resolve(1, person(0), 0)
    b = manager.resolve(2, person(0), 6)
    c = manager.resolve(3, person(0), 6)
    assert b == x
    assert c != x and c != b


@pytest.mark.parametrize(
    ("gap", "reused"),
    [(1, False), (2, True), (10, True), (11, False)],
)
def test_time_limits(gap, reused):
    manager = IdentityManager(IdentityConfig(min_gap_frames=2, max_gap_frames=10))
    x = manager.resolve(1, person(0), 0)
    new = manager.resolve(2, person(0), gap)
    assert (new == x) is reused


def test_forgotten_track_needs_an_embedding_again(manager):
    old = manager.resolve(1, person(0), 0)
    assert not manager.needs_embedding(1, 10)
    assert manager.needs_embedding(1, 11)
    with pytest.raises(ValueError):
        manager.resolve(1, None, 11)
    # with an embedding it is simply a new person (the old one was forgotten)
    assert manager.resolve(1, person(0), 11) != old


def test_needs_embedding(manager):
    assert manager.needs_embedding(1, 0)
    manager.resolve(1, person(0), 0)
    assert not manager.needs_embedding(1, 1)
    assert manager.needs_embedding(2, 1)


def test_is_known(manager):
    assert not manager.is_known(1, 0)
    manager.resolve(1, person(0), 0)
    assert manager.is_known(1, 5)
    assert not manager.is_known(1, 11)  # forgotten after max_gap_frames=10


# ---------------------------------------------------------------- reset / ordering


def test_reset_forgets_everything(manager):
    manager.resolve(1, person(0), 50)
    manager.resolve(2, person(1), 50)
    manager.reset()
    assert manager.needs_embedding(1, 0)
    assert manager.resolve(1, person(1), 0) == 0  # ids start again, frames may restart
    assert manager.resolve(2, person(0), 0) == 1


def test_frame_id_going_backwards_is_rejected(manager):
    manager.resolve(1, person(0), 5)
    with pytest.raises(ValueError, match="reset"):
        manager.resolve(1, None, 4)
    assert manager.resolve(1, None, 5) == 0  # same frame is fine


# ---------------------------------------------------------------- invalid input


def bad_embeddings():
    nan = person(0).copy()
    nan[3] = np.nan
    inf = person(0).copy()
    inf[3] = np.inf
    return [
        pytest.param(nan, id="nan"),
        pytest.param(inf, id="inf"),
        pytest.param(np.zeros(DIM, dtype=np.float32), id="zeros"),
        pytest.param(np.zeros((1, DIM), dtype=np.float32), id="2d"),
        pytest.param(np.zeros(0, dtype=np.float32), id="empty"),
        pytest.param(np.ones(DIM, dtype=np.int64), id="int-dtype"),
        pytest.param([1.0] * DIM, id="list"),
        pytest.param(np.ones(DIM + 1, dtype=np.float32), id="wrong-size"),
    ]


@pytest.mark.parametrize("embedding", bad_embeddings())
def test_bad_embedding_is_rejected_and_state_is_unchanged(manager, embedding):
    manager.resolve(1, person(0), 0)  # fixes the embedding size
    with pytest.raises(ValueError):
        manager.resolve(2, embedding, 1)
    assert manager.needs_embedding(2, 1)  # track 2 was not registered
    assert manager.resolve(3, person(1), 1) == 1  # no person id was burned
    with pytest.raises(ValueError):  # a known track must not accept it either
        manager.resolve(1, embedding, 1)


def test_new_track_without_embedding_is_rejected(manager):
    with pytest.raises(ValueError):
        manager.resolve(1, None, 0)
    assert manager.needs_embedding(1, 0)


@pytest.mark.parametrize("track_id", [True, 1.5, "1", None])
def test_bad_track_id(manager, track_id):
    with pytest.raises(ValueError):
        manager.resolve(track_id, person(0), 0)


@pytest.mark.parametrize("frame_id", [True, 0.5, "0", None, -1])
def test_bad_frame_id(manager, frame_id):
    with pytest.raises(ValueError):
        manager.resolve(1, person(0), frame_id)


def test_numpy_integers_are_accepted(manager):
    assert manager.resolve(np.int64(1), person(0), np.int32(0)) == 0


def test_input_embedding_is_not_modified_or_kept_by_reference(manager):
    emb = noisy(person(0))
    before = emb.copy()
    x = manager.resolve(1, emb, 0)
    np.testing.assert_array_equal(emb, before)
    emb[:] = person(1)  # caller reuses its buffer
    assert manager.resolve(2, noisy(person(0), 4), 6) == x


# ---------------------------------------------------------------- config


@pytest.mark.parametrize(
    "kwargs",
    [
        {"match_threshold": -0.1},
        {"match_threshold": 1.1},
        {"match_threshold": float("nan")},
        {"match_threshold": True},
        {"ambiguity_margin": 2.0},
        {"gallery_size": 0},
        {"gallery_size": 2.5},
        {"gallery_update_interval": 0},
        {"min_gap_frames": 1},
        {"min_gap_frames": 2.5},
        {"max_gap_frames": 1},
        {"max_gap_frames": None},
    ],
)
def test_invalid_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        IdentityManager(IdentityConfig(**kwargs))


def test_reset_with_invalid_config_keeps_the_old_memory():
    config = IdentityConfig()
    manager = IdentityManager(config)
    x = manager.resolve(1, person(0), 0)
    config.match_threshold = 5.0  # someone edited the config object directly
    with pytest.raises(ValueError):
        manager.reset()
    assert manager.resolve(1, None, 1) == x


# ---------------------------------------------------------------- gallery


def gallery_manager(**overrides) -> IdentityManager:
    values = {"max_gap_frames": 200, "gallery_update_interval": 15, "gallery_size": 10}
    values.update(overrides)
    return IdentityManager(IdentityConfig(**values))


def test_known_track_asks_for_a_fresh_embedding_after_the_update_interval():
    manager = gallery_manager()
    manager.resolve(1, person(0), 0)
    assert not manager.needs_embedding(1, 14)
    assert manager.needs_embedding(1, 15)
    manager.resolve(1, person(0), 15)  # gallery refreshed
    assert not manager.needs_embedding(1, 16)
    assert manager.needs_embedding(1, 30)


def test_resolve_without_embedding_does_not_refresh_the_gallery():
    manager = gallery_manager()
    manager.resolve(1, person(0), 0)
    manager.resolve(1, None, 20)
    assert manager.needs_embedding(1, 21)


def test_other_view_added_later_makes_the_person_recognizable_from_that_view():
    front, side = person(0), person(1)  # two views of the same person look unrelated

    with_update = gallery_manager()
    x = with_update.resolve(1, front, 0)
    with_update.resolve(1, side, 20)  # the pipeline added the side view
    assert with_update.resolve(2, noisy(side, 1), 60) == x

    without_update = gallery_manager()
    x = without_update.resolve(1, front, 0)
    assert without_update.resolve(2, noisy(side, 1), 60) != x  # the old design: only 1 view


def test_old_views_stay_available_after_a_takeover():
    manager = gallery_manager()
    x = manager.resolve(1, person(0), 0)
    manager.resolve(1, person(1), 20)  # views 0 and 1 of X
    assert manager.resolve(2, person(0), 60) == x  # track 2 takes X over, with view 0
    # track 2 is lost; X is recognized by view 1 as well, which only the gallery knows
    assert manager.resolve(3, noisy(person(1), 5), 120) == x


def test_gallery_size_limit_drops_the_oldest_embeddings():
    manager = gallery_manager(gallery_size=2)
    x = manager.resolve(1, person(0), 0)
    manager.resolve(1, person(1), 20)
    manager.resolve(1, person(2), 40)  # view 0 is dropped now
    assert manager.resolve(2, person(0), 100) != x
    manager2 = gallery_manager(gallery_size=2)
    x = manager2.resolve(1, person(0), 0)
    manager2.resolve(1, person(1), 20)
    manager2.resolve(1, person(2), 40)
    assert manager2.resolve(2, person(2), 100) == x


# ---------------------------------------------------------------- decision report


def test_last_decision_is_none_before_any_call_and_after_reset(manager):
    assert manager.last_decision is None
    manager.resolve(1, person(0), 0)
    manager.reset()
    assert manager.last_decision is None


def test_last_decision_reasons(manager):
    manager.resolve(1, person(0), 0)
    assert manager.last_decision.reason == "new_no_candidates"
    assert manager.last_decision.best_similarity is None

    manager.resolve(1, None, 1)
    assert manager.last_decision.reason == "continuing"
    assert manager.last_decision.person_id == 0

    # best similarity 0.6 < 0.75
    manager.resolve(2, unit(0.6, 0.8), 6)
    d = manager.last_decision
    assert d.reason == "new_below_threshold"
    assert d.best_similarity == pytest.approx(0.6, abs=1e-6)
    assert d.best_person_id == 0 and d.best_gap_frames == 5 and d.person_id == 1

    # a look-alike of the person seen one frame ago: the best match is active
    manager.resolve(3, unit(0.6, 0.8), 7)
    assert manager.last_decision.reason == "new_best_is_active"
    assert manager.last_decision.best_person_id == 1
    assert manager.last_decision.best_gap_frames == 1


def test_last_decision_matched_and_ambiguous():
    manager = IdentityManager(IdentityConfig(max_gap_frames=50))
    manager.resolve(1, person(0), 0)
    manager.resolve(2, person(1), 0)
    manager.resolve(3, person(0), 10)
    d = manager.last_decision
    assert d.reason == "matched" and d.person_id == 0
    assert d.best_similarity == pytest.approx(1.0, abs=1e-6)
    assert d.runner_up_similarity == pytest.approx(0.0, abs=1e-6)

    manager = IdentityManager(IdentityConfig(max_gap_frames=50))
    manager.resolve(1, person(0), 0)
    manager.resolve(2, unit(1.0, 0.1), 0)
    manager.resolve(3, person(0), 10)
    assert manager.last_decision.reason == "new_ambiguous"
