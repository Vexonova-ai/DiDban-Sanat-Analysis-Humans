"""Unit tests for ByteTrackConfig, update_config() and its validation."""

import pytest

from src.tracking.person_tracker import ByteTrackConfig, PersonTracker, update_config

DEFAULTS = {
    "lost_track_buffer": 60,
    "frame_rate": 30.0,
    "track_activation_threshold": 0.7,
    "minimum_consecutive_frames": 5,
    "minimum_iou_threshold": 0.4,
    "high_conf_det_threshold": 0.6,
}

INVALID_VALUES = [
    ("lost_track_buffer", 0),
    ("lost_track_buffer", -1),
    ("frame_rate", 0),
    ("frame_rate", -30.0),
    ("frame_rate", True),  # bool is not a real frame rate
    ("lost_track_buffer", 2.5),  # frame counts must be integers
    ("lost_track_buffer", 60.0),
    ("minimum_consecutive_frames", 3.0),
    ("minimum_iou_threshold", True),
    ("minimum_consecutive_frames", 0),
    ("track_activation_threshold", -0.1),
    ("track_activation_threshold", 1.1),
    ("minimum_iou_threshold", -0.1),
    ("minimum_iou_threshold", 1.1),
    ("high_conf_det_threshold", -0.1),
    ("high_conf_det_threshold", 1.1),
    ("lost_track_buffer", None),
    ("frame_rate", None),
    ("minimum_consecutive_frames", None),
    ("track_activation_threshold", None),
    ("minimum_iou_threshold", None),
    ("high_conf_det_threshold", None),
    ("frame_rate", "30"),  # text instead of a number
]

NON_FINITE = [float("nan"), float("inf"), float("-inf")]
ALL_NAMES = list(DEFAULTS)

BOUNDARY_VALUES = [
    ("lost_track_buffer", 1),
    ("minimum_consecutive_frames", 1),
    ("track_activation_threshold", 0.0),
    ("track_activation_threshold", 1.0),
    ("minimum_iou_threshold", 0.0),
    ("minimum_iou_threshold", 1.0),
    ("high_conf_det_threshold", 0.0),
    ("high_conf_det_threshold", 1.0),
]


def test_defaults_match_the_documented_values():
    cfg = ByteTrackConfig()
    for name, expected in DEFAULTS.items():
        assert getattr(cfg, name) == expected, name


def test_default_config_is_valid():
    update_config(ByteTrackConfig())  # no changes, only validation: must not raise


def test_update_config_changes_the_given_object_in_place():
    cfg = ByteTrackConfig()
    result = update_config(cfg, minimum_consecutive_frames=50, frame_rate=65)

    assert result is cfg  # same object, not a copy
    assert cfg.minimum_consecutive_frames == 50 and cfg.frame_rate == 65
    for name in (
        "lost_track_buffer",
        "track_activation_threshold",
        "minimum_iou_threshold",
        "high_conf_det_threshold",
    ):
        assert getattr(cfg, name) == DEFAULTS[name], f"{name} must not change"


def test_documented_usage_example_builds_a_tracker():
    cfg = ByteTrackConfig()
    update_config(cfg, minimum_consecutive_frames=50, frame_rate=65)
    PersonTracker(cfg)  # must not raise


@pytest.mark.parametrize("name, value", BOUNDARY_VALUES)
def test_boundary_values_are_accepted(name, value):
    cfg = update_config(ByteTrackConfig(), **{name: value})
    assert getattr(cfg, name) == value


@pytest.mark.parametrize("name, value", INVALID_VALUES)
def test_invalid_value_is_rejected(name, value):
    with pytest.raises(ValueError, match=name):
        update_config(ByteTrackConfig(), **{name: value})


@pytest.mark.parametrize("name, value", INVALID_VALUES)
def test_rejected_update_leaves_config_unchanged(name, value):
    cfg = ByteTrackConfig()
    with pytest.raises(ValueError):
        update_config(cfg, **{name: value})
    assert cfg == ByteTrackConfig()


def test_one_bad_value_cancels_the_whole_update():
    cfg = ByteTrackConfig()
    with pytest.raises(ValueError, match="minimum_iou_threshold"):
        update_config(
            cfg, frame_rate=65, minimum_iou_threshold=5
        )  # first value is fine, second is not
    assert cfg == ByteTrackConfig()  # frame_rate must NOT stay at 65


def test_unknown_parameter_name_is_rejected_and_valid_names_are_listed():
    with pytest.raises(AttributeError, match="not_a_param") as err:
        update_config(ByteTrackConfig(), not_a_param=1)
    for name in DEFAULTS:
        assert name in str(err.value)


def test_unknown_parameter_name_cancels_the_whole_update():
    cfg = ByteTrackConfig()
    with pytest.raises(AttributeError):
        update_config(cfg, frame_rate=65, not_a_param=1)
    assert cfg == ByteTrackConfig()


# --------------------------------------------------------------------------- #
# Non-finite numbers (NaN, infinity): `nan <= 0` is False, so a plain range
# check lets them through.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("value", NON_FINITE, ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("name", ALL_NAMES)
def test_non_finite_value_is_rejected_by_update_config(name, value):
    cfg = ByteTrackConfig()
    with pytest.raises(ValueError, match=name):
        update_config(cfg, **{name: value})
    assert cfg == ByteTrackConfig()  # nothing was changed


# --------------------------------------------------------------------------- #
# Validation must also run when the config does not go through update_config():
# ByteTrackConfig(...) and direct attribute changes skip it.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name, value", INVALID_VALUES)
def test_constructor_rejects_invalid_config(name, value):
    cfg = ByteTrackConfig(**{name: value})  # a dataclass does not validate by itself
    with pytest.raises(ValueError, match=name):
        PersonTracker(cfg)


@pytest.mark.parametrize("value", NON_FINITE, ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("name", ALL_NAMES)
def test_constructor_rejects_non_finite_config(name, value):
    cfg = ByteTrackConfig(**{name: value})
    with pytest.raises(ValueError, match=name):
        PersonTracker(cfg)


@pytest.mark.parametrize(
    "name, value", INVALID_VALUES + [(n, v) for n in ALL_NAMES for v in NON_FINITE]
)
def test_reset_rejects_a_config_that_was_broken_after_construction(name, value):
    cfg = ByteTrackConfig()
    tracker = PersonTracker(cfg)
    setattr(cfg, name, value)  # direct change: update_config() is bypassed
    with pytest.raises(ValueError, match=name):
        tracker.reset()


def test_failed_reset_keeps_the_old_tracker_working():
    cfg = ByteTrackConfig()
    tracker = PersonTracker(cfg)
    old_inner_tracker = tracker._tracker
    cfg.frame_rate = float("nan")

    with pytest.raises(ValueError):
        tracker.reset()
    assert tracker._tracker is old_inner_tracker  # not replaced by a half-built one

    cfg.frame_rate = 30.0  # the user fixes the config ...
    tracker.reset()  # ... and reset works again
    assert tracker._tracker is not old_inner_tracker


def test_default_config_builds_a_tracker():
    PersonTracker()
    PersonTracker(ByteTrackConfig())
