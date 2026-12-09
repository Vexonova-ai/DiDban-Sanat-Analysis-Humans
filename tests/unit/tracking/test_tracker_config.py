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
]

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
