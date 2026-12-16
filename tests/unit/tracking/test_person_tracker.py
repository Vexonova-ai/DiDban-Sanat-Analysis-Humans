"""Unit tests for PersonTracker (ByteTrack adapter).

Everything here is synthetic: no YOLO, no model weights, no video files.
"""

import numpy as np
import pytest
import supervision as sv

from src.core.interfaces import IPersonTracker
from src.core.schemas import Detection, DetectionPacket, FrameData
from src.tracking.person_tracker import ByteTrackConfig, PersonTracker, update_config

H, W = 480, 640
FPS = 30  # synthetic video rate: timestamp == frame_id / FPS

BOX = (50, 100, 150, 400)  # one standing person


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def make_packet(i, boxes, conf=0.9, fills=None):
    """Build the packet of frame `i`: one Detection per box on a black frame.

    `conf` is one number for all boxes, or one number per box.
    `fills[k]` (optional) paints box k with that gray value, so a test can
    tell afterwards which person a crop was cut from.
    """
    confs = list(conf) if isinstance(conf, (list, tuple)) else [conf] * len(boxes)
    img = np.zeros((H, W, 3), dtype=np.uint8)
    inside = [(max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)) for (x1, y1, x2, y2) in boxes]
    if fills is not None:
        for k, (x1, y1, x2, y2) in enumerate(inside):
            img[y1:y2, x1:x2] = fills[k]
    dets = [
        Detection(box, c, img[y1:y2, x1:x2].copy())
        for box, c, (x1, y1, x2, y2) in zip(boxes, confs, inside, strict=True)
    ]
    return DetectionPacket(FrameData(i, i / FPS, img), dets)


class VideoSession:
    """Feeds frames to ONE tracker and numbers them 0, 1, 2, ... by itself.

    A real video never repeats or rewinds frame_id / timestamp. The session
    remembers where it stopped, so a test cannot restart the numbering by
    accident: it only says how many frames to feed.
    """

    def __init__(self, tracker=None):
        self.tracker = tracker or PersonTracker()
        self.next_frame = 0

    def feed(self, n, boxes_fn, conf=0.9, fills=None):
        """Feed n frames; `boxes_fn(frame_id)` gives that frame's boxes.

        Returns the tracker output of every frame, in order.
        """
        outputs = []
        for _ in range(n):
            i = self.next_frame
            outputs.append(self.tracker.update(make_packet(i, boxes_fn(i), conf, fills)))
            self.next_frame += 1
        return outputs


def one_person(i):
    return [BOX]


def nobody(i):
    return []


def two_people(i):
    """Two people walking towards each other, never touching."""
    return [(50 + 2 * i, 100, 150 + 2 * i, 400), (400 - 2 * i, 100, 500 - 2 * i, 400)]


def crossing(i):
    """Two people of different size who walk through each other."""
    return [(50 + 6 * i, 150, 150 + 6 * i, 400), (480 - 6 * i, 60, 620 - 6 * i, 420)]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


def match_objects(people, truth_boxes, min_iou=0.5):
    """Link every tracked person to the synthetic object it overlaps most.

    Returns {object_index: TrackedPerson}. Fails if a person overlaps no real
    object, or if two tracked people claim the same object.
    """
    matched = {}
    for p in people:
        scores = [iou(p.bbox, t) for t in truth_boxes]
        k = int(np.argmax(scores))
        assert scores[k] >= min_iou, f"track {p.track_id} does not overlap any real object"
        assert k not in matched, f"two tracks claim object {k}"
        matched[k] = p
    return matched


def identity_history(outputs, truth_fn):
    """For every frame, match tracks to the known objects.

    Returns {object_index: [track_id seen on each frame]}. An object that
    keeps its identity has exactly one distinct id in its list.
    """
    history = {}
    for out in outputs:
        if not out:
            continue
        truth = truth_fn(out[0].frame_id)
        for k, person in match_objects(out, truth).items():
            history.setdefault(k, []).append(person.track_id)
    return history


def assert_every_object_keeps_its_own_id(history, n_objects, min_frames):
    assert set(history) == set(range(n_objects)), "some real object was never tracked"
    for k, ids in history.items():
        assert len(ids) >= min_frames, f"object {k} was tracked on too few frames"
        assert len(set(ids)) == 1, f"object {k} changed id: {ids}"
    first_ids = [ids[0] for ids in history.values()]
    assert len(set(first_ids)) == n_objects, "two objects share one id"


# --------------------------------------------------------------------------- #
# Basic behaviour and the output contract
# --------------------------------------------------------------------------- #
def test_person_tracker_implements_the_shared_interface():
    assert isinstance(PersonTracker(), IPersonTracker)


def test_empty_frame_returns_empty_list():
    assert PersonTracker().update(make_packet(0, [])) == []


def test_new_person_appears_only_after_minimum_consecutive_frames():
    cfg = ByteTrackConfig()
    outputs = VideoSession(PersonTracker(cfg)).feed(8, two_people)
    n = cfg.minimum_consecutive_frames
    assert all(out == [] for out in outputs[: n - 1])
    assert len(outputs[n - 1]) == 2


def test_output_follows_contract():
    out = VideoSession().feed(10, one_person)[-1]
    p = out[0]
    assert type(p.track_id) is int and type(p.person_id) is int
    assert p.person_id == p.track_id  # temporary, documented limitation
    assert len(p.bbox) == 4 and all(type(v) is int for v in p.bbox)
    x1, y1, x2, y2 = p.bbox
    assert p.crop.shape == (y2 - y1, x2 - x1, 3)
    assert p.frame_id == 9 and p.timestamp == 9 / FPS


def test_output_frames_follow_input_order_across_a_session():
    session = VideoSession()
    outputs = session.feed(8, one_person) + session.feed(3, nobody) + session.feed(8, one_person)

    for index, out in enumerate(outputs):
        for p in out:
            assert p.frame_id == index and p.timestamp == index / FPS

    seen = [(p.frame_id, p.timestamp) for out in outputs for p in out]
    assert seen and seen == sorted(seen) and len(set(seen)) == len(seen)  # increasing, no repeats
    # a tracked-but-not-detected person produces no output on the empty frames
    assert all(out == [] for out in outputs[8:11])


def test_update_does_not_modify_its_input_packet():
    tracker = PersonTracker()
    for i in range(10):
        packet = make_packet(i, [BOX], fills=[120])
        image_before = packet.frame.image.copy()
        crop_before = packet.detections[0].crop.copy()
        tracker.update(packet)
        assert np.array_equal(packet.frame.image, image_before)
        assert np.array_equal(packet.detections[0].crop, crop_before)
        assert packet.detections[0].bbox == BOX and len(packet.detections) == 1
        assert packet.frame.frame_id == i


def test_crop_is_an_independent_copy_of_the_original_frame():
    tracker = PersonTracker()
    out = []
    for i in range(10):
        packet = make_packet(i, [BOX])
        packet.frame.image[:] = 7
        out = tracker.update(packet)
    crop = out[0].crop
    assert crop.base is None  # owns its memory, does not keep the frame alive
    assert (crop == 7).all()  # taken from the original image


# --------------------------------------------------------------------------- #
# Identity: every person keeps *their own* id (not just "two different ids")
# --------------------------------------------------------------------------- #
def test_two_people_keep_their_own_ids():
    outputs = VideoSession().feed(20, two_people)
    history = identity_history(outputs, two_people)
    assert_every_object_keeps_its_own_id(history, n_objects=2, min_frames=10)


def test_two_people_crossing_keep_their_own_ids():
    # sanity check of the scenario itself: the two boxes really overlap
    assert max(iou(*crossing(i)) for i in range(70)) > 0.3

    outputs = VideoSession().feed(70, crossing)
    history = identity_history(outputs, crossing)
    assert_every_object_keeps_its_own_id(history, n_objects=2, min_frames=50)


def test_each_crop_comes_from_its_own_person():
    fills = [60, 200]  # object 0 is dark gray, object 1 is light gray
    people = VideoSession().feed(10, two_people, fills=fills)[-1]
    assert len(people) == 2

    for k, p in match_objects(people, two_people(9)).items():
        x1, y1, x2, y2 = p.bbox
        assert p.crop.shape == (y2 - y1, x2 - x1, 3)
        assert (p.crop == fills[k]).all(), f"crop of object {k} contains another person's pixels"


# --------------------------------------------------------------------------- #
# Lost tracks: how long a person is remembered
#   frames a track survives = ceil(frame_rate / 30 * lost_track_buffer)
# --------------------------------------------------------------------------- #
LIFETIMES = [
    # (lost_track_buffer, frame_rate, frames a lost track survives)
    (3, 30.0, 3),
    (5, 30.0, 5),
    (10, 30.0, 10),
    (3, 60.0, 6),  # buffer is counted in 30-FPS frames: 60 FPS doubles it
    (10, 15.0, 5),  # ... and 15 FPS halves it
]


def ids_before_and_after_gap(config, gap_frames):
    """Track one person, hide them for `gap_frames` frames, bring them back."""
    session = VideoSession(PersonTracker(config))
    id_before = session.feed(10, one_person)[-1][0].track_id

    gap = session.feed(gap_frames, nobody)
    assert all(out == [] for out in gap)

    back = session.feed(10, one_person)[-1]
    assert len(back) == 1
    return id_before, back[0].track_id


@pytest.mark.parametrize("buffer, fps, lifetime", LIFETIMES)
def test_person_returning_within_the_lost_track_lifetime_keeps_the_id(buffer, fps, lifetime):
    cfg = ByteTrackConfig(lost_track_buffer=buffer, frame_rate=fps)
    original_id, id_after = ids_before_and_after_gap(cfg, gap_frames=lifetime)
    assert id_after == original_id


@pytest.mark.parametrize("buffer, fps, lifetime", LIFETIMES)
def test_person_returning_after_the_lost_track_lifetime_gets_a_new_id(buffer, fps, lifetime):
    cfg = ByteTrackConfig(lost_track_buffer=buffer, frame_rate=fps)
    original_id, id_after = ids_before_and_after_gap(cfg, gap_frames=lifetime + 1)
    assert id_after != original_id


def test_returning_person_is_output_again_on_the_first_frame_back():
    session = VideoSession(PersonTracker(ByteTrackConfig(lost_track_buffer=5)))
    original_id = session.feed(10, one_person)[-1][0].track_id
    session.feed(3, nobody)
    first_back = session.feed(1, one_person)[0]
    assert [p.track_id for p in first_back] == [original_id]  # no waiting for 5 new frames


# --------------------------------------------------------------------------- #
# Bounding boxes at the frame border
# --------------------------------------------------------------------------- #
def test_bbox_is_clipped_at_the_bottom_right_corner():
    out = VideoSession().feed(10, lambda i: [(600, 400, 700, 520)])[-1]
    assert out[0].bbox == (600, 400, W, H)
    assert out[0].crop.shape == (H - 400, W - 600, 3)


def test_bbox_is_clipped_at_the_top_left_corner():
    out = VideoSession().feed(10, lambda i: [(-30, -20, 60, 200)])[-1]
    assert out[0].bbox == (0, 0, 60, 200)
    assert out[0].crop.shape == (200, 60, 3)


def test_box_completely_outside_the_frame_is_dropped():
    inside, outside = BOX, (700, 500, 800, 600)
    outputs = VideoSession().feed(10, lambda i: [inside, outside])
    assert [p.bbox for p in outputs[-1]] == [inside]  # only the visible person is returned


# --------------------------------------------------------------------------- #
# reset() = start of a new video
# --------------------------------------------------------------------------- #
def test_reset_starts_a_new_video_session():
    used = PersonTracker()
    VideoSession(used).feed(10, two_people)
    used.reset()

    # a new video: numbering starts from frame 0 again, on a brand-new session
    after_reset = VideoSession(used).feed(10, two_people)
    fresh = VideoSession(PersonTracker()).feed(10, two_people)

    def ids(outputs):
        return [sorted(p.track_id for p in out) for out in outputs]

    assert ids(after_reset) == ids(fresh)
    n = ByteTrackConfig().minimum_consecutive_frames
    assert all(out == [] for out in after_reset[: n - 1])  # nobody is remembered from before
    assert len(after_reset[-1]) == 2


def test_config_change_after_construction_applies_only_after_reset():
    cfg = ByteTrackConfig()
    tracker = PersonTracker(cfg)
    update_config(cfg, minimum_consecutive_frames=2)

    still_old = VideoSession(tracker).feed(2, one_person)
    assert still_old[1] == []  # the running tracker still waits for 5 frames

    tracker.reset()
    now_new = VideoSession(tracker).feed(2, one_person)
    assert len(now_new[1]) == 1  # the new value is used after reset()


# --------------------------------------------------------------------------- #
# Config values really reach ByteTrack
# --------------------------------------------------------------------------- #
def test_update_config_before_construction_is_used_by_the_tracker():
    cfg = ByteTrackConfig()
    update_config(cfg, minimum_consecutive_frames=2)
    outputs = VideoSession(PersonTracker(cfg)).feed(4, one_person)
    assert outputs[0] == [] and len(outputs[1]) == 1


@pytest.mark.parametrize(
    "activation, high, conf, tracked",
    [
        (0.55, 0.70, 0.75, True),  # default config, confident detection
        (0.55, 0.70, 0.65, False),  # above activation, below high_conf: never starts a track
        (0.55, 0.60, 0.65, True),  # lowering high_conf_det_threshold lets the same box start one
        (0.80, 0.60, 0.70, False),  # above high_conf, below activation: never starts a track
        (0.50, 0.50, 0.55, True),
        (0.55, 0.70, 0.30, False),  # weak detection alone never starts a track
    ],
)
def test_new_track_needs_confidence_above_both_thresholds(activation, high, conf, tracked):
    # ByteTrack starts a new track only from a detection that clears BOTH
    # track_activation_threshold and high_conf_det_threshold.
    cfg = ByteTrackConfig(track_activation_threshold=activation, high_conf_det_threshold=high)
    out = VideoSession(PersonTracker(cfg)).feed(12, one_person, conf=conf)[-1]
    assert (len(out) == 1) is tracked


def test_established_person_is_kept_alive_by_low_confidence_detections():
    session = VideoSession()
    original_id = session.feed(10, one_person, conf=0.9)[-1][0].track_id
    weak = session.feed(10, one_person, conf=0.3)
    assert all([p.track_id for p in out] == [original_id] for out in weak)


JUMPED = (110, 100, 210, 400)  # same person, 60 px to the right: IoU with BOX is 0.25


@pytest.mark.parametrize("iou_threshold, same_person", [(0.1, True), (0.4, False)])
def test_minimum_iou_threshold_decides_if_a_jump_is_still_the_same_person(
    iou_threshold, same_person
):
    assert iou(BOX, JUMPED) == pytest.approx(0.25)
    cfg = ByteTrackConfig(minimum_iou_threshold=iou_threshold)
    session = VideoSession(PersonTracker(cfg))
    original_id = session.feed(10, one_person)[-1][0].track_id
    id_after_jump = session.feed(10, lambda i: [JUMPED])[-1][0].track_id
    assert (id_after_jump == original_id) is same_person


# --------------------------------------------------------------------------- #
# Defensive branches: the tracker output is replaced by a fake one, so we can
# feed PersonTracker.update() exactly the odd values we want to check.
# --------------------------------------------------------------------------- #
def fake_tracker_output(monkeypatch, tracker, boxes, ids):
    """Make the inner ByteTrack return `boxes` with `ids` (ids may contain None / -1)."""
    fake = sv.Detections(xyxy=np.array(boxes, dtype=np.float32))
    fake.tracker_id = np.array(ids) if None not in ids else np.array(ids, dtype=object)
    monkeypatch.setattr(tracker._tracker, "update", lambda detections: fake)


def test_tracker_id_none_returns_empty(monkeypatch):
    t = PersonTracker()
    fake = sv.Detections(xyxy=np.array([[50, 100, 150, 400]], dtype=np.float32))
    monkeypatch.setattr(t._tracker, "update", lambda detections: fake)
    assert t.update(make_packet(0, [BOX])) == []


def test_empty_tracker_id_array_returns_empty(monkeypatch):
    t = PersonTracker()
    fake = sv.Detections.empty()
    fake.tracker_id = np.array([], dtype=int)
    monkeypatch.setattr(t._tracker, "update", lambda detections: fake)
    assert t.update(make_packet(0, [BOX])) == []


def test_invalid_tracker_ids_are_skipped_and_valid_ones_keep_their_box(monkeypatch):
    # -1 = "not confirmed yet". ID 0 is a normal, valid id and must be kept.
    boxes = [(10, 10, 60, 110), (100, 20, 180, 220), (300, 30, 340, 130)]
    t = PersonTracker()
    fake_tracker_output(monkeypatch, t, boxes, ids=[-1, 0, 7])
    out = t.update(make_packet(0, [BOX]))
    assert [(p.track_id, p.bbox) for p in out] == [(0, boxes[1]), (7, boxes[2])]


def test_none_tracker_id_inside_the_array_is_skipped(monkeypatch):
    boxes = [(10, 10, 60, 110), (100, 20, 180, 220)]
    t = PersonTracker()
    fake_tracker_output(monkeypatch, t, boxes, ids=[None, 3])
    out = t.update(make_packet(0, [BOX]))
    assert [(p.track_id, p.bbox) for p in out] == [(3, boxes[1])]


@pytest.mark.parametrize(
    "float_box, expected",
    [
        ((50.7, 100.2, 150.9, 400.5), (50, 100, 150, 400)),  # cut off, not rounded
        ((-0.5, -0.9, 99.99, 199.01), (0, 0, 99, 199)),  # small negatives become 0
        ((600.4, 400.4, 700.8, 520.2), (600, 400, W, H)),  # float + outside the frame
    ],
)
def test_float_coordinates_become_int_bbox_and_matching_crop(monkeypatch, float_box, expected):
    t = PersonTracker()
    fake_tracker_output(monkeypatch, t, [float_box], ids=[4])
    p = t.update(make_packet(0, [BOX]))[0]
    assert p.bbox == expected and all(type(v) is int for v in p.bbox)
    x1, y1, x2, y2 = p.bbox
    assert p.crop.shape == (y2 - y1, x2 - x1, 3)


def test_invalid_bounding_boxes_are_dropped_and_the_valid_one_is_kept(monkeypatch):
    good = (100, 100, 200, 300)
    bad_boxes = [
        (100, 100, 100, 300),  # zero width
        (100, 300, 200, 300),  # zero height
        (200, 100, 150, 300),  # x2 < x1
        (100, 300, 200, 250),  # y2 < y1
        (640, 100, 700, 300),  # only touches the right border -> empty after clipping
        (700, 500, 800, 600),  # completely outside
    ]
    t = PersonTracker()
    fake_tracker_output(monkeypatch, t, bad_boxes + [good], ids=list(range(7)))
    out = t.update(make_packet(0, [BOX]))
    assert [(p.track_id, p.bbox) for p in out] == [(6, good)]


def test_crops_of_different_sizes_have_the_size_of_their_own_box():
    boxes = [(20, 50, 60, 150), (200, 20, 500, 460)]  # 40x100 and 300x440
    fills = [80, 220]
    people = VideoSession().feed(10, lambda i: boxes, fills=fills)[-1]
    assert len(people) == 2

    for k, p in match_objects(people, boxes).items():
        x1, y1, x2, y2 = boxes[k]
        assert p.bbox == boxes[k]
        assert p.crop.shape == (y2 - y1, x2 - x1, 3)
        assert (p.crop == fills[k]).all()


# --------------------------------------------------------------------------- #
# Low-confidence detections
# --------------------------------------------------------------------------- #
def test_default_confidence_thresholds_decide_who_becomes_a_track():
    # Defaults: new track needs >= 0.7 (activation); 0.6 only separates "low" from "high".
    for conf, tracked in [(0.75, True), (0.65, False), (0.55, False), (0.30, False)]:
        out = VideoSession().feed(12, one_person, conf=conf)[-1]
        assert (len(out) == 1) is tracked, f"conf={conf}"


def test_weak_detection_next_to_a_strong_one_is_never_returned():
    strong, weak = BOX, (300, 100, 400, 400)
    outputs = VideoSession().feed(12, lambda i: [strong, weak], conf=[0.9, 0.3])
    assert [p.bbox for p in outputs[-1]] == [strong]
    assert all(p.bbox == strong for out in outputs for p in out)


@pytest.mark.parametrize("confidence, accepted", [(0.7, True), (0.7 - 1e-8, False)])
def test_activation_threshold_preserves_exact_input_confidence(confidence, accepted):
    out = VideoSession().feed(12, one_person, conf=confidence)[-1]
    assert bool(out) is accepted


def test_confidence_dropping_below_the_thresholds_does_not_swap_or_lose_people():
    session = VideoSession()
    session.feed(10, two_people)
    weak = session.feed(8, two_people, conf=0.4)  # both people become low-confidence
    history = identity_history(weak, two_people)
    assert_every_object_keeps_its_own_id(history, n_objects=2, min_frames=8)
