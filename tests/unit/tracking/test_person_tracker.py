import numpy as np

from src.core.schemas import Detection, DetectionPacket, FrameData
from src.tracking.person_tracker import ByteTrackConfig, PersonTracker

H, W = 480, 640


def make_packet(i, boxes, conf=0.9):
    """Build a packet with one Detection per box on a black frame."""
    img = np.zeros((H, W, 3), dtype=np.uint8)
    dets = [
        Detection((x1, y1, x2, y2), conf, img[y1:y2, x1:x2].copy()) for (x1, y1, x2, y2) in boxes
    ]
    return DetectionPacket(FrameData(i, i / 30, img), dets)


def two_people(i):
    return [(50 + 2 * i, 100, 150 + 2 * i, 400), (400 - 2 * i, 100, 500 - 2 * i, 400)]


def run(tracker, n, boxes_fn):
    """Feed n frames; return the output of every frame."""
    return [tracker.update(make_packet(i, boxes_fn(i))) for i in range(n)]


def test_empty_frame_returns_empty_list():
    assert PersonTracker().update(make_packet(0, [])) == []


def test_new_person_appears_only_after_minimum_consecutive_frames():
    cfg = ByteTrackConfig()
    outputs = run(PersonTracker(cfg), 8, two_people)
    n = cfg.minimum_consecutive_frames
    assert all(out == [] for out in outputs[: n - 1])
    assert len(outputs[n - 1]) == 2


def test_two_people_keep_distinct_stable_ids():
    outputs = run(PersonTracker(), 15, two_people)
    ids = [sorted(p.track_id for p in out) for out in outputs[-5:]]
    assert len(ids[0]) == 2 and len(set(ids[0])) == 2
    assert all(frame_ids == ids[0] for frame_ids in ids)


def test_output_follows_contract():
    out = run(PersonTracker(), 10, lambda i: [(50, 100, 150, 400)])[-1]
    p = out[0]
    assert type(p.track_id) is int and type(p.person_id) is int
    assert p.person_id == p.track_id  # temporary, documented limitation
    assert len(p.bbox) == 4 and all(type(v) is int for v in p.bbox)
    x1, y1, x2, y2 = p.bbox
    assert p.crop.shape == (y2 - y1, x2 - x1, 3)
    assert p.frame_id == 9 and p.timestamp == 9 / 30


def test_bbox_is_clipped_inside_the_frame():
    box = (600, 400, 700, 520)  # sticks out of the 640x480 frame
    out = run(PersonTracker(), 10, lambda i: [box])[-1]
    x1, y1, x2, y2 = out[0].bbox
    assert 0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H
    assert out[0].crop.shape[:2] == (y2 - y1, x2 - x1)


def test_crop_is_an_independent_copy_of_the_original_frame():
    tracker = PersonTracker()
    out = []
    for i in range(10):
        packet = make_packet(i, [(50, 100, 150, 400)])
        packet.frame.image[:] = 7
        out = tracker.update(packet)
    crop = out[0].crop
    assert crop.base is None  # owns its memory, does not keep the frame alive
    assert (crop == 7).all()  # taken from the original image


def test_empty_frames_age_out_lost_tracks():
    cfg = ByteTrackConfig(lost_track_buffer=3)
    tracker = PersonTracker(cfg)
    run(tracker, 10, lambda i: [(50, 100, 150, 400)])
    for i in range(10, 20):  # person disappears: only empty frames
        assert tracker.update(make_packet(i, [])) == []
    out = run(tracker, 10, lambda i: [(50, 100, 150, 400)])[-1]
    assert len(out) == 1  # re-detected, tracked again


def test_reset_starts_a_new_session():
    used = PersonTracker()
    run(used, 10, two_people)
    used.reset()
    fresh = PersonTracker()
    a = run(used, 10, two_people)[-1]
    b = run(fresh, 10, two_people)[-1]
    assert [p.track_id for p in a] == [p.track_id for p in b]
