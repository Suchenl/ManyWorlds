"""CPU tests for the W8 pseudo-GT heuristics (no models)."""

import numpy as np

from manyworlds.bench.pseudo_gt import heuristics as H
from manyworlds.bench.pseudo_gt.locate import parse_boxes


def test_parse_boxes():
    ans = "<ref>robot arm</ref><box><100><200><300><400></box><box><5><5><5><9></box>"
    assert parse_boxes(ans, 1000, 500) == [(100.0, 100.0, 300.0, 200.0)]


def test_debounce_removes_short_runs():
    x = np.array([0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1], bool)
    y = H.debounce(x, 3)
    assert not y[3] and y[7:11].all() and y[11]


def _moving_square(t_=30, h=64, w=64, start=10, stop=20):
    m = np.zeros((t_, h, w), bool)
    for t in range(t_):
        x = 20 + (min(max(t, start), stop) - start) * 2
        m[t, 30:36, x:x + 6] = True
    return m


def test_contact_and_rest():
    obj = _moving_square()
    t_ = len(obj)
    ee = np.stack([H.mask_centroid(m) for m in obj]) - [0, 5]   # gripper just above the object
    ee[:8] = [5, 5]                                               # far away before the grasp
    closed = np.zeros(t_, bool)
    closed[10:21] = True
    contact, rest, st = H.contact_and_rest([ee], [closed], obj, fps=10.0, h=64, w=64)
    assert contact[12:19].all() and not contact[:8].any()
    assert rest[:8].all() and not rest[12:19].any()


def test_quality_gates():
    good = {"coverage": 1.0, "area_median": 0.1, "temporal_iou_median": 0.9}
    assert H.robot_quality(good)[0]
    assert not H.robot_quality({**good, "coverage": 0.2})[0]
    assert H.robot_quality({**good, "coverage": 0.6}, moving_camera=True)[0]
    assert H.kp_agreement(0.3)[0] is False and H.kp_agreement(None)[0] is None
    assert not H.object_quality({"coverage": 1.0, "area_median": 0.5})[0]


def test_track_in_mask_and_fps():
    m = np.zeros((5, 32, 32), bool)
    m[:, 10:20, 10:20] = True
    tr = np.zeros((5, 2, 2), np.float32)
    tr[:, 0] = [15, 15]
    tr[:, 1] = [2, 2]
    inside, rate = H.track_in_mask(tr, np.ones((5, 2), bool), m, 1)
    assert rate[0] == 1.0 and rate[1] == 0.0
    pts = H.farthest_points(np.argwhere(m[0])[:, ::-1].astype(np.float32), 4)
    assert len(pts) == 4


def test_mask_tip_and_split():
    m = np.zeros((40, 40), bool)
    m[20:40, 5:9] = True          # left arm entering from the bottom, tip at y=20
    m[10:40, 30:34] = True        # right arm, tip at y=10
    left, right = H.split_arms(m, 2)
    assert H.mask_tip(left)[1] == 20 and H.mask_tip(right)[1] == 10
    tr = H.mask_tip_track(np.stack([m, np.zeros_like(m)]), 2)
    assert np.isfinite(tr[0][0]).all() and np.isnan(tr[1][1]).all()


def test_keypoints_in_mask():
    m = np.zeros((2, 32, 32), bool)
    m[:, 10:20, 10:20] = True
    kp = np.array([[[15, 15], [30, 30]], [[12, 12], [11, 11]]], np.float32)
    assert H.keypoints_in_mask(kp, np.ones((2, 2), bool), m, 1) == 0.75


def test_containment():
    a = np.zeros((4, 10, 10), bool)
    b = np.zeros_like(a)
    a[:, 2:4, 2:4] = True
    b[:, 0:6, 0:6] = True
    assert H.containment(a, b) == 1.0
    assert H.containment(b, a) < 0.2
    assert H.containment(a, np.zeros_like(a)) == 0.0


def test_vlm_phrase_guard():
    from manyworlds.bench.pseudo_gt.vlm_phrase import better, consistent

    assert consistent("battery", "cylindrical battery cell") is None
    assert consistent("part", "black coiled cable") is None
    assert consistent("locker door", "white patterned towel") is not None
    assert consistent("knob", "black speaker") is not None
    assert consistent("unknown", "red handled spoon") is not None
    assert better({"quality": "good"}, {"quality": "partial", "pending_after": ["contact"]})
    assert not better({"quality": "good"}, {"quality": "robot_fail"})


def test_keypoint_alias_matches_w1_groups():
    from manyworlds.bench.metrics.preservation import keypoint_groups
    from manyworlds.bench.pseudo_gt.common import alias_keypoint_names

    assert keypoint_groups(["link0", "flange", "fingertip"]) == []
    g = keypoint_groups(list(alias_keypoint_names(["link0", "flange", "fingertip"])))
    assert len(g) == 1 and g[0].ee == 2
    assert [x.prefix for x in keypoint_groups(list(alias_keypoint_names(["left_flange", "right_flange"])))] == \
        ["left", "right"]
    assert alias_keypoint_names(["left/gripper_base"]) is None
