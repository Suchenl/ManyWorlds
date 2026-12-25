import numpy as np
import pytest

from manyworlds.bench import metrics as M
from manyworlds.bench.metrics import preservation as P
from manyworlds.bench.metrics.segment import (
    assemble,
    assemble_linked,
    mask_to_box_xyxy,
    select_instances,
)
from manyworlds.bench.metrics.trackers import ReplayTracker, bilinear_sample, patch_aligned_size

T, H, W = 48, 120, 160
D = float(np.hypot(H, W))
NAMES = np.array(["link0", "wrist", "gripper_base", "fingertip_left", "fingertip_right"])
CLOSE_AT, OPEN_AT = 14, 32
OPEN_AP, CLOSED_AP = 20.0, 6.0


def _disk(cx, cy, r):
    yy, xx = np.mgrid[:H, :W]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2


def make_gt(close_at=CLOSE_AT, open_at=OPEN_AT, delay=0):
    t = np.clip(np.arange(T) - delay, 0, None)
    base = np.stack([40 + 1.6 * t, 60 + 15 * np.sin(t / 8.0)], -1)
    closed = np.zeros(T, bool)
    closed[close_at:open_at] = True
    ap = np.where(closed, CLOSED_AP, OPEN_AP)
    kp = np.zeros((T, 5, 2), np.float32)
    kp[:, 0] = (20, 100)
    kp[:, 1] = 0.5 * (kp[:, 0] + base)
    kp[:, 2] = base
    kp[:, 3] = base + np.stack([-ap / 2, np.full(T, 8.0)], -1)
    kp[:, 4] = base + np.stack([ap / 2, np.full(T, 8.0)], -1)
    tip_mid = 0.5 * (kp[:, 3] + kp[:, 4])
    obj_c = np.zeros((T, 2), np.float32)
    obj_c[:close_at] = tip_mid[close_at]
    obj_c[close_at:open_at] = tip_mid[close_at:open_at]
    obj_c[open_at:] = tip_mid[open_at - 1]
    robot = np.stack([_disk(*kp[i, 2], 10) | _disk(*kp[i, 1], 8) | _disk(*kp[i, 0], 8) for i in range(T)])
    obj = np.stack([_disk(*obj_c[i], 5) & ~_disk(*kp[i, 2], 3) for i in range(T)])
    return {
        "keypoints": kp,
        "keypoint_visible": np.ones((T, 5), bool),
        "keypoint_names": NAMES,
        "robot_mask": robot,
        "gripper_closed": closed,
        "object_mask": obj,
        "object_centroid": P.mask_centroids(obj).astype(np.float32),
        "contact": closed.copy(),
        "object_at_rest": ~closed,
    }


def fake_tracks(gt, layout, kp=None, obj_shift=None, bg_drift=0.0):
    """Tracker output consistent with the GT world, with optional corruptions."""
    kp = gt["keypoints"] if kp is None else kp
    obj0 = layout.object_points
    c = gt["object_centroid"]
    obj = obj0[None] + (c - c[0])[:, None]
    if obj_shift is not None:
        obj = obj + obj_shift[:, None]
    bg = np.repeat(layout.background[None], T, 0) + bg_drift * np.arange(T)[:, None, None]
    tracks = np.concatenate([kp, obj, bg], 1).astype(np.float32)
    return tracks, np.ones(tracks.shape[:2], bool)


def score(gt, tracks, vis, src_tracks=None, obj_mask=None, camera_moving=False, layout=None):
    layout = layout or P.build_queries(gt, camera_moving)
    return P.tracker_scores(gt, layout, tracks, vis, src_tracks, gt["object_mask"] if obj_mask is None else obj_mask,
                            camera_moving)


@pytest.fixture(scope="module")
def world():
    gt = make_gt()
    layout = P.build_queries(gt, camera_moving=False)
    src, vis = fake_tracks(gt, layout)
    return gt, layout, src, vis


def test_perfect_copy_scores_full(world):
    gt, layout, src, vis = world
    s = score(gt, src, vis, src, layout=layout)
    for k in M.PCK_KEYS.values():
        assert s[k] == 1.0
    assert s[M.EE_MEAN_ERR] == pytest.approx(0.0, abs=1e-9)
    assert s[M.EE_DTW] == pytest.approx(0.0, abs=1e-9)
    assert s[M.GRIPPER_PHASE_ACC] == 1.0
    assert s[M.GRIPPER_TIMING_ERR] == 0.0
    assert s[M.GRIPPER_EVENT_MISS] == 0.0
    assert s[M.CONTACT_F1] > 0.75  # approach frames within r of a resting object count as contact
    assert s[M.OBJ_REST_DISP] == pytest.approx(0.0, abs=1e-6)
    assert s[M.BG_DRIFT] == 0.0
    seg = P.segment_scores(gt, gt["robot_mask"], gt["robot_mask"], gt["object_mask"])
    assert seg[M.ROBOT_MASK_IOU] == 1.0 and seg[M.ROBOT_MASK_IOU_TEXT] == 1.0
    assert seg[M.OBJ_TRAJ_ERR] == pytest.approx(0.0, abs=1e-6)
    assert seg[M.OBJ_PRESENCE] == 1.0
    assert seg[M.OBJ_SHAPE_ERR] == pytest.approx(0.0, abs=1e-9)
    assert set(s) | set(seg) == set(M.TRACKER_KEYS) | set(M.SEGMENT_KEYS)


def test_constant_offset_lowers_pck(world):
    gt, layout, src, _ = world
    off = 0.03 * D
    tracks, vis = fake_tracks(gt, layout, kp=gt["keypoints"] + np.array([off, 0.0], np.float32))
    s = score(gt, tracks, vis, src, layout=layout)
    assert s[M.PCK_KEYS[0.01]] == 0.0 and s[M.PCK_KEYS[0.02]] == 0.0 and s[M.PCK_KEYS[0.05]] == 1.0
    assert s[M.EE_MEAN_ERR] == pytest.approx(0.03, rel=1e-4)
    assert 0 < s[M.EE_DTW] <= s[M.EE_MEAN_ERR] + 1e-9
    assert s[M.GRIPPER_PHASE_ACC] == 1.0


def test_dtw_perpendicular_offset_equals_offset():
    a = np.stack([np.linspace(0, 100, 40), np.zeros(40)], -1)
    assert P.dtw_distance(a, a + (0, 6.0), D) == pytest.approx(6.0 / D)


def test_time_warp_hurts_mean_error_more_than_dtw(world):
    gt, layout, src, _ = world
    late = make_gt(delay=6)
    tracks, vis = fake_tracks(gt, layout, kp=late["keypoints"])
    s = score(gt, tracks, vis, src, layout=layout)
    assert s[M.EE_MEAN_ERR] > 0.01
    assert s[M.EE_DTW] < 0.5 * s[M.EE_MEAN_ERR]
    assert s[M.PCK_MAIN] < 1.0


def test_late_gripper_is_caught(world):
    gt, layout, src, _ = world
    late = make_gt(close_at=CLOSE_AT + 6, open_at=OPEN_AT + 6)
    kp = gt["keypoints"].copy()
    kp[:, 3:] = late["keypoints"][:, 3:] - late["keypoints"][:, 2:3] + gt["keypoints"][:, 2:3]
    tracks, vis = fake_tracks(gt, layout, kp=kp)
    s = score(gt, tracks, vis, src, layout=layout)
    assert s[M.GRIPPER_TIMING_ERR] == pytest.approx(6.0)
    assert s[M.GRIPPER_PHASE_ACC] == pytest.approx(1 - 12 / T)
    assert s[M.GRIPPER_EVENT_MISS] == 0.0
    # contact no longer reads the gripper state: a finger-only mistime leaves it unchanged
    assert s[M.CONTACT_F1] == score(gt, src, np.ones(src.shape[:2], bool), src, layout=layout)[M.CONTACT_F1]


def test_never_closing_gripper(world):
    gt, layout, src, _ = world
    kp = gt["keypoints"].copy()
    kp[:, 3] = kp[:, 2] + (-OPEN_AP / 2, 8.0)
    kp[:, 4] = kp[:, 2] + (OPEN_AP / 2, 8.0)
    tracks, vis = fake_tracks(gt, layout, kp=kp)
    s = score(gt, tracks, vis, src, layout=layout)
    assert s[M.GRIPPER_EVENT_MISS] == 2.0
    assert s[M.GRIPPER_TIMING_ERR] is None


def test_object_left_behind_breaks_contact(world):
    gt, layout, src, _ = world
    left = np.repeat(gt["object_mask"][:1], T, 0)
    s = score(gt, src, np.ones(src.shape[:2], bool), src, obj_mask=left, layout=layout)
    assert s[M.CONTACT_F1] < 0.5
    seg = P.segment_scores(gt, None, None, left)
    assert seg[M.OBJ_TRAJ_ERR] > 0.05 and seg[M.OBJ_PRESENCE] < 0.6
    assert seg[M.ROBOT_MASK_IOU] is None


def test_object_missing_on_first_frame_is_failure(world):
    gt = world[0]
    empty = np.zeros_like(gt["object_mask"])
    seg = P.segment_scores(gt, gt["robot_mask"], None, empty)
    assert seg[M.OBJ_TRAJ_ERR] == 1.0 and seg[M.OBJ_PRESENCE] == 0.0


def test_object_sliding_at_rest(world):
    gt, layout, src, _ = world
    shift = np.zeros((T, 2), np.float32)
    shift[:CLOSE_AT, 0] = np.linspace(0, 0.1 * D, CLOSE_AT)
    tracks, vis = fake_tracks(gt, layout, obj_shift=shift)
    s = score(gt, tracks, vis, src, layout=layout)
    assert s[M.OBJ_REST_DISP] > 0.01


def test_object_scaling_breaks_shape():
    gt = make_gt()
    grow = np.stack([_disk(*gt["object_centroid"][i], 5 * (1 + 0.4 * i / T)) for i in range(T)])
    assert P.shape_consistency(grow, gt["object_mask"]) > 0.2
    assert P.shape_consistency(gt["object_mask"], gt["object_mask"]) == 0.0


def test_background_drift_and_moving_camera(world):
    gt, layout, src, _ = world
    assert len(layout.background) > 50
    tracks, vis = fake_tracks(gt, layout, bg_drift=0.5)
    s = score(gt, tracks, vis, src, layout=layout)
    assert s[M.BG_DRIFT] > 0.03
    moving = P.build_queries(gt, camera_moving=True)
    assert len(moving.background) == 0
    t2, v2 = fake_tracks(gt, moving)
    assert score(gt, t2, v2, t2, camera_moving=True, layout=moving)[M.BG_DRIFT] is None


def test_background_grid_avoids_masks():
    gt = make_gt()
    excl = P.background_exclusion(gt["robot_mask"], gt["object_mask"], D)
    pts = P.background_grid(excl)
    assert not excl[pts[:, 1].astype(int), pts[:, 0].astype(int)].any()
    assert len(pts) < P.BG_GRID ** 2


def test_debounce_ignores_short_flicker():
    s = np.array([0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0], bool)
    d = P.debounce(s, 3)
    assert d.tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0]
    ev = P.events(d)
    assert ev["close"].tolist() == [7] and ev["open"].tolist() == [11]


def test_gripper_threshold_is_midpoint():
    closed = np.array([0, 0, 1, 1], bool)
    assert P.aperture_threshold(np.array([20, 20, 6, 6.0]), closed) == 13.0


def test_keypoint_groups_single_and_bimanual():
    g = P.keypoint_groups(NAMES)
    assert len(g) == 1 and g[0].ee == 2 and g[0].tips == (3, 4)
    names = ["left/gripper_base", "left/finger_a", "left/finger_b", "right/eef", "right/finger_a", "right/finger_b"]
    g = P.keypoint_groups(names)
    assert [x.prefix for x in g] == ["left", "right"]
    assert g[1].ee == 3 and g[1].tips == (4, 5)


def test_pck_counts_only_visible():
    gt = np.zeros((2, 2, 2), np.float32)
    pred = gt.copy()
    pred[:, 1] += 100
    vis = np.array([[1, 0], [1, 0]], bool)
    assert P.pck(pred, gt, vis, D)[0.02] == 1.0


def test_dtw_time_shift_is_small():
    t = np.linspace(0, 1, 60)
    a = np.stack([100 * t, 50 * np.sin(6 * t)], -1)
    b = np.stack([100 * np.clip(t - 0.1, 0, 1), 50 * np.sin(6 * np.clip(t - 0.1, 0, 1))], -1)
    assert P.dtw_distance(a, b, D) < 0.3 * P.mean_point_error(a, b, np.ones(60, bool), D)


def test_cowtracker_input_size():
    assert patch_aligned_size(480, 480, 560) == (448, 448)
    assert patch_aligned_size(720, 1280, 560) == (336, 560)


def test_replay_tracker_and_bilinear():
    tr = ReplayTracker(np.zeros((3, 4, 2), np.float32))
    r = tr.track(np.zeros((3, 8, 8, 3), np.uint8), np.zeros((4, 2)))
    assert r.tracks.shape == (3, 4, 2) and r.visible.all()
    yy, xx = np.mgrid[:5, :6].astype(np.float64)
    field = np.stack([xx, yy], -1)
    out = bilinear_sample(field, np.array([[1.5, 2.25], [10, -3]]))
    assert np.allclose(out, [[1.5, 2.25], [5, 0]])


def test_segment_instance_selection():
    m = np.zeros((3, 20, 20), bool)
    m[0, 2:8, 2:8] = True      # robot part inside box
    m[1, 5:12, 5:12] = True    # robot part inside box
    m[2, 15:20, 15:20] = True  # look-alike outside
    box = np.array([0, 0, 13, 13], np.float32)
    assert select_instances(m, np.array([4, 5, 6]), box, "union") == [4, 5]
    assert select_instances(m, np.array([4, 5, 6]), mask_to_box_xyxy(m[1]), "best") == [5]
    big = np.zeros((1, 20, 20), bool)
    big[0, 0:20, 4:14] = True   # instance spilling below a tight box still matches it by box IoU
    assert select_instances(big, np.array([9]), np.array([4, 0, 14, 12], np.float32), "union") == [9]
    per = {0: {"out_obj_ids": np.array([4, 6]), "out_binary_masks": m[[0, 2]]}}
    a = assemble(per, 2, 20, 20, [4])
    assert a[0].sum() == 36 and not a[1].any()
    moved = np.roll(m, 1, axis=2)
    per = {0: {"out_obj_ids": np.array([4, 6]), "out_binary_masks": m[[0, 2]]},
           1: {"out_obj_ids": np.array([11, 12]), "out_binary_masks": moved[[0, 2]]},
           2: {"out_obj_ids": np.array([13]), "out_binary_masks": np.roll(moved, 1, axis=2)[[0]]}}
    linked = assemble_linked(per, 3, 20, 20, 0, [4])
    assert [linked[t].sum() for t in range(3)] == [36, 36, 36]
    assert not linked[:, 15:, 15:].any()


def test_robot_contour_distance(world):
    gt = world[0]
    robot = gt["robot_mask"]
    assert P.contour_distance(robot, robot, D) == 0.0
    shifted = np.roll(robot, 3, axis=2)
    assert 1.0 / D < P.contour_distance(shifted, robot, D) <= 3.0 / D + 1e-9
    assert P.contour_distance(np.zeros_like(robot), robot, D) == 1.0
    seg = P.segment_scores(gt, shifted, None, None)
    assert seg[M.ROBOT_CONTOUR_DIST] == pytest.approx(P.contour_distance(shifted, robot, D))


def test_pck_normalized_by_source_ceiling(world):
    gt, layout, src, vis = world
    s = score(gt, src, vis, src, layout=layout)
    assert all(s[k] == 1.0 for k in M.PCK_NORM_KEYS.values())
    # a tracker that is off by 0.03 D on the source too: raw PCK_0.02 = 0, ceiling 0 -> None; PCK_0.05 ratio 1
    off = fake_tracks(gt, layout, kp=gt["keypoints"] + np.array([0.03 * D, 0.0], np.float32))[0]
    s = score(gt, off, vis, off, layout=layout)
    assert s[M.PCK_MAIN] == 0.0 and s[M.PCK_NORM_MAIN] is None and s[M.PCK_NORM_KEYS[0.05]] == 1.0
    assert score(gt, src, vis, None, layout=layout)[M.PCK_NORM_MAIN] is None
    assert P.pck_normalized({M.PCK_MAIN: 0.3}, {M.PCK_MAIN: 0.6})[M.PCK_NORM_MAIN] == pytest.approx(0.5)


def test_gripper_null_when_source_not_separable(world):
    gt, layout, src, vis = world
    drift = src.copy()
    drift[:, 3] = gt["keypoints"][:, 2] + (-5.0, 8.0)  # tracked tips stuck together: aperture blind to state
    drift[:, 4] = gt["keypoints"][:, 2] + (5.0, 8.0)
    s = score(gt, drift, vis, drift, layout=layout)
    assert s[M.GRIPPER_PHASE_ACC] is None and s[M.GRIPPER_TIMING_ERR] is None and s[M.CONTACT_F1] is not None
    closed = gt["gripper_closed"]
    good = np.where(closed, CLOSED_AP, OPEN_AP)
    assert P.aperture_separability(good, closed, 13.0) == 1.0
    assert P.aperture_separability(np.full(T, 10.0), closed, 13.0) == 0.5


def _finger_masks(gt, kp):
    return [(np.stack([_disk(*kp[i, 3], 3) for i in range(T)]), np.stack([_disk(*kp[i, 4], 3) for i in range(T)]))]


def test_finger_mask_gripper_scores(world):
    gt = world[0]
    fingers = _finger_masks(gt, gt["keypoints"])
    s = P.finger_scores(gt, fingers, fingers, gt["object_mask"], gt["object_mask"])
    assert s[M.GRIPPER_PHASE_ACC] == 1.0 and s[M.GRIPPER_TIMING_ERR] == 0.0 and s[P.CONTACT_F1_GRIPPER] == 1.0
    assert s["separability"] == [1.0]
    late = make_gt(close_at=CLOSE_AT + 6, open_at=OPEN_AT + 6)
    kp = gt["keypoints"].copy()
    kp[:, 3:] = late["keypoints"][:, 3:] - late["keypoints"][:, 2:3] + gt["keypoints"][:, 2:3]
    s = P.finger_scores(gt, _finger_masks(gt, kp), fingers, gt["object_mask"], gt["object_mask"])
    assert s[M.GRIPPER_TIMING_ERR] == pytest.approx(6.0) and s[P.CONTACT_F1_GRIPPER] < 1.0
    empty = [(np.zeros((T, H, W), bool), np.zeros((T, H, W), bool))]
    s = P.finger_scores(gt, fingers, empty, gt["object_mask"])
    assert s[M.GRIPPER_PHASE_ACC] is None and s[P.CONTACT_F1_GRIPPER] is None


def test_openness_scores_hold_unreadable_frames(world):
    gt = world[0]
    closed = gt["gripper_closed"].reshape(T, -1)[:, 0]
    o = np.where(closed, 0.1, 0.9)
    mid = gt["keypoints"][:, 3:5].mean(1)
    gaps = o.copy()
    gaps[CLOSE_AT + 2: CLOSE_AT + 6] = np.nan  # held closed
    s = P.openness_scores(gt, [gaps], [o], [mid], [mid], gt["object_mask"], gt["object_mask"])
    assert s[M.GRIPPER_PHASE_ACC] == 1.0 and s[P.CONTACT_F1_GRIPPER] == 1.0
    s = P.openness_scores(gt, [o], [np.full(T, np.nan)], [mid], [mid], gt["object_mask"])
    assert s[M.GRIPPER_PHASE_ACC] is None and s[P.CONTACT_F1_GRIPPER] is None


def test_gripper_base_indices():
    assert P.gripper_base_indices(NAMES) == [2]
    rt = [f"{a}:{n}" for a in ("left", "right") for n in ("base", "l1", "l2", "wrist", "fa", "fb")]
    assert P.gripper_base_indices(rt) == [3, 9]


def test_motion_contact_needs_object_to_follow():
    gt = make_gt()
    kp = gt["keypoints"]
    p = P.MotionContactParams()
    r = P.motion_contact_radius(gt["object_centroid"], [kp[:, 2]], gt["contact"], D) * p.r_scale
    carried = P.motion_contact(gt["object_centroid"], [kp[:, 2]], r, 20.0, D, p)
    assert carried[CLOSE_AT + 2: OPEN_AT - 2].all()
    # object near the gripper but moving on its own: not contact under a strict eps
    wobble = gt["object_centroid"].copy()
    wobble[CLOSE_AT:OPEN_AT] += np.stack([np.zeros(OPEN_AT - CLOSE_AT), 4 * np.sin(np.arange(OPEN_AT - CLOSE_AT))], -1)
    fast = P.motion_contact(wobble, [kp[:, 2]], r, 20.0, D, P.MotionContactParams(eps=0.1))
    assert fast[CLOSE_AT:OPEN_AT].mean() < carried[CLOSE_AT:OPEN_AT].mean()
    gone = np.full_like(gt["object_centroid"], np.nan)
    assert not P.motion_contact(gone, [kp[:, 2]], r, 20.0, D, p).any()


def test_contact_f1_vs_src(world):
    gt, layout, src, vis = world
    kp = src[:, : len(layout.keypoints)]
    same = P.tracker_scores(gt, layout, src, vis, src, gt["object_mask"], False, src_obj_mask=gt["object_mask"],
                            src_contact_kp=kp)
    assert same[M.CONTACT_F1_VS_SRC] == 1.0
    assert P.tracker_scores(gt, layout, src, vis, src, gt["object_mask"], False)[M.CONTACT_F1_VS_SRC] is None
    empty = np.zeros_like(gt["object_mask"])
    lost = P.tracker_scores(gt, layout, src, vis, src, empty, False, src_obj_mask=gt["object_mask"],
                            src_contact_kp=kp)
    assert lost[M.CONTACT_F1_VS_SRC] == 0.0
    assert M.CONTACT_F1_VS_SRC in M.USABLE_GATE_KEYS and M.CONTACT_F1 not in M.USABLE_GATE_KEYS


def test_gripper_prefix_pairing_and_skip():
    assert [P.gripper_column(p, 2) for p in ("left", "right", "", "head")] == [0, 1, None, None]
    assert [P.gripper_column(p, 1) for p in ("left", "right", "")] == [0, None, 0]
    t = np.arange(40)
    closed = np.stack([(t >= 10) & (t < 30), (t >= 20)], 1)
    ap = [np.where(closed[:, c], 0.01, 0.08) for c in (0, 1)]
    # groups listed right-first: prefix pairing must still match column 1 to "right"
    r = P.gripper_from_apertures([ap[1], ap[0]], [ap[1], ap[0]], closed, prefixes=["right", "left"])
    assert r[M.GRIPPER_PHASE_ACC] == 1.0
    pos = P.gripper_from_apertures([ap[1], ap[0]], [ap[1], ap[0]], closed)
    assert pos[M.GRIPPER_PHASE_ACC] != 1.0  # swapped columns: not separable (None) or wrong
    lone = P.gripper_from_apertures([ap[0]], [ap[0]], closed, prefixes=[""])
    assert lone[M.GRIPPER_PHASE_ACC] is None
    skip = P.gripper_from_apertures(ap, ap, closed, prefixes=["left", "right"], skip=True)
    assert skip["skipped"] and all(skip[k] is None for k in P.GRIPPER_KEYS)


def test_keypoint_aliases_find_ee_groups():
    droid = P.keypoint_groups(["link6", "link7", "flange", "eef"])
    assert [(g.prefix, g.ee) for g in droid] == [("", 3)]
    agibot = P.keypoint_groups(["left/eef", "right/eef"])
    assert [(g.prefix, g.ee) for g in agibot] == [("left", 0), ("right", 1)]
    assert P.keypoint_groups(["eef"])[0].ee == 0


def test_real_gate_uses_pck_005():
    assert M.PCK_MAIN in M.gate_keys(False) and M.PCK_MAIN_REAL not in M.gate_keys(False)
    assert M.PCK_MAIN_REAL in M.gate_keys(True) and M.PCK_MAIN not in M.gate_keys(True)
    assert M.PCK_MAIN_REAL == "pck_0.05"


def test_submission_validator_pck_matches_gate_keys():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "project_page" / "tools" / "validate_submission.py"
    spec = importlib.util.spec_from_file_location("validate_submission", path)
    V = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(V)
    metrics = {M.PCK_MAIN: 0.3, M.PCK_MAIN_REAL: 0.7}
    for real in (False, True):
        gate_pck = next(k for k in M.gate_keys(real) if k.startswith("pck_"))
        assert V.canonical_metrics(metrics, real)["pck"] == metrics[gate_pck]
        rec = {"extra": {"w1": {"source_policy": {"real": real, "pck_gate_key": gate_pck}}}}
        assert V.is_real(rec) is real
    assert "pck" not in V.canonical_metrics({M.PCK_MAIN: 0.3}, True)


def test_first_visible_plan_groups_late_keypoints():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "bench_score_preservation.py"
    spec = importlib.util.spec_from_file_location("bench_score_preservation", path)
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    t, k = 20, 4
    kp = np.full((t, k, 2), 50.0, np.float32)
    vis = np.ones((t, k), bool)
    vis[:3, 1] = vis[:5, 2] = False          # enter at 3 and 5 -> one call at 5
    vis[:, 3] = False                        # never visible -> not planned
    kp[:12, 0] = -1e5                        # out of frame until 12 -> own call
    vis[:12, 0] = True
    gt = {"keypoints": kp, "keypoint_visible": vis, "robot_mask": np.zeros((t, 100, 100), bool)}
    plan, ev = S.first_visible_plan(gt)
    assert sorted((q, sorted(js)) for q, js in plan) == [(5, [1, 2]), (12, [0])]
    assert not ev[:5, 1].any() and ev[5:, 1].all() and not ev[:12, 0].any()


def test_crop_gt_keeps_full_frame_diagonal():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "bench_score_preservation.py"
    spec = importlib.util.spec_from_file_location("bench_score_preservation", path)
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    gt = {"robot_mask": np.zeros((2, 480, 480), bool), "object_centroid": np.full((2, 2), 200.0, np.float32),
          "keypoints": np.array([[[100.0, 50.0], [100.0, 200.0]]] * 2, np.float32),
          "keypoint_visible": np.ones((2, 2), bool)}
    c = S.crop_gt(gt, [0, 105, 480, 375])
    assert c["robot_mask"].shape == (2, 270, 480)
    assert c["keypoint_visible"][:, 0].tolist() == [False, False] and c["keypoints"][0, 1].tolist() == [100.0, 95.0]
    assert P.gt_diagonal(c) == P.diagonal(480, 480) and P.gt_diagonal(gt) == P.diagonal(480, 480)


def test_silhouette_crop_and_centers():
    from manyworlds.bench.metrics import gripper_state as G

    masks = np.zeros((4, H, W), bool)
    masks[:, 50:70, 70:90] = True
    f = G.silhouette_features(masks, np.tile([[80.0, 60.0]], (4, 1)), 40.0)
    assert f.shape == (4, G.SIL_RES ** 2) and 0.2 < f.mean() < 0.3
    arm = G.ArmTrack("panda", 0, np.tile([[80.0, 60.0]], (4, 1)).astype(np.float32), None, np.ones(4, bool), 40.0,
                     np.zeros(4), np.zeros(4, bool), np.zeros(4, bool))
    gt_kp = np.tile([[[0.0, 0.0], [78.0, 58.0]]], (4, 1, 1))
    tracked = gt_kp + (5.0, -3.0)
    assert np.allclose(G.tracked_centers(arm, gt_kp, tracked), [[85.0, 57.0]] * 4)
    assert G.arm_embodiments("rt-aloha-x-ep0") == ["aloha", "aloha"]
    assert G.arm_embodiments("rt-franka_ur5-x-ep0") == ["franka", "ur5"]
    assert G.closed_from_aperture(np.array([0.08, 0.02]), "panda").tolist() == [False, True]


def test_silhouette_probe_separates_toy_shapes():
    pytest.importorskip("sklearn")
    from manyworlds.bench.metrics import gripper_state as G

    rng = np.random.default_rng(0)
    xs, ys = [], []
    for i in range(300):
        closed = i % 2 == 0
        m = np.zeros((1, H, W), bool)
        gap = 2 if closed else 12
        m[0, 40:80, 80 - gap - 6: 80 - gap] = True
        m[0, 40:80, 80 + gap: 80 + gap + 6] = True
        xs.append(G.silhouette_features(m, np.array([[80.0, 60.0]]) + rng.normal(0, 2, (1, 2)), 60.0))
        ys.append(closed)
    x, y = np.concatenate(xs), np.array(ys)
    probe = G.SilhouetteProbe.fit(x[:200], y[:200])
    assert G.balanced_accuracy(probe.predict(x[200:]) < 0.5, y[200:]) > 0.9

