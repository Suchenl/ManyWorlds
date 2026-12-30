"""CPU unit tests for W3 reference-video perturbations, specs and gt I/O (no simulator)."""
import numpy as np
import pytest

from manyworlds.bench.reference import gt as G
from manyworlds.bench.reference import perturb as P
from manyworlds.bench.reference.spec import (
    NEGATIVE_KINDS, enumerate_specs, load_variants_config, manifest_row)
from manyworlds.bench.schema import GT_KEYS

H = W = 480


def _camera_looking_down_x(dist=1.5):
    """OpenCV camera at (-dist, 0, 0) looking along +x (world z up)."""
    R_wc = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # columns: cam x, y, z in world
    T = np.eye(4)
    T[:3, :3] = R_wc.T
    T[:3, 3] = -R_wc.T @ np.array([-dist, 0.0, 0.0])
    return T


@pytest.mark.parametrize("d_cm", [1, 2, 4, 8])
def test_ee_offset_moves_projection_by_expected_pixels(d_cm):
    K = P.intrinsics_from_fovy(45.0, H, W)
    T_C_W = _camera_looking_down_x(1.5)
    d = P.image_plane_direction(T_C_W)
    assert abs(d[2]) < 1e-12 and abs(np.linalg.norm(d) - 1) < 1e-12
    n = 30
    poses = np.repeat(np.eye(4)[None], n, 0)
    w = P.ramp(n, 0, 10)
    moved = P.offset_poses(poses, d * d_cm / 100, w)
    uv0, z0 = P.project(K, T_C_W, poses[:, :3, 3])
    uv1, _ = P.project(K, T_C_W, moved[:, :3, 3])
    shift = np.linalg.norm(uv1 - uv0, axis=1)
    expected = K[0, 0] * (d_cm / 100) / z0[0]
    assert shift[0] == 0.0                                   # frame 0 untouched (ramp starts at 0)
    np.testing.assert_allclose(shift[10:], expected, rtol=1e-9)
    assert np.all(np.diff(shift[:11]) >= -1e-12)             # monotone ramp-in
    assert np.allclose(uv1[10:, 1], uv0[10:, 1])             # purely horizontal image motion


def test_mujoco_camera_convention_projects_optical_axis_to_center():
    K = P.intrinsics_from_fovy(60.0, H, W)
    T = P.mujoco_camera_T_C_W(np.zeros(3), np.eye(3))       # MuJoCo camera looks along -z
    uv, z = P.project(K, T, np.array([[0.0, 0.0, -2.0], [0.1, 0.0, -2.0], [0.0, 0.1, -2.0]]))
    np.testing.assert_allclose(uv[0], [W / 2, H / 2])
    assert z[0] == pytest.approx(2.0)
    assert uv[1, 0] > W / 2 and uv[2, 1] < H / 2             # +x right, +y (up) goes up in the image


@pytest.mark.parametrize("s", [-0.3, -0.2, -0.1, 0.1, 0.2, 0.3])
def test_time_warp_keeps_endpoints_and_is_monotone(s):
    T = 201
    tau = P.time_warp_map(T, s)
    assert tau[0] == 0.0 and tau[-1] == T - 1
    assert np.all(np.diff(tau) > 0)
    assert np.max(np.abs(tau - np.arange(T))) == pytest.approx(abs(s) * (T - 1) / 4, rel=1e-6)
    assert (tau[1] - tau[0]) == pytest.approx(1 + s, rel=0.02)
    q = np.cumsum(np.random.default_rng(0).normal(size=(T, 9)), 0)
    q[:, 3:7] = np.random.default_rng(1).normal(size=(T, 4))
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    out = P.resample_qpos(q, tau, [slice(3, 7)])
    np.testing.assert_allclose(out[0], q[0])
    np.testing.assert_allclose(out[-1, [0, 1, 2, 7, 8]], q[-1, [0, 1, 2, 7, 8]])
    np.testing.assert_allclose(np.linalg.norm(out[:, 3:7], axis=1), 1.0)


def test_time_warp_rejects_non_monotone_strength():
    with pytest.raises(ValueError):
        P.time_warp_map(10, 1.0)


@pytest.mark.parametrize("k", [-12, -6, -3, 3, 6, 12])
def test_gripper_mistime_shifts_every_event_by_k(k):
    closed = np.zeros(120, dtype=bool)
    closed[40:80] = True
    shifted = P.shift_series(closed, k)
    np.testing.assert_array_equal(P.change_points(shifted), P.change_points(closed) + k)
    assert shifted.sum() == closed.sum()


def test_object_ops_profiles():
    x = np.arange(10.0)[:, None].repeat(3, 1)
    y = P.hold_after(x, 4)
    assert np.all(y[4:] == 4) and np.all(y[:4] == x[:4])
    s = P.scale_schedule(50, 0.4)
    assert s[0] == 1.0 and s[-1] == pytest.approx(1.4)
    rest = np.ones(100, dtype=bool)
    contact = np.zeros(100, dtype=bool)
    contact[30:60] = True
    rest[30:60] = False
    assert P.choose_rest_interval(rest, contact) == (60, 100, True)
    w = P.interval_profile(100, 60, 100, hold_to_end=True)
    assert np.all(w[:60] == 0) and w[-1] == 1.0
    wb = P.interval_profile(100, 0, 30, hold_to_end=False)
    assert wb[0] == 0 and wb[29] == pytest.approx(0, abs=1e-9) and wb.max() == 1.0 and np.all(wb[30:] == 0)
    off = P.offset_points(np.zeros((100, 3)), np.array([0.05, 0, 0]), w)
    assert np.all(off[:60] == 0) and off[-1, 0] == pytest.approx(0.05)


def test_background_warp_moves_only_background():
    rng = np.random.default_rng(0)
    img = (rng.uniform(0, 255, size=(64, 80, 3))).astype(np.uint8)
    fg = np.zeros((64, 80), dtype=bool)
    fg[20:40, 30:50] = True
    dx0, dy0 = P.warp_field(64, 80, 5.0, 0.0, 0.0)
    assert np.abs(dx0).max() == 0 and np.abs(dy0).max() == 0
    np.testing.assert_array_equal(P.warp_background(img, fg, None, dx0, dy0), img)
    dx, dy = P.warp_field(64, 80, 5.0, 1.0, 0.5, seed=3)
    assert np.sqrt(dx ** 2 + dy ** 2).max() == pytest.approx(5.0, rel=1e-5)
    plate = np.zeros_like(img)
    out = P.warp_background(img, fg, plate, dx, dy, fg_dilate=2)
    big = P.dilate(fg, 2)
    np.testing.assert_array_equal(out[big], img[big])
    assert np.abs(out[~big].astype(int) - img[~big].astype(int)).mean() > 5


def test_specs_cover_protocol_and_pair_every_negative():
    cfg = load_variants_config()
    specs = enumerate_specs("robocasa_X_demo_0", "robot0_agentview_left", cfg, fixed_camera=True,
                            articulated=False, edited_negatives=True)
    ids = [s.ref_id for s in specs]
    assert len(ids) == len(set(ids))
    positives = {s.ref_id for s in specs if s.perturbation is None}
    assert len(positives) == 16                              # control + 5 families x 3 tiers
    kinds = {s.perturbation.kind for s in specs if s.perturbation}
    assert kinds == set(NEGATIVE_KINDS)
    for s in specs:
        row = manifest_row(s)
        if s.perturbation is not None:
            assert row["positive_id"] in positives
            assert s.edit_id == row["positive_id"].split("__")[2]
            assert any(v == "fail" for v in row["expected"]["groups"].values())
        else:
            assert all(v == "pass" for k, v in row["expected"]["groups"].items() if k != "edit")
    n_neg = sum(s.perturbation is not None for s in specs)
    assert n_neg == 2 * 34
    wrist = enumerate_specs("robocasa_X_demo_0", "robot0_eye_in_hand", cfg, fixed_camera=False,
                            articulated=True, edited_negatives=False)
    wk = {s.perturbation.kind for s in wrist if s.perturbation}
    assert "background_warp" not in wk and "object_replace" not in wk


def _toy_gt(T=6, K=4):
    rng = np.random.default_rng(0)
    rm = np.zeros((T, 32, 40), dtype=bool)
    rm[:, 5:15, 5:15] = True
    om = np.zeros((T, 32, 40), dtype=bool)
    om[:, 20:28, 25:35] = True
    return {
        "keypoints": rng.uniform(0, 40, size=(T, K, 2)).astype(np.float32),
        "keypoint_visible": np.ones((T, K), bool), "keypoint_names": np.array([f"k{i}" for i in range(K)]),
        "robot_mask": rm, "gripper_closed": np.zeros(T, bool), "gripper_aperture_m": np.full(T, 0.04, np.float32),
        "object_mask": om, "object_centroid": np.tile(np.array([29.5, 23.5], np.float32), (T, 1)),
        "contact": np.zeros(T, bool), "object_at_rest": np.ones(T, bool),
        "object_pos_world": np.zeros((T, 3), np.float32),
    }


def test_gt_roundtrip_and_isolation(tmp_path):
    gt = _toy_gt()
    assert set(GT_KEYS) <= set(gt)
    G.save_gt(tmp_path / "a" / "gt.npz", gt, width=40)
    back = G.load_gt(tmp_path / "a" / "gt.npz")
    for k in GT_KEYS:
        np.testing.assert_array_equal(back[k], gt[k])
    G.link_gt(tmp_path / "a" / "gt.npz", tmp_path / "b" / "gt.npz")
    np.testing.assert_array_equal(G.load_gt(tmp_path / "b" / "gt.npz")["robot_mask"], gt["robot_mask"])

    same = G.isolation_stats(gt, gt)
    assert G.changed_channels(same) == []
    # robot moved and now covers part of the object: object change is occlusion only
    moved = {k: np.array(v, copy=True) for k, v in gt.items()}
    moved["keypoints"][2:] += 6.0
    moved["robot_mask"][2:, 18:30, 22:30] = True
    moved["object_mask"][2:, 20:28, 25:30] = False
    v = G.isolation_verdict("ee_offset", G.isolation_stats(gt, moved))
    assert v["changed"] == ["robot", "object_occlusion_only"] and v["only_target_changed"]
    # object moved in 3D: flagged as object change; unexpected for an end-effector negative
    moved["object_pos_world"][3:, 0] += 0.05
    v = G.isolation_verdict("ee_offset", G.isolation_stats(gt, moved))
    assert "object" in v["unexpected"] and not v["only_target_changed"]


def test_full_occlusion_is_not_absence_and_far_keypoints_are_ignored():
    gt = _toy_gt()
    gt["object_present"] = np.ones(6, bool)
    hidden = {k: np.array(v, copy=True) for k, v in gt.items()}
    hidden["keypoints"][2:] += 6.0
    hidden["robot_mask"][2:, 18:30, 22:37] = True
    hidden["object_mask"][2:] = False                     # arm covers the whole object
    hidden["object_centroid"][2:] = np.nan
    hidden["keypoints"][:, 0] = gt["keypoints"][:, 0] + 2e9   # keypoint 0 at ~zero depth: projects far away
    gt["keypoints"][:, 0] += 1e9
    s = G.isolation_stats(gt, hidden)
    assert s["object_presence_changed_frames"] == 0 and s["robot_keypoint_shift_px_max"] < 10
    assert G.isolation_verdict("ee_offset", s)["only_target_changed"]
    deleted = {k: np.array(v, copy=True) for k, v in hidden.items()}
    deleted["object_present"][3:] = False
    assert G.isolation_stats(gt, deleted)["object_presence_changed_frames"] == 3


def test_small_background_change_with_moved_robot_is_shading():
    base = {"robot_keypoint_shift_px_max": 40.0, "robot_mask_iou_min": 0.5, "object_pos_shift_m_max": 0.0,
            "object_mask_iou_min": 1.0, "object_presence_changed_frames": 0, "gripper_aperture_diff_m_max": 0.0}
    assert G.isolation_verdict("ee_offset", dict(base, background_absdiff_max=2.2))["only_target_changed"]
    assert not G.isolation_verdict("ee_offset", dict(base, background_absdiff_max=9.0))["only_target_changed"]
    still = dict(base, robot_keypoint_shift_px_max=0.0, robot_mask_iou_min=1.0, background_absdiff_max=2.2)
    assert G.changed_channels(still) == ["background"]
    # wrist camera: keypoints leave the image, but the camera moved with the arm -> robot change
    wrist = dict(still, object_mask_iou_min=0.3, camera_center_shift_m_max=0.02)
    v = G.isolation_verdict("ee_offset", wrist, camera_moving=True)
    assert "robot" in v["changed"] and v["only_target_changed"]
    # fingers closing over the object only occlude it
    fingers = dict(still, background_absdiff_max=0.0, object_mask_iou_min=0.5, gripper_aperture_diff_m_max=0.01)
    assert G.isolation_verdict("gripper_mistime", fingers)["only_target_changed"]
    T = np.repeat(np.eye(4)[None], 3, 0)
    T2 = T.copy()
    T2[1, 0, 3] = 0.05
    assert abs(G.camera_center_shift(T, T2) - 0.05) < 1e-12


def _state_gt(T=5, H=8, W=8):
    g = {"keypoints": np.zeros((T, 2, 2), np.float32), "gripper_aperture_m": np.zeros((T, 2), np.float32),
         "object_pos_world": np.zeros((T, 3), np.float32), "object_present": np.ones(T, bool),
         "passive_pos_world": np.zeros((T, 1, 3), np.float32), "camera_T_C_W": np.repeat(np.eye(4)[None], T, 0),
         "robot_mask": np.zeros((T, H, W), bool), "object_mask": np.zeros((T, H, W), bool),
         "object_centroid": np.full((T, 2), np.nan, np.float32), "gripper_closed": np.zeros(T, bool),
         "contact": np.zeros(T, bool)}
    g["robot_mask"][:, :2, :2] = True
    return g


def test_render_leak_on_state_equal_frames_and_passive_shading():
    ref, var = _state_gt(), _state_gt()
    var["object_pos_world"][3:] += [0.1, 0, 0]          # object moves from frame 3
    assert G.state_equal_frames(ref, var).tolist() == [True, True, True, False, False]
    rgb = np.zeros((5, 8, 8, 3), np.uint8)
    moved = rgb.copy()
    moved[3:, 5:, 5:] = 200                             # its big ray-traced shadow on the background
    st = G.isolation_stats(ref, var, rgb, moved)
    assert st["static_frame_absdiff_max"] == 0.0 and st["passive_state_shift_m_max"] == 0.0
    assert st["background_changed_px_max"] > 0 and st["background_absdiff_max"] > G.SHADING_TOL
    v = G.isolation_verdict("object_move", st)
    assert "background_shading" in v["changed"] and v["only_target_changed"]
    leak = moved.copy()
    leak[0, 0, 7] = 255                                 # a changed render state shows on an unchanged frame
    v = G.isolation_verdict("object_move", G.isolation_stats(ref, var, rgb, leak))
    assert "render_leak" in v["unexpected"]
    # a passive object that moved in an object negative is not isolated; time warp retimes it legitimately
    var["passive_pos_world"][3:] += [0.05, 0, 0]
    st = G.isolation_stats(ref, var, rgb, moved)
    assert "passive" in G.isolation_verdict("object_move", st)["unexpected"]
    assert "passive" not in G.isolation_verdict("time_warp", st)["unexpected"]
    # small props add few changed pixels but a tiny mean: still a (clutter) background change
    big = _state_gt(H=64, W=64)
    rgb = np.zeros((5, 64, 64, 3), np.uint8)
    props = rgb.copy()
    props[:, 60:, 60:] = 120
    st = G.isolation_stats(big, big, rgb, props)
    assert st["background_absdiff_max"] < 1.0 and G.isolation_verdict("edit_clutter", dict(st, background_changed_px_max=31))["target_changed"]


def test_replace_primitive_choice():
    from manyworlds.bench.reference import robotwin_scene as RS

    cube = [(np.array([[-0.02, -0.02, 0], [0.02, 0.02, 0.05]]), None, None, None, None)]
    rod = [(np.array([[-0.1, -0.01, 0], [0.1, 0.01, 0.02]]), None, None, None, None)]
    assert RS._replace_object_geometry(cube)[0] == "box"
    kind, center, half, ax = RS._replace_object_geometry(rod)
    assert kind == "cylinder" and ax == 0 and np.allclose(center, [0, 0, 0.01]) and np.allclose(half, [0.1, 0.01, 0.01])


def _toy_states(T=21):
    from manyworlds.bench.reference.robotwin_scene import States

    t = np.linspace(0, 1, T)
    ang = np.pi / 2 * t
    q = np.stack([np.cos(ang / 2), np.zeros(T), np.zeros(T), np.sin(ang / 2)], 1)   # yaw 0 -> 90 deg
    actor = np.concatenate([np.stack([t, 2 * t, np.zeros(T)], 1), -q], 1)[:, None]     # sign-flipped quats
    return States([np.stack([t, -t, t ** 2], 1)], actor, [], np.zeros((T, 0, 7)), np.stack([1 - t, t], 1))


def test_robotwin_state_flatten_roundtrip_and_time_warp():
    from manyworlds.bench.reference import robotwin_scene as RS

    s = _toy_states()
    x, quat, layout = RS._flat(s)
    assert x.shape == (s.T, 3 + 7 + 2) and quat == [slice(6, 10)]
    back = RS._unflat(s, x, layout)
    for a, b in zip(back.robot_q + [back.actor_pose, back.grip_cmd], s.robot_q + [s.actor_pose, s.grip_cmd]):
        np.testing.assert_array_equal(a, b)
    tau = P.time_warp_map(s.T, 0.3)
    w = RS._unflat(s, P.resample_qpos(x, tau, quat), layout)
    np.testing.assert_allclose(np.linalg.norm(w.actor_pose[:, 0, 3:], axis=1), 1.0, atol=1e-9)
    np.testing.assert_allclose(w.actor_pose[[0, -1], 0, :3], s.actor_pose[[0, -1], 0, :3])
    mid = s.T // 2
    assert w.actor_pose[mid, 0, 0] > s.actor_pose[mid, 0, 0]          # s > 0 plays ahead early on
    assert s.copy().actor_pose is not s.actor_pose
