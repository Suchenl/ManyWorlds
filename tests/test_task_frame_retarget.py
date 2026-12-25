import numpy as np
import pytest

from manyworlds.retarget.task_frame import (
    IKConfig,
    RejectCode,
    TaskFrameTransform,
    action_limit_gate,
    joint_velocity_gate,
    make_se3,
    pose_error,
    rot_z,
    sequential_ik,
    so3_log,
    transform_delta_actions,
    validate_se3,
)


def _rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


LINKS = (0.4, 0.3, 0.2)


def planar_fk_jac(q):
    """3R planar arm about world z: pose of the tip and its 6xn [linear; angular] Jacobian."""
    angles = np.cumsum(q)
    pts = np.zeros((4, 3))
    for i, (a, l) in enumerate(zip(angles, LINKS)):
        pts[i + 1] = pts[i] + l * np.array([np.cos(a), np.sin(a), 0.0])
    J = np.zeros((6, 3))
    for i in range(3):
        J[:3, i] = np.cross([0, 0, 1.0], pts[3] - pts[i])
        J[5, i] = 1.0
    return make_se3(rot_z(angles[-1]), pts[3]), J


LIMITS = np.array([[-np.pi, np.pi]] * 3)


def test_so3_log_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        w = rng.normal(size=3)
        w *= rng.uniform(0, np.pi - 1e-3) / np.linalg.norm(w)
        assert np.allclose(so3_log(_rodrigues(w)), w, atol=1e-6)
    w = np.array([0.0, 0.0, np.pi])
    assert np.isclose(np.linalg.norm(so3_log(_rodrigues(w))), np.pi, atol=1e-6)


def test_validate_se3_rejects_bad_matrix():
    bad = np.eye(4)
    bad[:3, :3] *= 1.1
    with pytest.raises(ValueError):
        validate_se3(bad)
    with pytest.raises(ValueError):
        TaskFrameTransform(np.eye(4), np.zeros(3), provenance=" ")


def test_pivot_is_fixed_and_translation_is_pure():
    pivot = np.array([0.4, -0.8, 0.9])
    tf = TaskFrameTransform.planar(0.0, 0.0, np.deg2rad(30), pivot, "test")
    assert np.allclose(tf.apply_point(pivot), pivot)
    tr = TaskFrameTransform.planar(0.03, -0.02, 0.0, pivot, "test")
    P = make_se3(rot_z(0.3), np.array([1.0, 2.0, 3.0]))
    out = tr.apply_pose(P)
    assert np.allclose(out[:3, :3], P[:3, :3])
    assert np.allclose(out[:3, 3] - P[:3, 3], [0.03, -0.02, 0.0])


def test_delta_actions_follow_task_frame_motion():
    rng = np.random.default_rng(1)
    R_base = rot_z(np.pi)  # RoboCasa mobile base faces -x
    poses = [make_se3(_rodrigues(rng.normal(size=3) * 0.5), rng.normal(size=3)) for _ in range(6)]
    D = TaskFrameTransform.planar(0.05, 0.02, np.deg2rad(20), np.array([0.3, 0.1, 0.0]), "test").world_delta

    def base_deltas(ps):
        dp = [R_base.T @ (b[:3, 3] - a[:3, 3]) for a, b in zip(ps, ps[1:])]
        dr = [so3_log(R_base.T @ (b[:3, :3] @ a[:3, :3].T) @ R_base) for a, b in zip(ps, ps[1:])]
        return np.array(dp), np.array(dr)

    dp, dr = base_deltas(poses)
    dp_t, dr_t = base_deltas([D @ x for x in poses])
    got_p, got_r = transform_delta_actions(dp, dr, D[:3, :3], R_base)
    assert np.allclose(got_p, dp_t, atol=1e-9)
    assert np.allclose(got_r, dr_t, atol=1e-9)
    same_p, same_r = transform_delta_actions(dp, dr, np.eye(3), R_base)
    assert np.allclose(same_p, dp) and np.allclose(same_r, dr)


def test_sequential_ik_tracks_shifted_path():
    q_src = np.stack([np.linspace(0.2, 0.6, 20), np.linspace(0.8, 0.4, 20), np.linspace(-0.5, -0.2, 20)], 1)
    src = np.stack([planar_fk_jac(q)[0] for q in q_src])
    tf = TaskFrameTransform.planar(0.03, -0.02, 0.0, np.zeros(3), "test")
    targets = np.stack([tf.apply_pose(x) for x in src])
    res = sequential_ik(targets, q_src[0], planar_fk_jac, LIMITS, IKConfig(), q_posture=q_src)
    assert res.gate.passed
    assert res.pos_residual_m.max() < 1e-5 and res.rot_residual_rad.max() < 1e-4
    for q, T in zip(res.q, targets):
        ep, er = pose_error(T, planar_fk_jac(q)[0])
        assert np.linalg.norm(ep) < 1e-5


def test_unreachable_is_rejected_not_clipped():
    target = make_se3(rot_z(0.0), np.array([1.5, 0.0, 0.0]))  # beyond 0.9 m reach
    res = sequential_ik(target[None], np.array([0.1, 0.1, 0.1]), planar_fk_jac, LIMITS)
    assert not res.gate.passed and res.gate.code == RejectCode.IK_UNREACHABLE and res.gate.index == 0


def test_joint_limit_is_rejected_not_clipped():
    q_true = np.array([0.2, 0.9, 0.3])
    target = planar_fk_jac(q_true)[0]
    tight = LIMITS.copy()
    tight[1] = [-0.5, 0.5]
    res = sequential_ik(target[None], q_true, planar_fk_jac, tight)
    assert not res.gate.passed and res.gate.code == RejectCode.JOINT_LIMIT
    assert res.q[0][1] > 0.5  # the out-of-range solution is reported as-is


def test_velocity_and_action_gates():
    q = np.array([[0.0], [0.05], [0.3]])
    assert joint_velocity_gate(q, 0.05, np.array([2.0])).passed is False
    assert joint_velocity_gate(q[:2], 0.05, np.array([2.0])).passed
    a = np.array([[0.5, -1.0], [1.02, 0.0]])
    g = action_limit_gate(a)
    assert not g.passed and g.code == RejectCode.ACTION_LIMIT and g.index == 1
    assert action_limit_gate(a[:1]).passed
