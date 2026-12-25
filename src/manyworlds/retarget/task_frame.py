"""Explicit task-frame SE(3) transforms and warm-started sequential IK.

Contract (after UniRobo-joint ``unirobo.retarget.core``): source q -> source FK
-> explicit task-frame SE(3) -> sequential target IK -> hard gates. A sample that
fails a gate is rejected with a typed code; nothing is clipped into range.

Everything here is pure numpy; simulators enter only through the ``fk_jac``
callable (q -> (4x4 pose, 6xn [linear; angular] world Jacobian)).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

import numpy as np


class RejectCode(str, Enum):
    INVALID_TRANSFORM = "invalid_transform"
    IK_UNREACHABLE = "ik_unreachable"
    JOINT_LIMIT = "joint_limit"
    JOINT_VELOCITY = "joint_velocity"
    ACTION_LIMIT = "action_limit"
    COLLISION = "collision"
    WORKSPACE = "workspace"


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    code: RejectCode | None = None
    index: int | None = None
    detail: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "gate": self.name,
            "passed": self.passed,
            "reject_code": self.code.value if self.code else None,
            "first_bad_index": self.index,
            **self.detail,
        }


def validate_se3(T: np.ndarray, name: str = "transform") -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError(f"{name} must be a finite 4x4 matrix")
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-9):
        raise ValueError(f"{name} has an invalid homogeneous row")
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-6) or np.linalg.det(R) < 0:
        raise ValueError(f"{name} rotation is not a proper rotation")
    return T


def rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def make_se3(R: np.ndarray | None = None, t: np.ndarray | None = None) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return T


def so3_log(R: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle) of a rotation matrix, angle in [0, pi]."""
    R = np.asarray(R, dtype=np.float64)
    cos = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    angle = float(np.arccos(cos))
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if angle < 1e-7:
        return 0.5 * w
    if np.pi - angle < 1e-4:
        # near pi: axis from the symmetric part
        B = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(B), 0.0, None))
        k = int(np.argmax(axis))
        axis[:] = B[k] / max(axis[k], 1e-12)
        axis /= np.linalg.norm(axis)
        if np.dot(axis, w) < 0:
            axis = -axis
        return axis * angle
    return w * (angle / (2.0 * np.sin(angle)))


def pose_error(target: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World-frame (position error, rotation-vector error) taking current -> target."""
    return target[:3, 3] - current[:3, 3], so3_log(target[:3, :3] @ current[:3, :3].T)


@dataclass(frozen=True)
class TaskFrameTransform:
    """Rigid motion ``delta`` of the task frame, expressed about ``pivot`` (world).

    ``world_delta = P @ delta @ P^-1`` with ``P`` = translation to the pivot, so a
    yaw rotates the task about the task-object origin rather than the world origin.
    """

    delta: np.ndarray
    pivot: np.ndarray
    provenance: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "delta", validate_se3(self.delta, "delta"))
        pivot = np.asarray(self.pivot, dtype=np.float64).reshape(3)
        if not np.isfinite(pivot).all():
            raise ValueError("pivot must be finite")
        object.__setattr__(self, "pivot", pivot)
        if not self.provenance.strip():
            raise ValueError("transform provenance must be explicit")

    @classmethod
    def planar(cls, dx: float, dy: float, yaw: float, pivot, provenance: str) -> "TaskFrameTransform":
        return cls(make_se3(rot_z(yaw), np.array([dx, dy, 0.0])), np.asarray(pivot), provenance)

    @property
    def world_delta(self) -> np.ndarray:
        P = make_se3(t=self.pivot)
        Pinv = make_se3(t=-self.pivot)
        return P @ self.delta @ Pinv

    def apply_pose(self, world_pose: np.ndarray) -> np.ndarray:
        return self.world_delta @ np.asarray(world_pose, dtype=np.float64)

    def apply_point(self, p: np.ndarray) -> np.ndarray:
        W = self.world_delta
        return W[:3, :3] @ np.asarray(p, dtype=np.float64) + W[:3, 3]

    def as_dict(self) -> dict:
        return {
            "delta": self.delta.tolist(),
            "pivot_world": self.pivot.tolist(),
            "world_delta": self.world_delta.tolist(),
            "translation_m": self.delta[:3, 3].tolist(),
            "rotation_vector_rad": so3_log(self.delta[:3, :3]).tolist(),
            "provenance": self.provenance,
        }


def transform_delta_actions(
    delta_pos: np.ndarray, delta_rot: np.ndarray, R_world_delta: np.ndarray, R_world_base: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map base-frame end-effector delta commands under a world task-frame motion.

    If every EE pose is left-multiplied by ``D = (R_d, t_d)`` in the world, the
    per-step translation and the left-multiplied rotation-vector increments rotate
    by ``R_d``. In a controller frame with world orientation ``R_b`` the map is
    ``R_b^T R_d R_b``; translations of the task frame leave the deltas unchanged.
    """
    A = R_world_base.T @ R_world_delta @ R_world_base
    return np.asarray(delta_pos) @ A.T, np.asarray(delta_rot) @ A.T


@dataclass(frozen=True)
class IKConfig:
    max_iters: int = 200
    damping: float = 1e-3
    tol_pos_m: float = 1e-5
    tol_rot_rad: float = 1e-4
    max_step_rad: float = 0.2
    posture_gain: float = 0.1
    accept_pos_m: float = 2e-3
    accept_rot_rad: float = 2e-2


def solve_ik(
    target: np.ndarray,
    q0: np.ndarray,
    fk_jac: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    cfg: IKConfig = IKConfig(),
    q_posture: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float, int]:
    """Damped-least-squares IK (no joint clipping); optional null-space posture pull.

    Returns (q, position residual m, rotation residual rad, iterations)."""
    q = np.asarray(q0, dtype=np.float64).copy()
    it = 0
    for it in range(1, cfg.max_iters + 1):
        pose, J = fk_jac(q)
        ep, er = pose_error(target, pose)
        if np.linalg.norm(ep) < cfg.tol_pos_m and np.linalg.norm(er) < cfg.tol_rot_rad:
            break
        e = np.concatenate([ep, er])
        JJt = J @ J.T + (cfg.damping**2) * np.eye(6)
        J_pinv = J.T @ np.linalg.inv(JJt)
        dq = J_pinv @ e
        if q_posture is not None and cfg.posture_gain > 0:
            N = np.eye(len(q)) - J_pinv @ J
            dq += N @ (cfg.posture_gain * (np.asarray(q_posture) - q))
        n = np.max(np.abs(dq))
        if n > cfg.max_step_rad:
            dq *= cfg.max_step_rad / n
        q += dq
    pose, _ = fk_jac(q)
    ep, er = pose_error(target, pose)
    return q, float(np.linalg.norm(ep)), float(np.linalg.norm(er)), it


@dataclass(frozen=True)
class SequentialIKResult:
    q: np.ndarray
    pos_residual_m: np.ndarray
    rot_residual_rad: np.ndarray
    iterations: np.ndarray
    gate: GateResult


def sequential_ik(
    targets: np.ndarray,
    q_init: np.ndarray,
    fk_jac: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    joint_limits: np.ndarray,
    cfg: IKConfig = IKConfig(),
    q_posture: np.ndarray | None = None,
    before_step: Callable[[int], None] | None = None,
) -> SequentialIKResult:
    """Warm-started IK over a pose sequence; the full residual trace is kept and the
    gate reports the first waypoint violating reachability or a joint limit.
    ``before_step(i)`` may update joints the IK does not solve for (e.g. a base)."""
    limits = np.asarray(joint_limits, dtype=np.float64)
    prev = np.asarray(q_init, dtype=np.float64)
    qs, rp, rr, its = [], [], [], []
    first_bad: tuple[RejectCode, int, dict] | None = None
    for i, T in enumerate(np.asarray(targets)):
        if before_step is not None:
            before_step(i)
        posture = None if q_posture is None else q_posture[i]
        q, ep, er, it = solve_ik(T, prev, fk_jac, cfg, posture)
        qs.append(q), rp.append(ep), rr.append(er), its.append(it)
        if first_bad is None:
            if ep > cfg.accept_pos_m or er > cfg.accept_rot_rad:
                first_bad = (RejectCode.IK_UNREACHABLE, i, {"pos_residual_m": ep, "rot_residual_rad": er})
            else:
                low = q < limits[:, 0] - 1e-9
                high = q > limits[:, 1] + 1e-9
                if low.any() or high.any():
                    j = int(np.flatnonzero(low | high)[0])
                    first_bad = (RejectCode.JOINT_LIMIT, i, {"joint": j, "q": float(q[j]), "limit": limits[j].tolist()})
        prev = q
    rp_a, rr_a = np.asarray(rp), np.asarray(rr)
    summary = {
        "max_pos_residual_m": float(rp_a.max()),
        "max_rot_residual_rad": float(rr_a.max()),
        "accept_pos_m": cfg.accept_pos_m,
        "accept_rot_rad": cfg.accept_rot_rad,
        "clipping": "forbidden",
    }
    if first_bad is None:
        gate = GateResult("ik_reachability_and_joint_limits", True, detail=summary)
    else:
        code, i, extra = first_bad
        gate = GateResult("ik_reachability_and_joint_limits", False, code, i, {**summary, **extra})
    return SequentialIKResult(np.asarray(qs), rp_a, rr_a, np.asarray(its), gate)


def joint_velocity_gate(q: np.ndarray, dt: float, max_velocity: np.ndarray) -> GateResult:
    qd = np.diff(np.asarray(q), axis=0) / dt
    ratio = np.abs(qd) / np.asarray(max_velocity)[None]
    worst = float(ratio.max()) if ratio.size else 0.0
    detail = {"max_velocity_ratio": worst, "dt_s": dt, "retiming": "identity (source control rate kept)"}
    if worst > 1.0:
        i, j = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
        return GateResult("joint_velocity", False, RejectCode.JOINT_VELOCITY, int(i), {**detail, "joint": int(j)})
    return GateResult("joint_velocity", True, detail=detail)


def action_limit_gate(actions: np.ndarray, low: float = -1.0, high: float = 1.0, tol: float = 1e-6) -> GateResult:
    a = np.asarray(actions)
    bad = (a < low - tol) | (a > high + tol)
    detail = {"max_abs": float(np.abs(a).max()) if a.size else 0.0, "limit": [low, high], "clipping": "forbidden"}
    if bad.any():
        i = int(np.flatnonzero(bad.any(axis=1))[0])
        return GateResult("action_limit", False, RejectCode.ACTION_LIMIT, i, {**detail, "n_bad_steps": int(bad.any(axis=1).sum())})
    return GateResult("action_limit", True, detail=detail)
