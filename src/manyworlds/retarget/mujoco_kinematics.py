"""MuJoCo adapters for the task-frame retargeting contract.

All queries run on a private ``MjData`` of the simulator's own compiled model
(kinematics + collision detection via ``mj_forward``; no stepping), so FK, IK
and collision gates see exactly the geometry the simulator will execute.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _mj():
    import mujoco

    return mujoco


def site_pose(data, site_id: int) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(data.site_xmat[site_id]).reshape(3, 3)
    T[:3, 3] = data.site_xpos[site_id]
    return T


@dataclass
class SiteKinematics:
    """FK/Jacobian of one site w.r.t. a subset of hinge/slide joints."""

    model: object
    site: str
    joints: tuple[str, ...]

    def __post_init__(self) -> None:
        mj = _mj()
        self.data = mj.MjData(self.model)
        self.site_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_SITE, self.site)
        if self.site_id < 0:
            raise KeyError(self.site)
        jid = [mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, j) for j in self.joints]
        if min(jid) < 0:
            raise KeyError([j for j, i in zip(self.joints, jid) if i < 0])
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in jid])
        self.dadr = np.array([self.model.jnt_dofadr[j] for j in jid])
        self.limits = np.array([self.model.jnt_range[j] for j in jid], dtype=np.float64)
        self._jacp = np.zeros((3, self.model.nv))
        self._jacr = np.zeros((3, self.model.nv))

    def set_reference(self, qpos: np.ndarray) -> None:
        """Full-model qpos that fixes every joint outside ``joints`` (base, torso, objects)."""
        self.data.qpos[:] = qpos

    def fk(self, q: np.ndarray) -> np.ndarray:
        mj = _mj()
        self.data.qpos[self.qadr] = q
        mj.mj_kinematics(self.model, self.data)
        return site_pose(self.data, self.site_id)

    def fk_jac(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mj = _mj()
        self.data.qpos[self.qadr] = q
        mj.mj_kinematics(self.model, self.data)
        mj.mj_comPos(self.model, self.data)
        mj.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site_id)
        J = np.vstack([self._jacp[:, self.dadr], self._jacr[:, self.dadr]])
        return site_pose(self.data, self.site_id), J


def body_names(model) -> list[str]:
    mj = _mj()
    return [mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, i) or f"body{i}" for i in range(model.nbody)]


def penetrating_pairs(model, data, min_depth_m: float = 0.0) -> dict[tuple[str, str], float]:
    """Body-pair -> max penetration depth over active contacts deeper than ``min_depth_m``."""
    names = body_names(model)
    out: dict[tuple[str, str], float] = {}
    for c in data.contact[: data.ncon]:
        depth = -float(c.dist)
        if depth <= min_depth_m:
            continue
        a, b = names[model.geom_bodyid[c.geom1]], names[model.geom_bodyid[c.geom2]]
        key = (a, b) if a <= b else (b, a)
        out[key] = max(out.get(key, 0.0), depth)
    return out


def contacts_at(model, data, qpos: np.ndarray, min_depth_m: float) -> dict[tuple[str, str], float]:
    mj = _mj()
    data.qpos[:] = qpos
    mj.mj_forward(model, data)
    return penetrating_pairs(model, data, min_depth_m)


def new_penetrations(
    source: dict[tuple[str, str], float], target: dict[tuple[str, str], float], involving: set[str] | None = None
) -> dict[tuple[str, str], float]:
    """Target contacts absent from the source state at the same step (optionally
    restricted to pairs touching one of ``involving``). Pairs the demonstration
    itself makes (grasp, support, placement) are allowed."""
    out = {}
    for k, v in target.items():
        if k in source:
            continue
        if involving is not None and not (set(k) & involving):
            continue
        out[k] = v
    return out


def support_below(model, data, point: np.ndarray, exclude_body: int, max_dist: float = 0.5) -> tuple[str | None, float]:
    """(body name, distance) of the first geom hit by a ray cast straight down from ``point``."""
    mj = _mj()
    geomid = np.array([-1], dtype=np.int32)
    dist = mj.mj_ray(model, data, np.asarray(point, dtype=np.float64), np.array([0.0, 0.0, -1.0]),
                     None, 1, exclude_body, geomid)
    if geomid[0] < 0 or dist < 0 or dist > max_dist:
        return None, float(dist)
    return body_names(model)[model.geom_bodyid[geomid[0]]], float(dist)
