"""Occlusion-aware keypoint visibility for simulator sources (RoboCasa, RoboTwin).

W4's ``gt.npz["keypoint_visible"]`` counts a keypoint as visible whenever any robot pixel is within
2 px, so a link hidden behind another link still counts. Here:

- RoboTwin (raw W4 depth, no link-id map): visible iff in frame, in front of the camera and the rendered
  depth around the pixel is not closer than the keypoint depth minus ``TOL_M``.
- RoboCasa (re-rendered segmentation): visible iff a pixel near the projection belongs to the
  keypoint's own body, its parent or a child.

Results go to a per-source sidecar ``keypoint_visible.json``; W4's files are not modified.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TOL_M = 0.06        # link frames sit inside their link; larger links (UR5) are ~6 cm in radius
WINDOW = 1           # half-size of the depth max-pool window, px at the rendered resolution
SIDECAR = "keypoint_visible.json"
METHOD = ("sim depth test: visible iff in frame, camera z > 0 and max rendered depth in a "
          f"{2 * WINDOW + 1}x{2 * WINDOW + 1} window >= keypoint camera depth - {TOL_M} m")


def project_cv(points_w: np.ndarray, K: np.ndarray, T_cw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pc = points_w @ T_cw[:3, :3].T + T_cw[:3, 3]
    z = pc[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.stack([K[0, 0] * pc[..., 0] / z + K[0, 2], K[1, 1] * pc[..., 1] / z + K[1, 2]], -1)
    return uv, z


def depth_visibility(kp_world: np.ndarray, K: np.ndarray, T_cw: np.ndarray, depth: np.ndarray,
                     native_hw: tuple[int, int], tol_m: float = TOL_M, window: int = WINDOW) -> np.ndarray:
    """kp_world (T, J, 3); K (T, 3, 3) / T_cw (T, 4, 4) at the native resolution; depth (T, h, w) metres,
    possibly rendered at a lower resolution than ``native_hw``. Returns (T, J) bool."""
    from scipy.ndimage import maximum_filter

    n = min(len(kp_world), len(depth))
    H, W = native_hw
    h, w = depth.shape[1:3]
    vis = np.zeros(kp_world.shape[:2], bool)
    for t in range(n):
        uv, z = project_cv(kp_world[t], K[t], T_cw[t])
        x = np.floor(uv[:, 0] * w / W).astype(int)
        y = np.floor(uv[:, 1] * h / H).astype(int)
        ok = np.isfinite(uv).all(-1) & (z > 1e-3) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        dmax = maximum_filter(depth[t], size=2 * window + 1, mode="nearest")
        vis[t, ok] = dmax[y[ok], x[ok]] >= z[ok] - tol_m
    return vis


def write_sidecar(source_dir: Path, visible: np.ndarray, names, render_hw: tuple[int, int], method: str = METHOD,
                  extra: dict | None = None) -> dict:
    rec = {
        "source_id": source_dir.name,
        "method": method,
        "render_hw": list(render_hw),
        "names": [str(n) for n in names],
        "fraction": float(visible.mean()),
        "per_keypoint_fraction": [round(float(v), 4) for v in visible.mean(0)],
        "visible": ["".join("1" if b else "0" for b in row) for row in visible],
        **(extra or {}),
    }
    (source_dir / SIDECAR).write_text(json.dumps(rec))
    return rec


def load_sidecar(source_dir: Path) -> np.ndarray | None:
    p = Path(source_dir) / SIDECAR
    if not p.exists():
        return None
    rows = json.loads(p.read_text())["visible"]
    return np.array([[c == "1" for c in r] for r in rows], bool)


SEG_WINDOW = 2
SEG_METHOD = ("sim segmentation test: visible iff in frame, camera z > 0 and a pixel in a "
              f"{2 * SEG_WINDOW + 1}x{2 * SEG_WINDOW + 1} window belongs to the keypoint's body, its parent or a child")


def robocasa_visibility(states_file: Path, cams: dict[str, dict], body_names: list[str], size: int) -> dict[str, np.ndarray]:
    """Per-body segmentation visibility for a RoboCasa episode re-rendered from its cached states
    (same reset / camera sequence as W4's export). The depth test is not usable here: Panda link
    frames sit up to ~6 cm inside their links. ``cams`` {mujoco camera: {"K", "T_cw", "kp_world",
    "hw"}} at the native resolution; returns {camera: (T, J) bool}. Needs the robocasa env + EGL."""
    import gzip

    import mujoco
    import robocasa  # noqa: F401
    import robosuite

    from ..sources.robocasa import _apply_cam_configs, _reset_to

    ep_dir = Path(states_file).parent
    n = max(len(c["kp_world"]) for c in cams.values())
    states = np.load(ep_dir / "states.npz")["states"][:n]
    model_xml = gzip.open(ep_dir / "model.xml.gz").read().decode()
    ep_meta = json.loads((ep_dir / "ep_meta.json").read_text())
    env_meta = json.loads((ep_dir / "dataset_meta.json").read_text())["env_args"]
    kw = dict(env_meta["env_kwargs"], env_name=env_meta["env_name"], has_renderer=False, renderer="mjviewer",
              has_offscreen_renderer=True, use_camera_obs=False)
    env = robosuite.make(**kw)
    try:
        _reset_to(env, model_xml, ep_meta, states[0])
        _apply_cam_configs(env.sim, ep_meta.get("cam_configs", {}))
        sim = env.sim
        m = sim.model._model
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, size)
        m.vis.global_.offheight = max(m.vis.global_.offheight, size)
        kp_b = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in body_names])
        parent = np.asarray(m.body_parentid)
        allowed = [np.unique(np.r_[b, parent[b], np.nonzero(parent == b)[0]]) for b in kp_b]
        geom_body = np.r_[np.asarray(m.geom_bodyid), -1]
        GEOM = int(mujoco.mjtObj.mjOBJ_GEOM)
        out = {c: np.zeros((len(v["kp_world"]), len(body_names)), bool) for c, v in cams.items()}
        r = SEG_WINDOW
        for t in range(len(states)):
            sim.set_state_from_flattened(states[t])
            sim.forward()
            for c, v in cams.items():
                if t >= len(v["kp_world"]):
                    continue
                seg = sim.render(width=size, height=size, camera_name=c, segmentation=True)[::-1]
                gid = np.where(seg[..., 0] == GEOM, seg[..., 1], -1)
                owner = geom_body[gid]
                H, W = v["hw"]
                uv, z = project_cv(v["kp_world"][t], v["K"][t], v["T_cw"][t])
                x = np.floor(uv[:, 0] * size / W).astype(int)
                y = np.floor(uv[:, 1] * size / H).astype(int)
                ok = np.isfinite(uv).all(-1) & (z > 1e-3) & (x >= 0) & (x < size) & (y >= 0) & (y < size)
                for j in np.nonzero(ok)[0]:
                    win = owner[max(0, y[j] - r): y[j] + r + 1, max(0, x[j] - r): x[j] + r + 1]
                    out[c][t, j] = bool(np.isin(win, allowed[j]).any())
        return out
    finally:
        env.close()
