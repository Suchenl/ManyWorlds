"""gt.npz I/O (bench.schema.GT_KEYS) and factor-isolation statistics between two renders."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..schema import GT_KEYS
from .perturb import dilate

MASK_KEYS = ("robot_mask", "object_mask")


def pack_masks(m: np.ndarray) -> np.ndarray:
    return np.packbits(np.asarray(m, dtype=bool), axis=-1)


def unpack_masks(packed: np.ndarray, width: int) -> np.ndarray:
    return np.unpackbits(packed, axis=-1, count=width).astype(bool)


def save_gt(path: str | Path, gt: dict, *, width: int) -> None:
    """Write every GT_KEYS entry (masks packed on the last axis, ``masks_packed_width`` records W)
    plus any extra arrays in ``gt``."""
    missing = [k for k in GT_KEYS if k not in gt]
    if missing:
        raise KeyError(f"gt missing {missing}")
    out = {}
    for k, v in gt.items():
        out[k] = pack_masks(v) if k in MASK_KEYS else np.asarray(v)
    out["masks_packed_width"] = np.int32(width)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)


def load_gt(path: str | Path) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    if "masks_packed_width" in d:
        w = int(d.pop("masks_packed_width"))
        for k in MASK_KEYS:
            d[k] = unpack_masks(d[k], w)
    return d


def link_gt(target: str | Path, link: str | Path) -> None:
    """Relative symlink ``link`` -> ``target`` (negatives share their positive's ground truth)."""
    link, target = Path(link), Path(target)
    link.parent.mkdir(parents=True, exist_ok=True)
    rel = os.path.relpath(target, link.parent)
    if link.is_symlink() or link.exists():
        if link.is_symlink() and os.readlink(link) == rel:
            return
        link.unlink()
    link.symlink_to(rel)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def camera_center_shift(T_ref: np.ndarray, T_var: np.ndarray) -> float:
    """Max distance between the camera centres of two (T, 4, 4) world-to-camera sequences."""
    c_ref = np.linalg.inv(np.asarray(T_ref, np.float64))[:, :3, 3]
    c_var = np.linalg.inv(np.asarray(T_var, np.float64))[:, :3, 3]
    return float(np.linalg.norm(c_ref - c_var, axis=1).max()) if len(c_ref) else 0.0


def _same(a, b, tol: float) -> np.ndarray:
    """Per-frame: every entry equal within ``tol`` (NaN matches NaN only)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    na, nb = np.isnan(a), np.isnan(b)
    close = np.abs(np.where(na | nb, 0.0, a - b)) <= tol
    return ((na == nb) & close).all(1)


def state_equal_frames(ref: dict, var: dict, T: int | None = None) -> np.ndarray:
    """Frames whose recorded scene state (robot, gripper, object, passive objects, camera) is identical
    in both ground truths. Deterministic renders of such frames must be pixel-identical unless the
    render state itself differs."""
    if T is None:
        T = min(len(ref["keypoints"]), len(var["keypoints"]))
    eq = _same(ref["keypoints"][:T], var["keypoints"][:T], 1e-3)
    eq &= _same(ref["gripper_aperture_m"][:T], var["gripper_aperture_m"][:T], 1e-6)
    for k, tol in (("object_pos_world", 1e-6), ("ee_pos_world", 1e-6), ("object_present", 0),
                   ("passive_pos_world", 1e-6)):
        if k in ref and k in var and np.shape(ref[k])[1:] == np.shape(var[k])[1:]:
            eq &= _same(ref[k][:T], var[k][:T], tol)
    if "camera_T_C_W" in ref and "camera_T_C_W" in var:
        eq &= _same(ref["camera_T_C_W"][:T], var["camera_T_C_W"][:T], 1e-6)
    return eq


def isolation_stats(ref: dict, var: dict, ref_rgb: np.ndarray | None = None, var_rgb: np.ndarray | None = None,
                    bg_dilate: int = 6) -> dict:
    """Which factors differ between the realized ground truth / frames of a positive (``ref``)
    and a variant (``var``). Pixel quantities in px, apertures in m, RGB diffs in uint8 levels."""
    T = min(len(ref["keypoints"]), len(var["keypoints"]))
    H, W = np.shape(ref["robot_mask"])[-2:]
    kp = np.linalg.norm(ref["keypoints"][:T] - var["keypoints"][:T], axis=-1)
    near = np.ones(kp.shape, dtype=bool)
    for g in (ref, var):   # projections of points at ~zero depth (wrist camera) are meaningless
        u, v = g["keypoints"][:T, :, 0], g["keypoints"][:T, :, 1]
        near &= (u > -W) & (u < 2 * W) & (v > -H) & (v < 2 * H)
    kp = np.where(np.isfinite(kp) & near, kp, 0.0)
    r_iou = np.array([_iou(ref["robot_mask"][t], var["robot_mask"][t]) for t in range(T)])
    o_iou = np.array([_iou(ref["object_mask"][t], var["object_mask"][t]) for t in range(T)])
    oc = np.linalg.norm(ref["object_centroid"][:T] - var["object_centroid"][:T], axis=-1)
    oc_both = np.isfinite(oc)
    if "object_present" in ref and "object_present" in var:   # state, not visibility (occlusion is not absence)
        presence_changed = int((np.asarray(ref["object_present"][:T]) != np.asarray(var["object_present"][:T])).sum())
    else:
        presence_changed = int((np.isfinite(ref["object_centroid"][:T, 0]) != np.isfinite(var["object_centroid"][:T, 0])).sum())
    area_r = ref["object_mask"][:T].sum((1, 2)).astype(float)
    area_v = var["object_mask"][:T].sum((1, 2)).astype(float)
    ok = (area_r > 20) & (area_v > 20)
    ratio = area_v[ok] / area_r[ok] if ok.any() else np.array([1.0])
    ap = np.abs(np.asarray(ref["gripper_aperture_m"][:T], float) - np.asarray(var["gripper_aperture_m"][:T], float))
    op = np.linalg.norm(np.asarray(ref["object_pos_world"][:T], float) - np.asarray(var["object_pos_world"][:T], float), axis=-1)
    out = {
        "object_pos_shift_m_max": float(op.max()),
        "robot_keypoint_shift_px_max": float(kp.max()),
        "robot_keypoint_shift_px_mean": float(kp.mean()),
        "end_effector_shift_px_max": float(kp[:, -2:].max()) if kp.shape[1] >= 2 else float(kp.max()),
        "robot_mask_iou_min": float(r_iou.min()),
        "robot_mask_iou_mean": float(r_iou.mean()),
        "gripper_aperture_diff_m_max": float(np.nanmax(ap)) if ap.size else 0.0,
        "gripper_closed_diff_frames": int((np.asarray(ref["gripper_closed"][:T]) != np.asarray(var["gripper_closed"][:T])).sum()),
        "object_centroid_shift_px_max": float(oc[oc_both].max()) if oc_both.any() else 0.0,
        "object_presence_changed_frames": presence_changed,
        "object_mask_iou_min": float(o_iou.min()),
        "object_mask_iou_mean": float(o_iou.mean()),
        "object_area_ratio_min": float(ratio.min()),
        "object_area_ratio_max": float(ratio.max()),
        "contact_diff_frames": int((np.asarray(ref["contact"][:T]) != np.asarray(var["contact"][:T])).sum()),
    }
    if "camera_T_C_W" in ref and "camera_T_C_W" in var:
        out["camera_center_shift_m_max"] = camera_center_shift(ref["camera_T_C_W"][:T], var["camera_T_C_W"][:T])
    if "passive_pos_world" in ref and "passive_pos_world" in var \
            and np.shape(ref["passive_pos_world"])[1:] == np.shape(var["passive_pos_world"])[1:]:
        pp = np.linalg.norm(np.asarray(ref["passive_pos_world"][:T], float) - np.asarray(var["passive_pos_world"][:T], float), axis=-1)
        out["passive_state_shift_m_max"] = float(np.nanmax(pp)) if pp.size else 0.0
    eq = state_equal_frames(ref, var, T)
    out["state_equal_frames"] = int(eq.sum())
    if ref_rgb is not None and var_rgb is not None:
        bg_diff, bg_px, rob_diff, static, first = [], [], [], [0.0], None
        for t in range(T):
            fg = dilate(ref["robot_mask"][t] | ref["object_mask"][t] | var["robot_mask"][t] | var["object_mask"][t], bg_dilate)
            d = np.abs(ref_rgb[t].astype(np.int16) - var_rgb[t].astype(np.int16)).mean(-1)
            bg_diff.append(float(d[~fg].mean()) if (~fg).any() else 0.0)
            bg_px.append(int((d[~fg] > BG_PIX_LEVEL).sum()))
            both = ref["robot_mask"][t] & var["robot_mask"][t]
            if both.any():
                rob_diff.append(float(d[both].mean()))
            if eq[t]:
                static.append(float(d.mean()))
            if t == 0:
                first = float(d.mean())
        out["background_absdiff_mean"] = float(np.mean(bg_diff))
        out["background_absdiff_max"] = float(np.max(bg_diff))
        out["background_changed_px_max"] = int(np.max(bg_px))
        out["robot_rgb_absdiff_mean"] = float(np.mean(rob_diff)) if rob_diff else 0.0
        out["static_frame_absdiff_max"] = float(np.max(static))
        out["first_frame_absdiff"] = first
    return out


# Isolation channels. Robot and object *state* channels are occlusion-independent (projected
# 3D keypoints, 3D object position, object presence); mask channels only count as a change of
# that entity when the other entity did not move (otherwise it is re-occlusion).
UNCHANGED_TOL = {
    "robot_keypoint_shift_px_max": 0.5,
    "robot_mask_iou_min": 0.98,
    "gripper_aperture_diff_m_max": 1e-4,
    "object_pos_shift_m_max": 1e-4,
    "object_mask_iou_min": 0.98,
    "object_presence_changed_frames": 0,
    "background_absdiff_max": 1.0,
    "camera_center_shift_m_max": 1e-4,
    "background_changed_px_max": 30,
    "passive_state_shift_m_max": 1e-4,
    "static_frame_absdiff_max": 1.0,
}
ROBOT_APPEARANCE_TOL = 2.0
SHADING_TOL = 4.0
BG_PIX_LEVEL = 24      # a background pixel "changed" (above video-codec / sampling noise)
ALLOWED = {
    "ee_offset": ("robot",),
    "time_warp": ("robot", "gripper", "object", "passive"),   # the whole scene is retimed
    "gripper_mistime": ("robot", "gripper"),  # finger links are part of the robot mask
    "object_delete": ("object",),
    "object_move": ("object",),
    "object_left_behind": ("object",),
    "object_replace": ("object",),
    "object_slide": ("object",),
    "object_scale": ("object",),
    "background_warp": ("background",),
}


def _over(stats: dict, k: str) -> bool:
    if k not in stats:
        return False
    v, tol = stats[k], UNCHANGED_TOL[k]
    return v < tol if k.endswith("iou_min") else v > tol


def changed_channels(stats: dict) -> list[str]:
    # a robot-mounted camera that moved means the robot moved (every image channel changes with it)
    robot_state = _over(stats, "robot_keypoint_shift_px_max") or _over(stats, "camera_center_shift_m_max")
    gripper = _over(stats, "gripper_aperture_diff_m_max")
    robot_moved = robot_state or gripper          # fingers occlude too
    object_state = _over(stats, "object_pos_shift_m_max") or _over(stats, "object_presence_changed_frames")
    robot_mask, object_mask = _over(stats, "robot_mask_iou_min"), _over(stats, "object_mask_iou_min")
    out = []
    if robot_state or (robot_mask and not object_state and not object_mask):
        out.append("robot")
    elif robot_mask:
        out.append("robot_occlusion_only")
    if object_state or (object_mask and not robot_moved):
        out.append("object")
    elif object_mask:
        out.append("object_occlusion_only")
    if gripper:
        out.append("gripper")
    passive = _over(stats, "passive_state_shift_m_max")
    if passive:
        out.append("passive")
    if _over(stats, "background_absdiff_max") or _over(stats, "background_changed_px_max"):
        # a moved robot / object moves its own shadows and inter-reflections on the background.
        # With every non-target entity's state recorded (passive_state_shift_m_max) and render-state
        # leaks caught on state-equal frames, any background change of a moved scene is shading.
        movers = robot_moved or object_state or passive
        if "passive_state_shift_m_max" in stats and "static_frame_absdiff_max" in stats:
            shading = movers
        else:
            shading = movers and stats.get("background_absdiff_max", 0.0) <= SHADING_TOL
        out.append("background_shading" if shading else "background")
    if not robot_state and stats.get("robot_rgb_absdiff_mean", 0.0) > ROBOT_APPEARANCE_TOL:
        out.append("robot_appearance")
    if _over(stats, "static_frame_absdiff_max"):
        out.append("render_leak")    # identical scene state rendered differently
    return out


def isolation_verdict(kind: str, stats: dict, camera_moving: bool = False) -> dict:
    """``kind`` is a negative kind, or ``edit_<family>`` for an edit positive vs the control."""
    ch = changed_channels(stats)
    tolerated = {"robot_occlusion_only", "object_occlusion_only", "background_shading"}
    if kind.startswith("edit_"):
        # appearance only: robot/object state must not move; clutter may only occlude.
        allowed = {"robot_appearance"} if kind == "edit_robot_appearance" else {"background"}
        tolerated |= {"robot_appearance", "background", "render_leak"}   # the edit is a render change
    elif kind == "background_warp":
        allowed = set(ALLOWED[kind])
        tolerated |= {"robot_appearance", "render_leak"}   # an image-space warp of every frame
    else:
        allowed = set(ALLOWED.get(kind, ()))
        tolerated.add("robot_appearance")   # shading / reflections of a changed scene on the robot
        if kind in ("object_replace", "object_scale"):
            tolerated.add("render_leak")    # object shape is not part of the recorded state
            # a new shape casts a new shadow: local pixel changes, not a global scene change
            if stats.get("background_absdiff_mean", 0.0) <= SHADING_TOL:
                tolerated.add("background")
    # A wrist camera rides on the robot: any robot change moves the whole image.
    if camera_moving and "robot" in ch:
        tolerated.add("background")
    unexpected = [c for c in ch if c not in allowed and c not in tolerated]
    target_changed = bool(set(ch) & allowed)
    return {"changed": ch, "unexpected": unexpected, "target_changed": target_changed,
            "only_target_changed": target_changed and not unexpected}
