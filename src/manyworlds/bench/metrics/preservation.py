"""Preservation and tracking-based physics metrics (docs/evaluation_protocol.md sections 1, 2, 4).

Pure numpy/scipy. Coordinates are (x, y) pixels; distances are normalized by the image diagonal D.
Inputs are ground truth from gt.npz (see bench.schema.GT_KEYS) and tracker/segmenter outputs on the
generated video, never the source appearance.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import (
    BG_DRIFT,
    CONTACT_F1,
    CONTACT_F1_VS_SRC,
    EE_DTW,
    EE_MEAN_ERR,
    GRIPPER_EVENT_MISS,
    GRIPPER_MIN_SEPARABILITY,
    GRIPPER_PHASE_ACC,
    GRIPPER_TIMING_ERR,
    OBJ_BBOX_IOU_NORM,
    OBJ_PRESENCE,
    OBJ_PRESENCE_SWAP,
    OBJ_REST_DISP,
    OBJ_SCALE_RATIO,
    OBJ_SHAPE_ERR,
    OBJ_TRAJ_ERR,
    PCK_KEYS,
    PCK_MIN_CEILING,
    PCK_NORM_KEYS,
    PCK_THRESHOLDS,
    ROBOT_CONTOUR_DIST,
    ROBOT_MASK_IOU,
    ROBOT_MASK_IOU_TEXT,
)

GRIPPER_KEYS = (GRIPPER_PHASE_ACC, GRIPPER_TIMING_ERR, GRIPPER_EVENT_MISS)

CONTACT_F1_GRIPPER = "contact_f1_gripper"  # appendix: contact gated on a read gripper state
MIN_EVENT_FRAMES = 3
PRESENCE_IOU = 0.1
CONTACT_RADIUS_SCALE = 1.1
BG_GRID = 16


def diagonal(height: int, width: int) -> float:
    return float(np.hypot(height, width))


def gt_diagonal(gt: dict) -> float:
    """Pixel normaliser; ``gt["frame_diag"]`` keeps the full-frame diagonal when GT is cropped to a valid box."""
    if gt.get("frame_diag") is not None:
        return float(gt["frame_diag"])
    return diagonal(*gt["robot_mask"].shape[1:])


# ----------------------------------------------------------------------------- keypoints

@dataclass
class GripperKeypoints:
    prefix: str
    ee: int | None           # gripper base / eef keypoint index
    tips: tuple[int, int] | None


_EE_PATTERNS = ("gripper_base", "eef", "ee_site", "grip_site", "hand", "wrist")


def keypoint_groups(names) -> list[GripperKeypoints]:
    """Group keypoints per gripper.

    Convention: single-arm names are flat (e.g. ``gripper_base``, ``fingertip_left``); bimanual names use
    ``<arm>/<part>``. Groups are sorted by prefix, which must match the column order of
    ``gripper_closed``. Fingertips are names containing ``finger`` or ``tip``.
    """
    names = [str(n).lower() for n in names]
    by_prefix: dict[str, list[int]] = {}
    for i, n in enumerate(names):
        prefix = n.rsplit("/", 1)[0] if "/" in n else ""
        by_prefix.setdefault(prefix, []).append(i)
    groups = []
    for prefix in sorted(by_prefix):
        idx = by_prefix[prefix]
        leaf = {i: names[i].rsplit("/", 1)[-1] for i in idx}
        tips = [i for i in idx if re.search(r"finger|tip", leaf[i])]
        ee = None
        for pat in _EE_PATTERNS:
            hits = [i for i in idx if pat in leaf[i] and i not in tips]
            if hits:
                ee = hits[0]
                break
        groups.append(GripperKeypoints(prefix, ee, (tips[0], tips[1]) if len(tips) >= 2 else None))
    return [g for g in groups if g.ee is not None or g.tips is not None]


def ee_trajectory(points: np.ndarray, visible: np.ndarray, group: GripperKeypoints) -> tuple[np.ndarray, np.ndarray]:
    """(T, 2) end-effector track and (T,) validity; falls back to the fingertip midpoint."""
    if group.ee is not None:
        return points[:, group.ee], visible[:, group.ee].astype(bool)
    a, b = group.tips
    return 0.5 * (points[:, a] + points[:, b]), visible[:, a].astype(bool) & visible[:, b].astype(bool)


def tip_midpoint(points: np.ndarray, group: GripperKeypoints) -> np.ndarray:
    a, b = group.tips
    return 0.5 * (points[:, a] + points[:, b])


def aperture(points: np.ndarray, group: GripperKeypoints) -> np.ndarray:
    a, b = group.tips
    return np.linalg.norm(points[:, a] - points[:, b], axis=-1)


# ----------------------------------------------------------------------------- robot keypoints

def pck(pred: np.ndarray, gt: np.ndarray, gt_visible: np.ndarray, diag: float,
        thresholds=PCK_THRESHOLDS) -> dict[float, float | None]:
    """Fraction of GT-visible keypoints with error < delta * D. pred/gt: (T, K, 2)."""
    vis = gt_visible.astype(bool) & np.isfinite(gt).all(-1)
    if not vis.any():
        return {d: None for d in thresholds}
    err = np.linalg.norm(np.nan_to_num(pred, nan=1e9) - np.nan_to_num(gt), axis=-1)[vis]
    return {d: float((err < d * diag).mean()) for d in thresholds}


def mean_point_error(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, diag: float) -> float | None:
    valid = valid.astype(bool) & np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1)
    if not valid.any():
        return None
    return float(np.linalg.norm(pred[valid] - gt[valid], axis=-1).mean() / diag)


def dtw_distance(a: np.ndarray, b: np.ndarray, diag: float) -> float | None:
    """Path-averaged DTW cost between (Ta, 2) and (Tb, 2) trajectories, normalized by D.

    A constant offset c gives c / D (same as the mean error); a pure time warp gives ~0.
    """
    if len(a) == 0 or len(b) == 0:
        return None
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    length = np.zeros((n + 1, m + 1))
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            k = int(np.argmin((acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1])))
            pi, pj = ((i - 1, j - 1), (i - 1, j), (i, j - 1))[k]
            acc[i, j] = acc[pi, pj] + cost[i - 1, j - 1]
            length[i, j] = length[pi, pj] + 1
    return float(acc[n, m] / length[n, m] / diag)


def ee_metrics(pred_kp: np.ndarray, gt_kp: np.ndarray, gt_vis: np.ndarray, groups: list[GripperKeypoints],
               diag: float) -> dict[str, float | None]:
    errs, dtws = [], []
    for g in groups:
        p, _ = ee_trajectory(pred_kp, gt_vis, g)
        q, valid = ee_trajectory(gt_kp, gt_vis, g)
        valid = valid & np.isfinite(p).all(-1) & np.isfinite(q).all(-1)
        e = mean_point_error(p, q, valid, diag)
        if e is not None:
            errs.append(e)
            dtws.append(dtw_distance(p[valid], q[valid], diag))
    return {EE_MEAN_ERR: _mean(errs), EE_DTW: _mean(dtws)}


# ----------------------------------------------------------------------------- masks

def mask_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-frame IoU of (T, H, W) bool masks; frames where both are empty count as 1."""
    a, b = a.astype(bool), b.astype(bool)
    inter = (a & b).reshape(len(a), -1).sum(1)
    union = (a | b).reshape(len(a), -1).sum(1)
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0)


def robot_mask_iou(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    return {ROBOT_MASK_IOU: float(mask_iou(pred, gt).mean())}


def _boundary(m: np.ndarray) -> np.ndarray:
    return m & ~ndimage.binary_erosion(m)


def contour_distance(pred: np.ndarray, gt: np.ndarray, diag: float) -> float | None:
    """Mean over GT-non-empty frames of the symmetric mean boundary distance / D; a frame where the
    prediction is empty scores 1 (one diagonal)."""
    vals = []
    for p, g in zip(pred.astype(bool), gt.astype(bool)):
        if not g.any():
            continue
        if not p.any():
            vals.append(1.0)
            continue
        bp, bg = _boundary(p), _boundary(g)
        d_to_g = ndimage.distance_transform_edt(~bg)[bp]
        d_to_p = ndimage.distance_transform_edt(~bp)[bg]
        vals.append(0.5 * (d_to_g.mean() + d_to_p.mean()) / diag)
    return float(np.mean(vals)) if vals else None


def mask_centroids(masks: np.ndarray) -> np.ndarray:
    """(T, 2) xy centroid per frame, NaN for empty masks."""
    out = np.full((len(masks), 2), np.nan, dtype=np.float64)
    for t, m in enumerate(masks):
        ys, xs = np.nonzero(m)
        if len(xs):
            out[t] = (xs.mean(), ys.mean())
    return out


def dilate(masks: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return masks.astype(bool)
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    disk = (xx ** 2 + yy ** 2) <= radius ** 2
    st = disk[None] if masks.ndim == 3 else disk
    return ndimage.binary_dilation(masks.astype(bool), structure=st)


# ----------------------------------------------------------------------------- gripper

def debounce(states: np.ndarray, min_len: int = MIN_EVENT_FRAMES) -> np.ndarray:
    """Absorb runs shorter than ``min_len`` frames into the preceding state (or following, at t=0)."""
    s = states.astype(bool).copy()
    if len(s) == 0:
        return s
    changed = True
    while changed:
        changed = False
        starts = np.r_[0, np.nonzero(s[1:] != s[:-1])[0] + 1]
        ends = np.r_[starts[1:], len(s)]
        if len(starts) == 1:
            break
        for st, en in zip(starts, ends):
            if en - st < min_len:
                s[st:en] = s[st - 1] if st > 0 else s[en]
                changed = True
                break
    return s


def events(states: np.ndarray) -> dict[str, np.ndarray]:
    """Frame indices where the debounced state switches to closed / open."""
    s = states.astype(bool)
    idx = np.nonzero(s[1:] != s[:-1])[0] + 1
    return {"close": idx[s[idx]], "open": idx[~s[idx]]}


def aperture_threshold(src_aperture: np.ndarray, closed: np.ndarray) -> float | None:
    """Midpoint of the source open / closed apertures; one-state sources get a +-50% band."""
    ok = np.isfinite(src_aperture)
    op, cl = src_aperture[ok & ~closed], src_aperture[ok & closed]
    if len(op) and len(cl):
        return float(0.5 * (np.median(op) + np.median(cl)))
    if len(op):
        return float(0.5 * np.median(op))
    if len(cl):
        return float(1.5 * np.median(cl))
    return None


def gripper_phase(pred_aperture: np.ndarray, gt_closed: np.ndarray, threshold: float,
                  min_len: int = MIN_EVENT_FRAMES) -> dict[str, float | None]:
    gt_closed = gt_closed.astype(bool)
    raw = np.nan_to_num(pred_aperture, nan=np.inf) < threshold
    acc = float((raw == gt_closed).mean())
    ev_p, ev_g = events(debounce(raw, min_len)), events(debounce(gt_closed, min_len))
    diffs, miss = [], 0
    for k in ("close", "open"):
        n = min(len(ev_p[k]), len(ev_g[k]))
        diffs.extend(np.abs(ev_p[k][:n] - ev_g[k][:n]).tolist())
        miss += abs(len(ev_p[k]) - len(ev_g[k]))
    return {
        GRIPPER_PHASE_ACC: acc,
        GRIPPER_TIMING_ERR: float(np.mean(diffs)) if diffs else None,
        GRIPPER_EVENT_MISS: float(miss),
        "pred_closed": debounce(raw, min_len),
    }


def aperture_separability(src_aperture: np.ndarray, closed: np.ndarray, threshold: float) -> float | None:
    """Balanced accuracy of ``aperture < threshold`` against GT closed on the source video (plain accuracy
    when the source has one state). Low values mean the measurement cannot see the gripper state."""
    closed = closed.astype(bool)
    pred = np.nan_to_num(src_aperture, nan=np.inf) < threshold
    parts = [float((pred[m] == closed[m]).mean()) for m in (closed, ~closed) if m.any()]
    return float(np.mean(parts)) if parts else None


def gripper_column(prefix: str, n_cols: int) -> int | None:
    """``gripper_closed`` column of a keypoint group: ``left*`` -> 0, ``right*`` -> 1, unprefixed only
    when there is a single column; None when the group cannot be paired."""
    p = prefix.lower()
    if p.startswith("left"):
        return 0 if n_cols >= 1 else None
    if p.startswith("right"):
        return 1 if n_cols >= 2 else None
    return 0 if p == "" and n_cols == 1 else None


def gripper_from_apertures(pred_ap: list[np.ndarray], src_ap: list[np.ndarray], gt_closed: np.ndarray,
                           prefixes: list[str] | None = None, skip: bool = False) -> dict:
    """Per-gripper apertures (T,) on the generated / source video -> gripper keys averaged over separable
    grippers. ``pred_closed`` holds debounced states (None for non-separable grippers); ``separability``
    the source balanced accuracies. ``prefixes`` pairs each aperture with its ``gripper_closed`` column
    by keypoint-group prefix (``gripper_column``; unpaired groups are dropped); without it the lists
    are already in column order. ``skip`` (``source.extra.gripper_diagnostics_skip``) returns None keys."""
    gt_closed = gt_closed.reshape(len(gt_closed), -1).astype(bool)
    if skip:
        return {**{k: None for k in GRIPPER_KEYS}, "pred_closed": [], "separability": [], "skipped": True}
    if prefixes is None:
        cols = list(range(min(len(pred_ap), len(src_ap), gt_closed.shape[1])))
    else:
        cols = [gripper_column(p, gt_closed.shape[1]) for p in prefixes]
    per, closed, sep = [], [], []
    for pa, sa, gi in zip(pred_ap, src_ap, cols):
        if gi is None:
            continue
        gc = gt_closed[:, gi]
        thr = aperture_threshold(sa, gc)
        s = None if thr is None else aperture_separability(sa, gc, thr)
        sep.append(s)
        if s is None or s < GRIPPER_MIN_SEPARABILITY:
            closed.append(None)
            continue
        r = gripper_phase(pa, gc, thr)
        per.append(r)
        closed.append(r["pred_closed"])
    out = {k: _mean([p[k] for p in per]) for k in GRIPPER_KEYS}
    out["pred_closed"] = closed
    out["separability"] = sep
    return out


def gripper_metrics(pred_kp: np.ndarray, src_kp: np.ndarray, gt_closed: np.ndarray,
                    groups: list[GripperKeypoints], skip: bool = False) -> dict:
    """Aperture = distance between the two tracked fingertips; threshold from the tracked source video."""
    tip_groups = [g for g in groups if g.tips is not None]
    return gripper_from_apertures([aperture(pred_kp, g) for g in tip_groups],
                                  [aperture(src_kp, g) for g in tip_groups], gt_closed,
                                  prefixes=[g.prefix for g in tip_groups], skip=skip)


def finger_apertures(finger_masks: list[tuple[np.ndarray, np.ndarray]]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per gripper (mask_a, mask_b) (T, H, W) -> aperture = centroid distance (T,), tip midpoint (T, 2);
    NaN where either finger mask is empty."""
    aps, mids = [], []
    for a, b in finger_masks:
        ca, cb = mask_centroids(a), mask_centroids(b)
        aps.append(np.linalg.norm(ca - cb, axis=-1))
        mids.append(0.5 * (ca + cb))
    return aps, mids


def finger_scores(gt: dict, gen_fingers: list[tuple[np.ndarray, np.ndarray]],
                  src_fingers: list[tuple[np.ndarray, np.ndarray]], pred_obj_mask: np.ndarray | None,
                  src_obj_mask: np.ndarray | None = None) -> dict:
    """Gripper keys + contact F1 from SAM fingertip masks (one (a, b) pair per gripper, same order as
    ``gripper_closed`` columns). The contact radius is calibrated on the source measurement."""
    gen_ap, gen_mid = finger_apertures(gen_fingers)
    src_ap, src_mid = finger_apertures(src_fingers)
    return openness_scores(gt, gen_ap, src_ap, gen_mid, src_mid, pred_obj_mask, src_obj_mask)


def openness_scores(gt: dict, gen_open: list[np.ndarray], src_open: list[np.ndarray], gen_mid: list[np.ndarray],
                    src_mid: list[np.ndarray], pred_obj_mask: np.ndarray | None,
                    src_obj_mask: np.ndarray | None = None) -> dict:
    """Gripper keys + contact F1 from any per-gripper openness signal (higher = more open; NaN frames
    are held from the last measured frame) on the generated / source video, plus per-gripper
    fingertip midpoints (T, 2) for contact."""
    gen_ap = [_hold(np.asarray(a, float)[:, None])[:, 0] for a in gen_open]
    src_ap = [_hold(np.asarray(a, float)[:, None])[:, 0] for a in src_open]
    grip = gripper_from_apertures(gen_ap, src_ap, gt["gripper_closed"])
    out = {k: grip[k] for k in GRIPPER_KEYS}
    out[CONTACT_F1_GRIPPER] = None
    gt_c = gt.get("object_centroid")
    if "contact" in gt and gt_c is not None and pred_obj_mask is not None:
        pc = _hold(mask_centroids(pred_obj_mask))
        sc = gt_c if src_obj_mask is None else _hold(mask_centroids(src_obj_mask))
        out[CONTACT_F1_GRIPPER] = contact_metrics(grip["pred_closed"], gen_mid, pc, src_mid, sc,
                                                  gt["contact"])[CONTACT_F1]
    out["separability"] = grip["separability"]
    return out


# ----------------------------------------------------------------------------- object

def object_metrics(pred_masks: np.ndarray, gt_masks: np.ndarray, gt_centroid: np.ndarray,
                   diag: float) -> dict[str, float | None]:
    """E_obj (pred centroid held through dropouts) and presence (IoU > 0.1) over GT-present frames.

    A miss on the first frame is a failure (no re-prompting): E_obj = 1 (one diagonal), presence = 0.
    """
    gt_present = gt_masks.reshape(len(gt_masks), -1).any(1) & np.isfinite(gt_centroid).all(-1)
    if not gt_present.any():
        return {OBJ_TRAJ_ERR: None, OBJ_PRESENCE: None, OBJ_SHAPE_ERR: None}
    iou = mask_iou(pred_masks, gt_masks)
    first = int(np.argmax(gt_present))
    if iou[first] <= PRESENCE_IOU:
        return {OBJ_TRAJ_ERR: 1.0, OBJ_PRESENCE: 0.0, OBJ_SHAPE_ERR: None}
    pc = _hold(mask_centroids(pred_masks))
    err = np.linalg.norm(pc[gt_present] - gt_centroid[gt_present], axis=-1) / diag
    return {
        OBJ_TRAJ_ERR: float(np.nanmean(err)),
        OBJ_PRESENCE: float((iou[gt_present] > PRESENCE_IOU).mean()),
        OBJ_SHAPE_ERR: shape_consistency(pred_masks, gt_masks),
    }


def _boxes(masks: np.ndarray) -> np.ndarray:
    """(T, 4) xyxy per frame (NaN where empty)."""
    out = np.full((len(masks), 4), np.nan)
    for t, m in enumerate(masks):
        ys, xs = np.nonzero(m)
        if len(xs):
            out[t] = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    return out


def _box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = ix * iy
    union = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def object_swap_metrics(pred_masks: np.ndarray, gt_masks: np.ndarray, gt_centroid: np.ndarray, diag: float,
                        contact: np.ndarray | None = None) -> dict[str, float | None]:
    """Object family, strong (category swap): the new object is compared with the source object up to scale.

    obj_presence_swap: GT-present frames where the new-object mask is non-empty and its bbox IoU with the GT
    bbox > 0.1. obj_scale_ratio: median sqrt(area ratio). obj_bbox_iou_norm: mean IoU of the two bboxes after
    centring both on their mask centroids and dividing the generated box by obj_scale_ratio. obj_traj_err:
    E_obj after removing the constant centroid offset at the first contact frame (first co-present frame
    without contact); 1 when the new object is never segmented. obj_shape_err is reported, not gated;
    obj_presence (IoU with the old object's mask) does not apply and is None."""
    none = {OBJ_PRESENCE_SWAP: None, OBJ_SCALE_RATIO: None, OBJ_BBOX_IOU_NORM: None, OBJ_TRAJ_ERR: None,
            OBJ_PRESENCE: None, OBJ_SHAPE_ERR: None}
    gt_present = gt_masks.reshape(len(gt_masks), -1).any(1) & np.isfinite(gt_centroid).all(-1)
    if not gt_present.any():
        return none
    pred_present = pred_masks.reshape(len(pred_masks), -1).any(1)
    bp, bg = _boxes(pred_masks), _boxes(gt_masks)
    both = gt_present & pred_present
    iou = np.zeros(len(gt_masks))
    iou[both] = _box_iou(bp[both], bg[both])
    out = dict(none, **{OBJ_PRESENCE_SWAP: float((iou[gt_present] > PRESENCE_IOU).mean())})
    if not both.any():
        return dict(out, **{OBJ_TRAJ_ERR: 1.0})
    ap = pred_masks.reshape(len(pred_masks), -1).sum(1).astype(np.float64)
    ag = gt_masks.reshape(len(gt_masks), -1).sum(1).astype(np.float64)
    ratio = float(np.median(np.sqrt(ap[both] / ag[both])))
    pc, gc = mask_centroids(pred_masks), mask_centroids(gt_masks)
    rel_p = (bp[both] - np.tile(pc[both], 2)) / ratio
    rel_g = bg[both] - np.tile(gc[both], 2)
    out[OBJ_SCALE_RATIO] = ratio
    out[OBJ_BBOX_IOU_NORM] = float(_box_iou(rel_p, rel_g).mean())
    c = both if contact is None else both & np.asarray(contact, bool).reshape(len(both), -1).any(1)
    ref = int(np.argmax(c)) if c.any() else int(np.argmax(both))
    held = _hold(pc)
    off = held[ref] - gt_centroid[ref]
    err = np.linalg.norm(held[gt_present] - off - gt_centroid[gt_present], axis=-1) / diag
    out[OBJ_TRAJ_ERR] = float(np.nanmean(err))
    out[OBJ_SHAPE_ERR] = shape_consistency(pred_masks, gt_masks)
    return out


def shape_consistency(pred_masks: np.ndarray, gt_masks: np.ndarray) -> float | None:
    """E_shape = mean |log(A^_t / A^_1) - log(A_t / A_1)| over frames where both areas are non-zero."""
    ap = pred_masks.reshape(len(pred_masks), -1).sum(1).astype(np.float64)
    ag = gt_masks.reshape(len(gt_masks), -1).sum(1).astype(np.float64)
    ok = (ap > 0) & (ag > 0)
    if ok.sum() < 2:
        return None
    r = int(np.argmax(ok))
    e = np.abs(np.log(ap[ok] / ap[r]) - np.log(ag[ok] / ag[r]))
    return float(e.mean())


def passive_stability(pred_center: np.ndarray, gt_center: np.ndarray, at_rest: np.ndarray,
                      diag: float) -> dict[str, float | None]:
    """Mean displacement of the tracked object center inside each at-rest run, relative to the run start,
    minus the (near-zero) GT displacement; normalized by D."""
    at_rest = at_rest.astype(bool)
    vals = []
    for st, en in _runs(at_rest):
        p, g = pred_center[st:en], gt_center[st:en]
        ok = np.isfinite(p).all(-1) & np.isfinite(g).all(-1)
        if ok.sum() < 2:
            continue
        p, g = p[ok], g[ok]
        vals.extend((np.linalg.norm((p - p[0]) - (g - g[0]), axis=-1) / diag).tolist())
    return {OBJ_REST_DISP: float(np.mean(vals)) if vals else None}


# ----------------------------------------------------------------------------- contact

def contact_radius(gt_obj_center: np.ndarray, gt_tip_mid: np.ndarray, gt_contact: np.ndarray) -> float | None:
    c = gt_contact.astype(bool) & np.isfinite(gt_obj_center).all(-1) & np.isfinite(gt_tip_mid).all(-1)
    if not c.any():
        return None
    return float(np.linalg.norm(gt_obj_center[c] - gt_tip_mid[c], axis=-1).max() * CONTACT_RADIUS_SCALE)


def f1(pred: np.ndarray, gt: np.ndarray) -> float:
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = (pred & gt).sum()
    denom = pred.sum() + gt.sum()
    return 1.0 if denom == 0 else float(2 * tp / denom)


def predicted_contact(pred_closed: np.ndarray, pred_obj_center: np.ndarray, pred_tip_mid: np.ndarray,
                      radius: float) -> np.ndarray:
    d = np.linalg.norm(pred_obj_center - pred_tip_mid, axis=-1)
    return pred_closed.astype(bool) & (np.nan_to_num(d, nan=np.inf) <= radius)


def contact_metrics(pred_closed_per_gripper: list[np.ndarray | None], pred_tip_mid: list[np.ndarray],
                    pred_obj_center: np.ndarray, ref_tip_mid: list[np.ndarray], ref_obj_center: np.ndarray,
                    gt_contact: np.ndarray) -> dict[str, float | None]:
    """Contact with any gripper; radius r = 1.1 x max reference (source) object-to-fingertip-midpoint distance
    during GT contact. None when no gripper state is measurable (``pred_closed`` None)."""
    gt_contact = gt_contact.astype(bool)
    if all(c is None for c in pred_closed_per_gripper):
        return {CONTACT_F1: None}
    radii = [r for m in ref_tip_mid if (r := contact_radius(ref_obj_center, m, gt_contact)) is not None]
    if not radii:
        return {CONTACT_F1: None if not gt_contact.any() else 0.0}
    r = max(radii)
    pred = np.zeros_like(gt_contact)
    for closed, mid in zip(pred_closed_per_gripper, pred_tip_mid):
        if closed is not None:
            pred |= predicted_contact(closed, pred_obj_center, mid, r)
    return {CONTACT_F1: f1(pred, gt_contact)}


@dataclass(frozen=True)
class MotionContactParams:
    """ĉ_t = [‖ô_t − m̂_t‖ < r] · [‖ȯ_t‖ < v0 ∨ ‖ȯ_t − ṁ_t‖ < eps·‖ṁ_t‖]; r = r_scale ×
    ``motion_contact_radius`` on the source GT, ``r_default`` (/ D) when the source has no GT contact;
    speeds in D per second. Calibrated by scripts/bench_contact_validate.py on calibration sources."""
    r_scale: float = 1.5
    r_default: float = 0.235
    v0: float = 0.1
    eps: float = 0.5
    smooth: int = 5


def gripper_base_indices(names) -> list[int]:
    """One gripper-base keypoint per arm: the keypoint right before the arm's two fingertip keypoints.
    Relies on the W4 keypoint order (kinematic chain, then the two fingers) with arms prefixed
    ``<arm>:`` or ``<arm>/`` (single-arm names unprefixed)."""
    by_arm: dict[str, list[int]] = {}
    for i, n in enumerate(str(n) for n in names):
        by_arm.setdefault(re.split(r"[:/]", n)[0] if re.search(r"[:/]", n) else "", []).append(i)
    return [idx[-3] for _, idx in sorted(by_arm.items()) if len(idx) >= 3]


def _velocity(x: np.ndarray, fps: float, diag: float, k: int) -> np.ndarray:
    """(T, 2) centred-difference velocity of a median-smoothed track, in D per second (NaN kept)."""
    x = np.asarray(x, float)
    if len(x) < 3:
        return np.zeros_like(x)
    xs = ndimage.median_filter(_hold(x), size=(k, 1), mode="nearest") if k > 1 else _hold(x)
    v = np.gradient(xs, axis=0) * fps / diag
    v[~np.isfinite(x).all(-1)] = np.nan
    return v


def motion_contact_radius(obj_center: np.ndarray, bases: list[np.ndarray], contact: np.ndarray,
                          diag: float) -> float | None:
    """Source-GT radius (/ D): the object-to-nearest-base distance threshold whose proximity test best
    matches GT contact (F1) on the source; None without GT contact."""
    d = np.nanmin(np.stack([np.linalg.norm(obj_center - b, axis=-1) for b in bases]), 0) / diag
    c = np.asarray(contact, bool)
    ok = np.isfinite(d)
    if not (c & ok).any():
        return None
    d_ = np.where(ok, d, np.inf)
    cands = np.unique(np.quantile(d[ok], np.linspace(0.01, 1.0, 100)))
    f = [f1(d_ <= r, c) for r in cands]
    return float(cands[int(np.argmax(f))])


def motion_contact(obj_center: np.ndarray, bases: list[np.ndarray], radius: float, fps: float, diag: float,
                   p: MotionContactParams) -> np.ndarray:
    """(T,) predicted contact with any arm (nearest gripper base per frame); a missing object is no contact."""
    d = np.stack([np.linalg.norm(obj_center - b, axis=-1) for b in bases]) / diag
    d = np.where(np.isfinite(d), d, np.inf)
    near_arm = np.argmin(d, 0)
    t = np.arange(len(obj_center))
    near = d[near_arm, t] < radius
    ov = _velocity(obj_center, fps, diag, p.smooth)
    mv = np.stack([_velocity(b, fps, diag, p.smooth) for b in bases])[near_arm, t]
    so, rel, sm = (np.linalg.norm(v, axis=-1) for v in (ov, ov - mv, mv))
    moves_ok = np.nan_to_num(so, nan=np.inf) < p.v0
    moves_ok |= np.nan_to_num(rel, nan=np.inf) < p.eps * np.nan_to_num(sm, nan=0.0)
    return near & moves_ok


def motion_contact_pred(gt: dict, pred_obj_center: np.ndarray | None, pred_kp: np.ndarray, fps: float,
                        p: MotionContactParams | None = None) -> np.ndarray | None:
    """(T,) ĉ_t: object (SAM mask centroid) near the tracked gripper base and either at rest or moving
    with it; r from the source GT. None without object / GT contact / gripper-base keypoints."""
    p = p or MotionContactParams()
    gt_c = gt.get("object_centroid")
    idx = gripper_base_indices(gt["keypoint_names"])
    if "contact" not in gt or gt_c is None or pred_obj_center is None or not idx:
        return None
    h, w = gt["robot_mask"].shape[1:]
    diag = gt_diagonal(gt)
    r_src = motion_contact_radius(gt_c, [gt["keypoints"][:, i] for i in idx], gt["contact"], diag)
    r = p.r_default if r_src is None else p.r_scale * r_src
    return motion_contact(pred_obj_center, [pred_kp[:, i] for i in idx], r, fps, diag, p)


def motion_contact_f1(gt: dict, pred_obj_center: np.ndarray | None, pred_kp: np.ndarray, fps: float,
                      p: MotionContactParams | None = None) -> dict[str, float | None]:
    """F1 of ĉ (``motion_contact_pred``) against GT ``contact``."""
    pred = motion_contact_pred(gt, pred_obj_center, pred_kp, fps, p)
    return {CONTACT_F1: None if pred is None else f1(pred, np.asarray(gt["contact"], bool))}


def contact_f1_vs_src(gen_contact: np.ndarray | None, src_contact: np.ndarray | None) -> dict[str, float | None]:
    """F1 of ĉ on the generated video against ĉ measured the same way on the source video."""
    if gen_contact is None or src_contact is None:
        return {CONTACT_F1_VS_SRC: None}
    n = min(len(gen_contact), len(src_contact))
    return {CONTACT_F1_VS_SRC: f1(gen_contact[:n], src_contact[:n])}


# ----------------------------------------------------------------------------- background

def background_grid(exclude: np.ndarray, n: int = BG_GRID) -> np.ndarray:
    """(N, 2) xy points of an n x n grid (cell centers) outside the (H, W) exclusion mask."""
    h, w = exclude.shape
    xs = (np.arange(n) + 0.5) * w / n
    ys = (np.arange(n) + 0.5) * h / n
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], -1)
    keep = ~exclude[pts[:, 1].astype(int), pts[:, 0].astype(int)]
    return pts[keep].astype(np.float32)


def background_exclusion(robot_mask: np.ndarray, object_mask: np.ndarray | None, diag: float,
                         dilate_frac: float = 0.02) -> np.ndarray:
    """Union over all frames of robot/object masks, dilated by ``dilate_frac`` x D."""
    u = robot_mask.astype(bool).any(0)
    if object_mask is not None:
        u |= object_mask.astype(bool).any(0)
    return dilate(u, int(round(dilate_frac * diag)))


def background_drift(tracks: np.ndarray, visible: np.ndarray | None, diag: float) -> dict[str, float | None]:
    """Mean displacement of background grid tracks (T, N, 2) from frame 0, over tracker-visible points."""
    if tracks.shape[1] == 0:
        return {BG_DRIFT: None}
    d = np.linalg.norm(tracks - tracks[:1], axis=-1)
    ok = np.isfinite(d)
    if visible is not None:
        ok &= visible.astype(bool)
    return {BG_DRIFT: float(d[ok].mean() / diag) if ok.any() else None}


# ----------------------------------------------------------------------------- aggregation

OBJ_QUERY_POINTS = 32


def object_query_points(object_mask0: np.ndarray, n: int = OBJ_QUERY_POINTS, seed: int = 0) -> np.ndarray:
    """Up to ``n`` (x, y) points inside the eroded first-frame object mask (falls back to the raw mask)."""
    m = ndimage.binary_erosion(object_mask0.astype(bool), iterations=2)
    if not m.any():
        m = object_mask0.astype(bool)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return np.zeros((0, 2), np.float32)
    k = np.random.default_rng(seed).choice(len(xs), size=min(n, len(xs)), replace=False)
    return np.stack([xs[k], ys[k]], -1).astype(np.float32) + 0.5


@dataclass
class QueryLayout:
    """One tracker call per video: robot keypoints, object points, then background grid points."""
    keypoints: np.ndarray
    object_points: np.ndarray
    background: np.ndarray

    @property
    def all(self) -> np.ndarray:
        return np.concatenate([self.keypoints, self.object_points, self.background]).astype(np.float32)

    def split(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k, o = len(self.keypoints), len(self.object_points)
        return arr[:, :k], arr[:, k:k + o], arr[:, k + o:]


def build_queries(gt: dict, camera_moving: bool) -> QueryLayout:
    h, w = gt["robot_mask"].shape[1:]
    obj = gt.get("object_mask")
    kp0 = np.nan_to_num(gt["keypoints"][0].astype(np.float32), nan=0.0)
    op = object_query_points(obj[0]) if obj is not None else np.zeros((0, 2), np.float32)
    bg = (np.zeros((0, 2), np.float32) if camera_moving
          else background_grid(background_exclusion(gt["robot_mask"], obj, gt_diagonal(gt))))
    return QueryLayout(kp0, op, bg)


def tracker_scores(gt: dict, layout: QueryLayout, tracks: np.ndarray, visible: np.ndarray,
                   src_tracks: np.ndarray | None, pred_obj_mask: np.ndarray | None,
                   camera_moving: bool, fps: float | None = None,
                   contact_params: MotionContactParams | None = None,
                   contact_kp: np.ndarray | None = None, src_obj_mask: np.ndarray | None = None,
                   src_contact_kp: np.ndarray | None = None, gripper_skip: bool = False) -> dict[str, float | None]:
    """All tracker-derived keys for one generated video.

    tracks/visible: tracker output on the generated video for ``layout.all`` queries.
    src_tracks: same tracker on the source video (sets the gripper aperture threshold); GT keypoints are
    used when it is None. pred_obj_mask: SAM object masks on the generated video (contact test).
    contact_kp: (T, K, 2) keypoint tracks for the contact test (gripper bases re-queried where they
    enter the view late); the frame-0 keypoint tracks when None.
    fps: video frame rate for contact speeds (``gt["fps"]``, else 20, when None). Gripper keys are
    appendix-only (not in the usable gate); contact F1 does not use them.
    src_obj_mask / src_contact_kp: SAM object masks and contact keypoint tracks on the source video for
    ``contact_f1_vs_src`` (the gated contact key); None leaves it unset.
    gripper_skip: ``source.extra.gripper_diagnostics_skip`` (gripper keys None).
    """
    diag = gt_diagonal(gt)
    kp_t, obj_t, bg_t = layout.split(tracks)
    _, _, bg_v = layout.split(visible)
    gt_kp, gt_vis = gt["keypoints"], gt["keypoint_visible"].astype(bool)
    groups = keypoint_groups(gt["keypoint_names"])
    src_kp = layout.split(src_tracks)[0] if src_tracks is not None else gt_kp

    out: dict[str, float | None] = {}
    gen_pck = pck_metrics(kp_t, gt_kp, gt_vis, diag)
    out.update(gen_pck)
    ceiling = pck_metrics(src_kp, gt_kp, gt_vis, diag) if src_tracks is not None else {}
    out.update(pck_normalized(gen_pck, ceiling))
    out.update(ee_metrics(kp_t, gt_kp, gt_vis, groups, diag))

    if gt.get("gripper_closed") is None:  # pseudo-GT may withhold the gripper state
        out.update({k: None for k in GRIPPER_KEYS})
    else:
        grip = gripper_metrics(kp_t, src_kp, gt["gripper_closed"], groups, skip=gripper_skip)
        out.update({k: grip[k] for k in GRIPPER_KEYS})

    gt_c = gt.get("object_centroid")
    out[CONTACT_F1] = out[CONTACT_F1_VS_SRC] = None
    if gt.get("object_mask") is not None:
        fps_ = float(fps if fps is not None else gt.get("fps", 20.0))
        pc = mask_centroids(pred_obj_mask) if pred_obj_mask is not None else _median_center(obj_t)
        c_gen = motion_contact_pred(gt, pc, kp_t if contact_kp is None else contact_kp, fps_, contact_params)
        out[CONTACT_F1] = None if c_gen is None else f1(c_gen, np.asarray(gt["contact"], bool))
        if src_obj_mask is not None and src_contact_kp is not None:
            c_src = motion_contact_pred(gt, mask_centroids(src_obj_mask), src_contact_kp, fps_, contact_params)
            out.update(contact_f1_vs_src(c_gen, c_src))

    if gt_c is not None and "object_at_rest" in gt and obj_t.shape[1]:
        out.update(passive_stability(_median_center(obj_t), gt_c, gt["object_at_rest"], diag))
    else:
        out[OBJ_REST_DISP] = None

    out[BG_DRIFT] = None if camera_moving else background_drift(bg_t, bg_v, diag)[BG_DRIFT]
    return out


def segment_scores(gt: dict, robot_mask_box: np.ndarray | None, robot_mask_text: np.ndarray | None,
                   obj_mask: np.ndarray | None, object_swap: bool = False) -> dict[str, float | None]:
    """object_swap: object family / strong (``obj_mask`` segments the new object), see object_swap_metrics."""
    h, w = gt["robot_mask"].shape[1:]
    out: dict[str, float | None] = {
        ROBOT_MASK_IOU: None if robot_mask_box is None else robot_mask_iou(robot_mask_box, gt["robot_mask"])[ROBOT_MASK_IOU],
        ROBOT_MASK_IOU_TEXT: None if robot_mask_text is None else float(mask_iou(robot_mask_text, gt["robot_mask"]).mean()),
        ROBOT_CONTOUR_DIST: None if robot_mask_box is None else contour_distance(robot_mask_box, gt["robot_mask"],
                                                                                 gt_diagonal(gt)),
    }
    if object_swap:
        if obj_mask is not None and gt.get("object_mask") is not None:
            out.update(object_swap_metrics(obj_mask, gt["object_mask"], gt["object_centroid"], gt_diagonal(gt),
                                           gt.get("contact")))
        else:
            out.update({OBJ_TRAJ_ERR: None, OBJ_PRESENCE: None, OBJ_SHAPE_ERR: None, OBJ_PRESENCE_SWAP: None,
                        OBJ_SCALE_RATIO: None, OBJ_BBOX_IOU_NORM: None})
    elif obj_mask is not None and gt.get("object_mask") is not None:
        out.update(object_metrics(obj_mask, gt["object_mask"], gt["object_centroid"], gt_diagonal(gt)))
    else:
        out.update({OBJ_TRAJ_ERR: None, OBJ_PRESENCE: None, OBJ_SHAPE_ERR: None})
    return out


def _median_center(points: np.ndarray) -> np.ndarray:
    if points.shape[1] == 0:
        return np.full((len(points), 2), np.nan)
    return np.median(points, axis=1)


# ----------------------------------------------------------------------------- helpers

def pck_metrics(pred_kp: np.ndarray, gt_kp: np.ndarray, gt_vis: np.ndarray, diag: float) -> dict[str, float | None]:
    return {PCK_KEYS[d]: v for d, v in pck(pred_kp, gt_kp, gt_vis, diag).items()}


def pck_normalized(gen: dict[str, float | None], ceiling: dict[str, float | None]) -> dict[str, float | None]:
    """PCK_gen / PCK_src per threshold; None without a ceiling or when the ceiling < PCK_MIN_CEILING."""
    out = {}
    for d, k in PCK_KEYS.items():
        g, c = gen.get(k), ceiling.get(k)
        out[PCK_NORM_KEYS[d]] = None if g is None or c is None or c < PCK_MIN_CEILING else float(g / c)
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _hold(x: np.ndarray) -> np.ndarray:
    """Forward-fill NaN rows (then back-fill leading NaNs)."""
    x = x.copy()
    ok = np.isfinite(x).all(-1)
    if not ok.any():
        return x
    idx = np.where(ok, np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    x = x[idx]
    first = int(np.argmax(ok))
    x[:first] = x[first]
    return x


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    m = np.r_[False, mask.astype(bool), False]
    d = np.diff(m.astype(int))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))
