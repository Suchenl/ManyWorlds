"""Pure-numpy parts of the pseudo-GT pipeline: box choice, query sampling, contact / at-rest, quality.

Everything here is CPU-testable; the GPU stages (LocateAnything, SAM 3.1, CoWTracker) only produce the
inputs. Distances are in pixels unless noted; D = image diagonal.
"""

from __future__ import annotations

import numpy as np

# quality thresholds (frozen for the 2026-09-29 run; see docs/bench_pseudo_gt.md)
ROBOT_MIN_COVERAGE = 0.85        # fraction of frames with a non-empty robot mask
ROBOT_MIN_COVERAGE_MOVING = 0.5  # head / wrist / mobile cameras: the arm may leave the view
ROBOT_AREA_RANGE = (0.002, 0.6)  # median mask area / frame area
ROBOT_MIN_TEMPORAL_IOU = 0.5     # median IoU between consecutive masks
ROBOT_MIN_KP_IN_MASK = 0.6       # calibrated sources: visible projected keypoints inside the dilated mask
ROBOT_HARD_MIN_KP_IN_MASK = 0.15  # below this the mask is on something else (spot check: DROID chair, AgiBot)
MAX_ROBOT_IN_OBJECT = 0.5         # robot mask lying mostly inside the object mask = the object mask grabbed the arm
OBJECT_MIN_COVERAGE = 0.4
OBJECT_MAX_AREA = 0.3
KP_MIN_IN_MASK = 0.7             # a tracked query point is kept if it stays inside the robot mask this often
KP_MIN_IN_MASK_GRIPPER = 0.5     # gripper points move fastest; visibility is still gated per frame by the mask
KP_MIN_POINTS = 3
CONTACT_RADIUS_FRAC = 0.015      # gripper-region-to-object-mask distance / D
GRIPPER_REGION_FRAC = 0.08       # gripper region = robot mask within this radius (/ D) of the ee point
AT_REST_SPEED_FRAC_PER_S = 0.02  # object centroid speed / D per second
MIN_RUN = 3


def diag(h: int, w: int) -> float:
    return float(np.hypot(h, w))


def box_area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = box_area(a) + box_area(b) - inter
    return inter / u if u > 0 else 0.0


def nms_boxes(boxes: list, iou: float = 0.6) -> list:
    """Largest-first NMS; boxes are (x0, y0, x1, y1)."""
    out = []
    for b in sorted(boxes, key=box_area, reverse=True):
        if all(box_iou(b, o) < iou for o in out):
            out.append(tuple(float(v) for v in b))
    return out


def filter_boxes(boxes: list, h: int, w: int, max_frac: float = 0.9, min_frac: float = 1e-4) -> list:
    a = float(h * w)
    return [b for b in boxes if min_frac <= box_area(b) / a <= max_frac]


def points_in_box_frac(points: np.ndarray, box) -> float:
    if len(points) == 0:
        return 0.0
    x, y = points[:, 0], points[:, 1]
    return float(((x >= box[0]) & (x <= box[2]) & (y >= box[1]) & (y <= box[3])).mean())


def keypoint_box(points: np.ndarray, h: int, w: int, pad_frac: float = 0.06):
    """Bounding box of projected keypoints, padded by pad_frac * D; None if < 2 points."""
    if len(points) < 2:
        return None
    p = pad_frac * diag(h, w)
    x0, y0 = points.min(0) - p
    x1, y1 = points.max(0) + p
    return (float(max(0, x0)), float(max(0, y0)), float(min(w, x1)), float(min(h, y1)))


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """(…, H, W) bool, square structuring element via cumulative max (no scipy dependency)."""
    if radius <= 0:
        return mask.copy()
    import cv2

    k = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    flat = mask.reshape(-1, *mask.shape[-2:])
    out = np.stack([cv2.dilate(m.astype(np.uint8), k) > 0 for m in flat])
    return out.reshape(mask.shape)


def erode(mask: np.ndarray, radius: int) -> np.ndarray:
    import cv2

    k = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    return cv2.erode(mask.astype(np.uint8), k) > 0


def farthest_points(candidates: np.ndarray, n: int, init: np.ndarray | None = None, seed: int = 0) -> np.ndarray:
    """Greedy farthest-point sampling of (N, 2) candidates; ``init`` points count as already chosen."""
    if len(candidates) == 0 or n <= 0:
        return np.zeros((0, 2), np.float32)
    rng = np.random.default_rng(seed)
    chosen = [] if init is None else [np.asarray(p, np.float64) for p in init]
    d = np.full(len(candidates), np.inf)
    for p in chosen:
        d = np.minimum(d, np.linalg.norm(candidates - p, axis=1))
    out = []
    if not chosen:
        i = int(rng.integers(len(candidates)))
        out.append(candidates[i])
        d = np.linalg.norm(candidates - candidates[i], axis=1)
    while len(out) < n:
        i = int(np.argmax(d))
        if not np.isfinite(d[i]) or d[i] <= 0:
            break
        out.append(candidates[i])
        d = np.minimum(d, np.linalg.norm(candidates - candidates[i], axis=1))
    return np.asarray(out, np.float32)


def mask_centroid(m: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return np.array([np.nan, np.nan], np.float32)
    return np.array([xs.mean(), ys.mean()], np.float32)


def centroids(masks: np.ndarray) -> np.ndarray:
    return np.stack([mask_centroid(m) for m in masks]).astype(np.float32)


def debounce(x: np.ndarray, min_len: int = MIN_RUN) -> np.ndarray:
    """Remove runs (True or False) shorter than min_len by merging them into the preceding run."""
    x = np.asarray(x, bool).copy()
    if len(x) == 0:
        return x
    changed = True
    while changed:
        changed = False
        starts = np.r_[0, np.nonzero(np.diff(x.astype(int)))[0] + 1]
        ends = np.r_[starts[1:], len(x)]
        for s, e in zip(starts, ends):
            if e - s < min_len and not (s == 0 and e == len(x)):
                x[s:e] = x[s - 1] if s > 0 else x[e]
                changed = True
                break
    return x


def distance_to_mask(points: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """(T, 2) points, (T, H, W) masks -> (T,) min pixel distance to the mask (inf if empty / NaN point)."""
    import cv2

    out = np.full(len(points), np.inf, np.float32)
    for t, (p, m) in enumerate(zip(points, masks)):
        if not np.isfinite(p).all() or not m.any():
            continue
        dt = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3)
        x = int(np.clip(round(float(p[0])), 0, m.shape[1] - 1))
        y = int(np.clip(round(float(p[1])), 0, m.shape[0] - 1))
        out[t] = dt[y, x]
    return out


def smooth_track(c: np.ndarray, k: int = 5) -> np.ndarray:
    """Median filter along time, ignoring NaN."""
    out = np.full_like(c, np.nan)
    r = k // 2
    for t in range(len(c)):
        w = c[max(0, t - r): t + r + 1]
        w = w[np.isfinite(w).all(-1)]
        if len(w):
            out[t] = np.median(w, axis=0)
    return out


def object_speed(centroid: np.ndarray, fps: float) -> np.ndarray:
    """(T,) pixel speed per second of the smoothed centroid; NaN where undefined."""
    c = smooth_track(centroid)
    v = np.full(len(c), np.nan, np.float32)
    if len(c) > 1:
        d = np.linalg.norm(np.diff(c, axis=0), axis=-1) * fps
        v[1:] = d
        v[0] = d[0]
    return v


def gripper_region_distance(ee: np.ndarray, obj_masks: np.ndarray, robot_masks: np.ndarray | None,
                            region_frac: float = GRIPPER_REGION_FRAC) -> np.ndarray:
    """(T,) min pixel distance between the object mask and the gripper region G_t = robot_mask_t ∩
    disk(ee_t, region_frac * D) (disk alone without a robot mask); inf where undefined."""
    import cv2

    t_, h, w = obj_masks.shape
    rad = region_frac * diag(h, w)
    yy, xx = np.mgrid[0:h, 0:w]
    out = np.full(t_, np.inf, np.float32)
    for t in range(t_):
        p = ee[t]
        if not np.isfinite(p).all() or not obj_masks[t].any():
            continue
        g = (xx - p[0]) ** 2 + (yy - p[1]) ** 2 <= rad ** 2
        if robot_masks is not None and robot_masks[t].any():
            g2 = g & robot_masks[t]
            g = g2 if g2.any() else g
        dt = cv2.distanceTransform((~obj_masks[t]).astype(np.uint8), cv2.DIST_L2, 3)
        out[t] = float(dt[g].min()) if g.any() else np.inf
    return out


def contact_and_rest(ee_points: list[np.ndarray], closed: list[np.ndarray | None], obj_masks: np.ndarray,
                     fps: float, h: int, w: int, robot_masks: np.ndarray | None = None
                     ) -> tuple[np.ndarray, np.ndarray, dict]:
    """contact_t = for any gripper g, the object mask touches the gripper region (robot mask near ee_g, within
    r = CONTACT_RADIUS_FRAC * D) and (closed_g if the gripper signal is known, else the object is moving);
    object_at_rest_t = object present, smoothed centroid speed < thr, and no contact."""
    t_ = len(obj_masks)
    d_ = diag(h, w)
    r = CONTACT_RADIUS_FRAC * d_
    present = obj_masks.reshape(t_, -1).any(1)
    cen = centroids(obj_masks)
    speed = object_speed(cen, fps)
    moving = np.nan_to_num(speed, nan=0.0) >= AT_REST_SPEED_FRAC_PER_S * d_
    contact = np.zeros(t_, bool)
    near_any = np.zeros(t_, bool)
    for ee, cl in zip(ee_points, closed):
        near = gripper_region_distance(ee, obj_masks, robot_masks) < r
        near_any |= near
        gate = np.asarray(cl, bool) if cl is not None else moving
        contact |= near & gate & present
    contact = debounce(contact)
    rest = present & ~moving & ~contact
    rest = debounce(rest) & present
    stats = {"contact_frac": float(contact.mean()) if t_ else 0.0, "at_rest_frac": float(rest.mean()) if t_ else 0.0,
             "near_frac": float(near_any.mean()) if t_ else 0.0, "contact_radius_px": round(r, 2),
             "rest_speed_thr_px_per_s": round(AT_REST_SPEED_FRAC_PER_S * d_, 2)}
    return contact, rest, stats


def mask_stats(masks: np.ndarray) -> dict:
    t_ = len(masks)
    area = masks.reshape(t_, -1).mean(1)
    nonempty = area > 0
    ious = []
    for a, b in zip(masks[:-1], masks[1:]):
        u = (a | b).sum()
        if u:
            ious.append((a & b).sum() / u)
    return {"coverage": float(nonempty.mean()) if t_ else 0.0,
            "area_median": float(np.median(area[nonempty])) if nonempty.any() else 0.0,
            "area_max": float(area.max()) if t_ else 0.0,
            "temporal_iou_median": float(np.median(ious)) if ious else 0.0}


def keypoints_in_mask(kp: np.ndarray, vis: np.ndarray, masks: np.ndarray, radius: int) -> float | None:
    """Fraction of visible (finite, in-frame) keypoints that fall inside the dilated mask."""
    t_, k_ = kp.shape[:2]
    h, w = masks.shape[1:]
    hits = n = 0
    for t in range(t_):
        m = None
        for k in range(k_):
            p = kp[t, k]
            if not vis[t, k] or not np.isfinite(p).all():
                continue
            x, y = int(round(float(p[0]))), int(round(float(p[1])))
            if not (0 <= x < w and 0 <= y < h):
                continue
            if m is None:
                m = dilate(masks[t], radius)
            n += 1
            hits += bool(m[y, x])
    return hits / n if n else None


def robot_quality(st: dict, moving_camera: bool = False) -> tuple[bool, list[str]]:
    """Mask-only gate. Calibrated keypoint agreement is reported separately (``kp_agreement``) because a
    disagreement can come from the calibration rather than the mask (DROID uses nominal intrinsics)."""
    why = []
    cov = ROBOT_MIN_COVERAGE_MOVING if moving_camera else ROBOT_MIN_COVERAGE
    if st["coverage"] < cov:
        why.append(f"coverage {st['coverage']:.2f} < {cov}")
    lo, hi = ROBOT_AREA_RANGE
    if not lo <= st["area_median"] <= hi:
        why.append(f"area_median {st['area_median']:.3f} outside [{lo}, {hi}]")
    if st["temporal_iou_median"] < ROBOT_MIN_TEMPORAL_IOU:
        why.append(f"temporal_iou {st['temporal_iou_median']:.2f} < {ROBOT_MIN_TEMPORAL_IOU}")
    return not why, why


def kp_agreement(kp_in_mask: float | None) -> tuple[bool | None, list[str]]:
    if kp_in_mask is None:
        return None, []
    if kp_in_mask < ROBOT_MIN_KP_IN_MASK:
        return False, [f"calibrated keypoints inside robot mask {kp_in_mask:.2f} < {ROBOT_MIN_KP_IN_MASK} "
                       "(calibration offset or wrong mask)"]
    return True, []


def containment(a: np.ndarray, b: np.ndarray) -> float:
    """Median over frames where both are non-empty of |a ∩ b| / |a|; 0 if never co-present."""
    fa = a.reshape(len(a), -1)
    fb = b.reshape(len(b), -1)
    na = fa.sum(1)
    both = (na > 0) & (fb.sum(1) > 0)
    if not both.any():
        return 0.0
    inter = (fa[both] & fb[both]).sum(1)
    return float(np.median(inter / na[both]))


def object_quality(st: dict) -> tuple[bool, list[str]]:
    why = []
    if st["coverage"] < OBJECT_MIN_COVERAGE:
        why.append(f"coverage {st['coverage']:.2f} < {OBJECT_MIN_COVERAGE}")
    if st["area_median"] > OBJECT_MAX_AREA:
        why.append(f"area_median {st['area_median']:.3f} > {OBJECT_MAX_AREA}")
    return not why, why


def mask_tip(mask: np.ndarray, edge: int = 2) -> np.ndarray:
    """End-effector proxy: the mask pixel farthest from where the mask touches the image border (the arm
    enters the view there); NaN if the mask is empty, mask centroid if it does not touch the border."""
    import cv2

    if not mask.any():
        return np.array([np.nan, np.nan], np.float32)
    h, w = mask.shape
    border = np.zeros_like(mask)
    border[:edge], border[-edge:], border[:, :edge], border[:, -edge:] = True, True, True, True
    contact = mask & border
    if not contact.any():
        return mask_centroid(mask)
    dt = cv2.distanceTransform((~contact).astype(np.uint8), cv2.DIST_L2, 3)
    dt[~mask] = -1
    y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
    return np.array([x, y], np.float32)


def split_arms(mask: np.ndarray, n: int) -> list[np.ndarray]:
    """n=1: [mask]; n=2: the two largest connected components ordered by x (left first), or the mask split
    at the image centre when it is a single component."""
    import cv2

    if n == 1:
        return [mask]
    k, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    comps = sorted(range(1, k), key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:2]
    if len(comps) == 2 and stats[comps[1], cv2.CC_STAT_AREA] > 0.1 * stats[comps[0], cv2.CC_STAT_AREA]:
        parts = [lab == i for i in comps]
        return sorted(parts, key=lambda m: np.nonzero(m)[1].mean())
    half = mask.shape[1] // 2
    left, right = mask.copy(), mask.copy()
    left[:, half:] = False
    right[:, :half] = False
    return [left, right]


def mask_tip_track(masks: np.ndarray, n_arms: int) -> list[np.ndarray]:
    """(T, 2) per-frame mask-tip track per arm (left first)."""
    t_ = len(masks)
    out = [np.full((t_, 2), np.nan, np.float32) for _ in range(n_arms)]
    for t in range(t_):
        for i, part in enumerate(split_arms(masks[t], n_arms)):
            out[i][t] = mask_tip(part)
    return out


def track_in_mask(tracks: np.ndarray, visible: np.ndarray, masks: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame in-(dilated)-mask flag (T, N) and per-point in-mask rate over frames where the mask exists."""
    t_, n_ = tracks.shape[:2]
    h, w = masks.shape[1:]
    inside = np.zeros((t_, n_), bool)
    has = masks.reshape(t_, -1).any(1)
    for t in range(t_):
        if not has[t]:
            continue
        m = dilate(masks[t], radius)
        x = np.clip(np.round(tracks[t, :, 0]).astype(int), 0, w - 1)
        y = np.clip(np.round(tracks[t, :, 1]).astype(int), 0, h - 1)
        ok = np.isfinite(tracks[t]).all(-1) & (tracks[t, :, 0] >= 0) & (tracks[t, :, 0] < w) \
            & (tracks[t, :, 1] >= 0) & (tracks[t, :, 1] < h)
        inside[t] = ok & m[y, x]
    denom = max(1, int(has.sum()))
    rate = (inside & visible).sum(0) / denom
    return inside, rate
