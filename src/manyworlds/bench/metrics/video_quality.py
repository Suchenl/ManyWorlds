"""Video-quality metrics v9 (report-only): robot-region fidelity against the source, LPIPS on the region an edit
must leave alone, flow-warping temporal error in excess of the source, and worst-window statistics of the per-frame
curves.

Inputs follow the v8 motion check: generated frames aligned to the source frame indices (``align_to_source``), both
videos strided to at most ``kp_redesign_track.MAX_FRAMES`` analysis frames. Masks are SOURCE GT masks on the same
grid. Every metric keeps its per-frame curve; ``summarize`` reduces a curve to its mean and its worst window of
``WINDOW`` contiguous analysis frames. Model wrappers (LPIPS, RAFT) import torch lazily.

  robot_psnr / robot_ssim        RGB PSNR / grey SSIM inside the source robot mask
  robot_psnr_ln / robot_ssim_ln  the same after matching the generated grey frame to the source mean / std inside the
                                 mask (per frame): lighting edits may re-shade the robot
  robot_lpips_black              whole-image LPIPS (AlexNet) of both frames with everything outside the mask painted black
  keep_lpips_black               object / robot_appearance only: whole-image LPIPS with the edit region painted black
  warp_robot / warp_bg           mean |I_{t+1} - warp(I_t)| (0-255 RGB) with the SOURCE flow t+1 -> t on
                                 forward-backward-consistent pixels, generated minus source, inside the robot mask /
                                 outside the dilated robot + object masks
  warp_robot_rel / warp_bg_rel   the same with each error divided by the mean intensity of that video's frame t+1

Appearance-invariant structure (``structure_curves``; monocular relative disparity, e.g. Depth Anything V2):
  robot_depth_err / object_depth_err  mean |a * D_gen + b - D_src| / median robot D_src inside the source robot /
                                 object mask, (a, b) one trimmed least-squares fit per clip on the dilated robot +
                                 object region (minus the edit region for object edits)
  robot_edge_f                   Canny edge F-score (tolerance EDGE_TOL_FRAC * diagonal) of the luma-matched generated
                                 grey frame vs the source inside the dilated robot mask
  robot_depth_edge_f             the same on the disparity maps (silhouette / occlusion edges)
Hallucinated content (geometric signal, outside the source robot + object support of the WHOLE clip, dilated):
  ghost_motion                   fraction of those pixels where the generated flow t+1 -> t moves (> GHOST_FLOW_FRAC *
                                 diagonal) and differs from the source flow by as much
  ghost_depth                    fraction of those pixels where the aligned generated disparity is nearer than the
                                 source by > GHOST_DEPTH_DELTA * median robot disparity

Family applicability (``gate_applicable``): every key is reported for every family where it is defined; pixel
fidelity of the robot (PSNR / SSIM / LPIPS-black) is preservation evidence only where the edit must not re-shade the
robot (material, clutter, object; scene partly), not for lighting / robot_appearance.
"""

from __future__ import annotations

import numpy as np

from . import motion_check as MC
from .preservation import diagonal

WINDOW = 8
MIN_WINDOW_VALID = 0.5
MIN_MASK_FRAC = 0.002
PSNR_CAP = 60.0
SSIM_SIGMA = 1.5
KEEP_DILATE_FRAC = 0.02
OBJ_KEEP_DILATE_FRAC = 0.04
OBJ_BOX_EXPAND = 1.5
BG_DILATE_FRAC = 0.02
FB_ALPHA, FB_BETA = 0.01, 0.5
MOTION_DELTA = 0.03
KEEP_FAMILIES = ("object", "robot_appearance")
DEPTH_FIT_DILATE_FRAC = 0.02
DEPTH_TRIM = 0.9
EDGE_DILATE_FRAC = 0.01
EDGE_TOL_FRAC = 0.004
EDGE_SIGMA = 1.0
CANNY_LO, CANNY_HI = 30, 90
MIN_EDGE_PX = 20
GHOST_SUPPORT_FRAC = 0.04
GHOST_FLOW_FRAC = 0.004
GHOST_DEPTH_DELTA = 0.25
GHOST_FLOW_SCALE = 0.5
# curve -> higher is better
CURVES = {"robot_psnr": True, "robot_ssim": True, "robot_psnr_ln": True, "robot_ssim_ln": True,
          "robot_lpips_black": False, "keep_lpips_black": False,
          "warp_robot": False, "warp_bg": False, "warp_robot_rel": False, "warp_bg_rel": False,
          "robot_depth_err": False, "object_depth_err": False, "robot_edge_f": True, "robot_depth_edge_f": True,
          "ghost_motion": False, "ghost_depth": False}
ROBOT_FIDELITY = ("robot_psnr", "robot_ssim", "robot_psnr_ln", "robot_ssim_ln", "robot_lpips_black")
ROBOT_PIXEL = ("robot_psnr", "robot_ssim", "robot_lpips_black")
STRUCTURE = ("robot_depth_err", "object_depth_err", "robot_edge_f", "robot_depth_edge_f", "ghost_motion",
             "ghost_depth")
# curve -> families where it is reported but is not preservation evidence (the edit may change it by design)
GATE_NA = {**{k: ("lighting", "robot_appearance") for k in ROBOT_PIXEL},
           "robot_psnr_ln": ("robot_appearance",), "object_depth_err": ("object",),
           "ghost_depth": ("clutter", "object", "scene")}
PREFIX = "v9_"


def gate_applicable(key: str, family: str | None) -> bool:
    """Whether ``v9_<curve>[_ww]`` (or the bare curve name) may gate a unit of ``family``."""
    k = key[len(PREFIX):] if key.startswith(PREFIX) else key
    k = k[:-3] if k.endswith("_ww") else k
    return family not in GATE_NA.get(k, ())


def gray(frames: np.ndarray) -> np.ndarray:
    f = frames.astype(np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def disk_dilate(masks: np.ndarray, radius: int) -> np.ndarray:
    """Per-frame ``preservation.dilate`` (same disk) with OpenCV."""
    import cv2

    if radius <= 0:
        return masks.astype(bool)
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    disk = ((xx ** 2 + yy ** 2) <= radius ** 2).astype(np.uint8)
    m = masks.astype(np.uint8)
    return np.stack([cv2.dilate(f, disk) for f in m.reshape(-1, *m.shape[-2:])]).reshape(m.shape).astype(bool)


def _enough(mask: np.ndarray) -> np.ndarray:
    m = mask.reshape(len(mask), -1)
    return m.sum(1) >= max(1, MIN_MASK_FRAC * m.shape[1])


def worst_window(x, w: int = WINDOW, hib: bool = True, min_valid: float = MIN_WINDOW_VALID) -> float | None:
    """Worst mean over ``w`` contiguous frames that are at least ``min_valid`` finite; the whole-curve mean when the
    curve is shorter than ``w``."""
    x = np.asarray(x, np.float64)
    ok = np.isfinite(x)
    if not ok.any():
        return None
    if len(x) <= w:
        return float(np.mean(x[ok]))
    c = np.concatenate([[0], np.cumsum(np.where(ok, x, 0.0))])
    n = np.concatenate([[0], np.cumsum(ok)])
    s, k = c[w:] - c[:-w], n[w:] - n[:-w]
    good = k >= max(1, min_valid * w)
    if not good.any():
        return float(np.mean(x[ok]))
    m = s[good] / k[good]
    return float(m.min() if hib else m.max())


def pooled_worst_window(hits, counts, w: int = WINDOW, min_count: int = 1) -> float | None:
    """Lowest hit rate pooled over ``w`` contiguous frames (windows with fewer than ``min_count`` samples skipped)."""
    h, c = np.asarray(hits, np.float64), np.asarray(counts, np.float64)
    if c.sum() < min_count:
        return None
    if len(c) <= w:
        return float(h.sum() / c.sum())
    hs = np.convolve(h, np.ones(w), "valid")
    cs = np.convolve(c, np.ones(w), "valid")
    good = cs >= min_count
    return float((hs[good] / cs[good]).min()) if good.any() else float(h.sum() / c.sum())


def masked_psnr(gen: np.ndarray, src: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(T,) RGB PSNR over the masked pixels (NaN where the mask is too small), capped at PSNR_CAP."""
    out = np.full(len(src), np.nan)
    for t in np.flatnonzero(_enough(mask)):
        d = gen[t][mask[t]].astype(np.float64) - src[t][mask[t]].astype(np.float64)
        mse = float(np.mean(d * d))
        out[t] = PSNR_CAP if mse <= 0 else min(PSNR_CAP, 10 * np.log10(255.0 ** 2 / mse))
    return out


def ssim_map(a: np.ndarray, b: np.ndarray, sigma: float = SSIM_SIGMA) -> np.ndarray:
    """SSIM map of two (H, W) grey images in 0-255 (Gaussian window)."""
    import cv2

    a, b = a.astype(np.float64), b.astype(np.float64)
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), sigma)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ma, mb = blur(a), blur(b)
    va, vb, cab = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    return ((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))


def masked_ssim(gen_gray: np.ndarray, src_gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full(len(src_gray), np.nan)
    for t in np.flatnonzero(_enough(mask)):
        out[t] = float(ssim_map(gen_gray[t], src_gray[t])[mask[t]].mean())
    return out


def match_luma(gen_gray: np.ndarray, src_gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Generated grey frames with an affine per-frame map so their masked mean / std equal the source's."""
    out = gen_gray.astype(np.float32).copy()
    for t in np.flatnonzero(_enough(mask)):
        g, s = gen_gray[t][mask[t]], src_gray[t][mask[t]]
        out[t] = (gen_gray[t] - g.mean()) / max(float(g.std()), 1e-3) * float(s.std()) + float(s.mean())
    return np.clip(out, 0, 255)


def paint_black(frames: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Pixels where ``mask`` is True become 0."""
    out = frames.copy()
    out[mask.astype(bool)] = 0
    return out


def keep_region(family: str, robot_mask: np.ndarray, object_mask: np.ndarray | None) -> np.ndarray | None:
    """(T, H, W) pixels the edit must leave unchanged (object / robot_appearance), else None. object: outside the
    dilated source object mask and its per-frame box expanded by OBJ_BOX_EXPAND (the new object may be larger)."""
    t_, h, w = robot_mask.shape
    d = diagonal(h, w)
    if family == "robot_appearance":
        return ~disk_dilate(robot_mask, int(round(KEEP_DILATE_FRAC * d)))
    if family != "object" or object_mask is None or not object_mask.any():
        return None
    om = object_mask.astype(bool)
    edit = disk_dilate(om, int(round(OBJ_KEEP_DILATE_FRAC * d)))
    for t in range(t_):
        ys, xs = np.nonzero(om[t])
        if not len(ys):
            continue
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        hw, hh = (xs.max() - xs.min() + 1) * OBJ_BOX_EXPAND / 2, (ys.max() - ys.min() + 1) * OBJ_BOX_EXPAND / 2
        edit[t, max(0, int(cy - hh)):int(np.ceil(cy + hh)), max(0, int(cx - hw)):int(np.ceil(cx + hw))] = True
    return ~edit


def background_region(robot_mask: np.ndarray, object_mask: np.ndarray | None) -> np.ndarray:
    fg = robot_mask.astype(bool) | (object_mask.astype(bool) if object_mask is not None else False)
    return ~disk_dilate(fg, int(round(BG_DILATE_FRAC * diagonal(*robot_mask.shape[1:]))))


def backward_warp(frames: np.ndarray, flow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """frames (N, H, W[, C]) sampled at x + flow[n](x) (bilinear) -> (warped float32, in-bounds mask)."""
    import cv2

    n, h, w = flow.shape[:3]
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out, inb = [], []
    for i in range(n):
        mx, my = xx + flow[i, ..., 0], yy + flow[i, ..., 1]
        out.append(cv2.remap(frames[i].astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        inb.append((mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1))
    return np.stack(out), np.stack(inb)


def fb_consistent(bw: np.ndarray, fw: np.ndarray) -> np.ndarray:
    """(N, H, W) pixels of frame t+1 whose flow to t (``bw``) is undone by the flow t -> t+1 (``fw``) at the target."""
    fws, inb = backward_warp(fw, bw)
    s = bw + fws
    return inb & ((s ** 2).sum(-1) < FB_ALPHA * ((bw ** 2).sum(-1) + (fws ** 2).sum(-1)) + FB_BETA)


def warp_error(frames: np.ndarray, bw: np.ndarray, valid: np.ndarray, region: np.ndarray, rel: bool = False,
               warped: np.ndarray | None = None) -> np.ndarray:
    """(T-1,) mean |I_{t+1} - warp(I_t)| over ``region[t+1] & valid[t]`` (NaN where too small); ``rel`` divides by the
    mean intensity of I_{t+1} over the same pixels. ``warped``: precomputed ``backward_warp(frames[:-1], bw)[0]``."""
    if warped is None:
        warped, _ = backward_warp(frames[:-1], bw)
    nxt = frames[1:].astype(np.float32)
    m = valid & region[1:].astype(bool)
    out = np.full(len(nxt), np.nan)
    for t in np.flatnonzero(_enough(m)):
        a = nxt[t][m[t]]
        e = float(np.abs(a - warped[t][m[t]]).mean())
        out[t] = e / max(float(a.mean()), 1.0) if rel else e
    return out


def temporal_curves(gen: np.ndarray, src: np.ndarray, bw: np.ndarray, fw: np.ndarray, robot_mask: np.ndarray,
                    object_mask: np.ndarray | None) -> dict[str, np.ndarray]:
    """Generated-minus-source warping error with the source flow (``bw``: t+1 -> t, ``fw``: t -> t+1, (T-1, H, W, 2))."""
    valid = fb_consistent(bw, fw)
    regions = {"robot": robot_mask.astype(bool), "bg": background_region(robot_mask, object_mask)}
    wg, ws = backward_warp(gen[:-1], bw)[0], backward_warp(src[:-1], bw)[0]
    out = {}
    for name, reg in regions.items():
        for rel in (False, True):
            k = f"warp_{name}" + ("_rel" if rel else "")
            out[k] = (warp_error(gen, bw, valid, reg, rel, warped=wg)
                      - warp_error(src, bw, valid, reg, rel, warped=ws))
    return out


def robot_fidelity_curves(gen: np.ndarray, src: np.ndarray, robot_mask: np.ndarray, lpips_fn=None
                          ) -> dict[str, np.ndarray]:
    rm = robot_mask.astype(bool)
    gg, sg = gray(gen), gray(src)
    out = {"robot_psnr": masked_psnr(gen, src, rm), "robot_ssim": masked_ssim(gg, sg, rm)}
    gl = match_luma(gg, sg, rm)
    out["robot_psnr_ln"] = masked_psnr(np.repeat(gl[..., None], 3, -1), np.repeat(sg[..., None], 3, -1), rm)
    out["robot_ssim_ln"] = masked_ssim(gl, sg, rm)
    if lpips_fn is not None:
        c = np.asarray(lpips_fn(paint_black(gen, ~rm), paint_black(src, ~rm)), np.float64)
        out["robot_lpips_black"] = np.where(_enough(rm), c, np.nan)
    return out


def fit_scale_shift(x: np.ndarray, y: np.ndarray, trim: float = DEPTH_TRIM) -> tuple[float, float]:
    """(a, b) minimising |a x + b - y|^2, refitted once on the ``trim`` fraction of smallest residuals."""
    x, y = np.asarray(x, np.float64).ravel(), np.asarray(y, np.float64).ravel()
    if len(x) < 2 or np.ptp(x) <= 0:
        return 1.0, float(np.mean(y) - np.mean(x)) if len(x) else 0.0
    a, b = np.polyfit(x, y, 1)
    r = np.abs(a * x + b - y)
    keep = r <= np.quantile(r, trim)
    if keep.sum() >= 2 and np.ptp(x[keep]) > 0:
        a, b = np.polyfit(x[keep], y[keep], 1)
    return float(a), float(b)


def edge_map(img: np.ndarray, sigma: float = EDGE_SIGMA) -> np.ndarray:
    """Canny edges of one (H, W) 0-255 image after a Gaussian blur."""
    import cv2

    b = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.float32), (0, 0), sigma)
    return cv2.Canny(b.round().astype(np.uint8), CANNY_LO, CANNY_HI) > 0


def edge_f(a: np.ndarray, b: np.ndarray, region: np.ndarray, tol: float) -> float:
    """F-score of edge maps ``a`` vs ``b`` inside ``region``: an edge pixel matches if the other map has an edge within
    ``tol`` px (NaN when both have fewer than MIN_EDGE_PX edge pixels there)."""
    import cv2

    ea, eb = a & region, b & region
    na, nb = int(ea.sum()), int(eb.sum())
    if na < MIN_EDGE_PX and nb < MIN_EDGE_PX:
        return float("nan")
    if not na or not nb:
        return 0.0
    da = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 3)
    db = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 3)
    p, r = float((db[ea] <= tol).mean()), float((da[eb] <= tol).mean())
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def to_u8(d: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((d - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255)


def upsample_flow(flow: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """(N, h, w, 2) flow in pixels of the small grid -> (N, H, W, 2) bilinear, in pixels of the (H, W) grid."""
    import cv2

    n, h, w = flow.shape[:3]
    if (h, w) == tuple(hw):
        return flow
    sx, sy = hw[1] / w, hw[0] / h
    out = np.stack([cv2.resize(f, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR) for f in flow])
    return out * np.asarray([sx, sy], np.float32)


def support_region(robot_mask: np.ndarray, object_mask: np.ndarray | None, frac: float = GHOST_SUPPORT_FRAC
                   ) -> np.ndarray:
    """(H, W) dilated union over the whole clip of the source robot (+ object) masks."""
    u = robot_mask.astype(bool).any(0)
    if object_mask is not None:
        u = u | object_mask.astype(bool).any(0)
    return disk_dilate(u[None], int(round(frac * diagonal(*u.shape))))[0]


def structure_curves(gen: np.ndarray, src: np.ndarray, d_gen: np.ndarray, d_src: np.ndarray, robot_mask: np.ndarray,
                     object_mask: np.ndarray | None, family: str, flow_gen: np.ndarray | None = None,
                     flow_src: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Depth / edge structure of the robot (and the manipulated object) and the hallucination signal. ``d_*``: (T, H, W)
    relative disparity (larger = nearer); ``flow_*``: (T-1, H, W, 2) flow t+1 -> t of each video."""
    T, h, w = robot_mask.shape
    d = diagonal(h, w)
    rm = robot_mask.astype(bool)
    om = None if object_mask is None or not object_mask.any() else object_mask.astype(bool)
    fg = rm | om if om is not None else rm
    fit = disk_dilate(fg, int(round(DEPTH_FIT_DILATE_FRAC * d)))
    if family == "object" and om is not None:
        fit &= ~disk_dilate(om, int(round(OBJ_KEEP_DILATE_FRAC * d)))
    out: dict[str, np.ndarray] = {}
    ok = _enough(rm)
    if fit.sum() < 2 or not ok.any():
        return out
    a, b = fit_scale_shift(d_gen[fit], d_src[fit])
    dg = a * d_gen.astype(np.float64) + b
    ds = d_src.astype(np.float64)
    scale = max(float(np.median(ds[rm])), 1e-6)
    err = np.abs(dg - ds) / scale

    def region_mean(m):
        c = np.full(T, np.nan)
        for t in np.flatnonzero(_enough(m)):
            c[t] = float(err[t][m[t]].mean())
        return c

    out["robot_depth_err"] = region_mean(rm)
    if om is not None and family != "object":
        out["object_depth_err"] = region_mean(om)
    er = disk_dilate(rm, int(round(EDGE_DILATE_FRAC * d)))
    tol = max(1.0, EDGE_TOL_FRAC * d)
    gl, sg = match_luma(gray(gen), gray(src), rm), gray(src)
    lo, hi = np.quantile(ds[fit], [0.02, 0.98])
    ef, def_ = np.full(T, np.nan), np.full(T, np.nan)
    for t in np.flatnonzero(ok):
        ef[t] = edge_f(edge_map(gl[t]), edge_map(sg[t]), er[t], tol)
        def_[t] = edge_f(edge_map(to_u8(dg[t], lo, hi)), edge_map(to_u8(ds[t], lo, hi)), er[t], tol)
    out["robot_edge_f"], out["robot_depth_edge_f"] = ef, def_
    outside = ~support_region(rm, om)
    if outside.sum() >= MIN_MASK_FRAC * h * w:
        out["ghost_depth"] = ((dg - ds) > GHOST_DEPTH_DELTA * scale)[:, outside].mean(1)
        if flow_gen is not None and flow_src is not None:
            tau = GHOST_FLOW_FRAC * d
            mg = np.linalg.norm(flow_gen, axis=-1)
            diff = np.linalg.norm(flow_gen - flow_src, axis=-1)
            out["ghost_motion"] = ((mg > tau) & (diff > tau))[:, outside].mean(1)
    return out


def fidelity_curves(gen: np.ndarray, src: np.ndarray, robot_mask: np.ndarray, family: str,
                    object_mask: np.ndarray | None = None, lpips_fn=None) -> dict[str, np.ndarray]:
    """Per-frame robot-region fidelity and keep-region LPIPS. ``lpips_fn`` maps two (B, H, W, 3) uint8 batches to (B,)
    distances; without it the LPIPS curves are not computed."""
    out = robot_fidelity_curves(gen, src, robot_mask, lpips_fn)
    keep = keep_region(family, robot_mask.astype(bool), object_mask)
    if keep is not None and lpips_fn is not None:
        c = np.asarray(lpips_fn(paint_black(gen, ~keep), paint_black(src, ~keep)), np.float64)
        out["keep_lpips_black"] = np.where(_enough(keep), c, np.nan)
    return out


def sym_pck_curve(gen: dict, src: dict, gt_vis: np.ndarray, diag: float,
                  delta: float = MOTION_DELTA) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame (hits, counts) of the v8 symmetric PCK: hits.sum() / counts.sum() is ``sym_pck03`` of
    ``motion_check.symmetric_scores``."""
    T = len(gen["kf"])
    pairs = MC._pair(gen, src, diag)
    own = MC._split(pairs, T)
    hits, counts = np.zeros(T), np.zeros(T)
    for (j, p), tg, ts in pairs:
        m = own[(j, p)] & gt_vis[:, j].astype(bool)
        if not m.any():
            continue
        err = np.linalg.norm(tg["tr"] - ts["tr"], axis=-1) / diag
        hits += m & (err < delta)
        counts += m
    return hits, counts


def summarize(curves: dict[str, np.ndarray], family: str | None = None) -> dict[str, float | None]:
    """``v9_<curve>`` (mean over finite frames) and ``v9_<curve>_ww`` (worst window) for every known curve, for every
    family (``gate_applicable`` says which may gate); keep_lpips_black is None for families that edit the whole
    frame."""
    out: dict[str, float | None] = {}
    for k, hib in CURVES.items():
        c = curves.get(k)
        na = k == "keep_lpips_black" and family not in KEEP_FAMILIES
        if na or c is None or not np.isfinite(np.asarray(c, float)).any():
            out[PREFIX + k] = out[PREFIX + k + "_ww"] = None
            continue
        c = np.asarray(c, np.float64)
        out[PREFIX + k] = float(np.nanmean(c))
        out[PREFIX + k + "_ww"] = worst_window(c, hib=hib)
    if "motion_hits" in curves:
        h, n = np.asarray(curves["motion_hits"]), np.asarray(curves["motion_counts"])
        out[PREFIX + "motion_sym_pck03"] = float(h.sum() / n.sum()) if n.sum() else None
        out[PREFIX + "motion_sym_pck03_ww"] = pooled_worst_window(h, n, min_count=WINDOW)
    return out


def frame_luma(frames: np.ndarray, k: int = 8) -> float:
    """``verify.exposure.mean_luma`` on in-memory RGB frames: mean grey of ``k`` frames spread over the clip."""
    idx = np.round(np.linspace(0.04, 0.96, k) * (len(frames) - 1)).astype(int)
    return float(np.mean([gray(frames[i:i + 1]).mean() for i in idx]))


class LPIPSAlex:
    """Callable (B, H, W, 3) uint8 x2 -> (B,) LPIPS (AlexNet, v0.1). Needs the ``lpips`` package on the path and the
    torchvision AlexNet weights in $TORCH_HOME."""

    def __init__(self, device: str = "cuda", batch: int = 16):
        import lpips
        import torch

        self.torch, self.device, self.batch = torch, device, batch
        self.model = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    def __call__(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(a), self.batch):
                x = [torch.from_numpy(np.ascontiguousarray(v[i:i + self.batch])).to(self.device)
                     .permute(0, 3, 1, 2).float() / 127.5 - 1 for v in (a, b)]
                out.append(self.model(*x).reshape(-1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


class RAFTFlow:
    """torchvision RAFT-large (C_T_SKHT_V2). ``pairs(frames)`` -> (bw, fw): flows t+1 -> t and t -> t+1, (T-1, H, W, 2)
    in pixels; H, W must be multiples of 8."""

    def __init__(self, device: str = "cuda", batch: int = 8, iters: int = 12):
        import torch
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

        self.torch, self.device, self.batch, self.iters = torch, device, batch, iters
        self.model = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).to(device).eval()

    def _flow(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(a), self.batch):
                x = [torch.from_numpy(np.ascontiguousarray(v[i:i + self.batch])).to(self.device)
                     .permute(0, 3, 1, 2).float() / 127.5 - 1 for v in (a, b)]
                out.append(self.model(*x, num_flow_updates=self.iters)[-1].permute(0, 2, 3, 1).float().cpu().numpy())
        return np.concatenate(out)

    def pairs(self, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._flow(frames[1:], frames[:-1]), self._flow(frames[:-1], frames[1:])

    def backward(self, frames: np.ndarray) -> np.ndarray:
        return self._flow(frames[1:], frames[:-1])


class DepthAnythingV2:
    """Callable (T, H, W, 3) uint8 -> (T, H, W) float32 relative disparity (Hugging Face Depth Anything V2 checkpoint,
    per frame, long side ``size`` rounded to multiples of 14, bilinear back to H, W)."""

    MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    def __init__(self, path: str, device: str = "cuda", batch: int = 16, size: int = 518):
        import torch
        from transformers import AutoModelForDepthEstimation

        self.torch, self.device, self.batch, self.size = torch, device, batch, size
        self.model = AutoModelForDepthEstimation.from_pretrained(path).to(device).eval()
        self.mean = torch.tensor(self.MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(self.STD, device=device).view(1, 3, 1, 1)

    def __call__(self, frames: np.ndarray) -> np.ndarray:
        torch, F = self.torch, self.torch.nn.functional
        h, w = frames.shape[1:3]
        s = self.size / max(h, w)
        hh, ww = max(14, int(round(h * s / 14)) * 14), max(14, int(round(w * s / 14)) * 14)
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(frames), self.batch):
                x = torch.from_numpy(np.ascontiguousarray(frames[i:i + self.batch])).to(self.device)
                x = x.permute(0, 3, 1, 2).float() / 255.0
                x = (F.interpolate(x, (hh, ww), mode="bicubic", align_corners=False) - self.mean) / self.std
                d = self.model(pixel_values=x).predicted_depth[:, None].float()
                out.append(F.interpolate(d, (h, w), mode="bilinear", align_corners=False)[:, 0].cpu().numpy())
        return np.concatenate(out).astype(np.float32)
