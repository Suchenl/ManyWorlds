"""Camera view consistency: does the generated video keep the source framing?

K source frames (uniform) are paired with the proportionally aligned generated frames. SIFT on CLAHE grey, ratio-test
matches, RANSAC similarity; frame error = mean displacement of the image corners / diagonal; ``view_err`` = median over
matched frames, ``match_frac`` = matched frames / K. When fewer than half the frames match (re-textured scenes), an
ECC affine fit on gradient magnitude gives ``struct_err`` / ``struct_cc``. Thresholds live in gate_rule_v3.json.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

K = 12
MIN_INL = 20
MIN_SIDE = 360
MIN_MATCH_FRAC = 0.5
_sift = cv2.SIFT_create(nfeatures=3000)
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def n_frames(path: Path) -> int:
    return int(cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FRAME_COUNT))


def read_frames(path: Path, idx) -> list:
    cap = cv2.VideoCapture(str(path))
    out = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        out.append(f if ok else None)
    return out


def _prep(img, hw):
    img = cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
    s = max(1.0, MIN_SIDE / min(hw))
    if s > 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    return _clahe.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))


def frame_err(src, gen):
    """(corner displacement / diagonal, inliers) of the RANSAC similarity mapping gen onto src; None if unmatched."""
    hw = src.shape[:2]
    a, b = _prep(src, hw), _prep(gen, hw)
    ka, da = _sift.detectAndCompute(a, None)
    kb, db = _sift.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < MIN_INL or len(kb) < MIN_INL:
        return None, 0
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(db, da, k=2)
    good = [p[0] for p in m if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    if len(good) < MIN_INL:
        return None, len(good)
    pb = np.float32([kb[g.queryIdx].pt for g in good])
    pa = np.float32([ka[g.trainIdx].pt for g in good])
    h, w = a.shape
    A, inl = cv2.estimateAffinePartial2D(pb, pa, method=cv2.RANSAC, ransacReprojThreshold=0.006 * np.hypot(h, w),
                                        maxIters=4000, confidence=0.995)
    n = int(inl.sum()) if inl is not None else 0
    if A is None or n < MIN_INL:
        return None, n
    c = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    return float(np.linalg.norm(c @ A[:, :2].T + A[:, 2] - c, axis=1).mean() / np.hypot(h, w)), n


def unit_err(src_frames, gen_frames):
    errs = [frame_err(s, g)[0] for s, g in zip(src_frames, gen_frames) if s is not None and g is not None]
    ok = [e for e in errs if e is not None]
    return (float(np.median(ok)) if ok else None), len(ok) / max(1, len(errs))


def _grad(img, hw):
    g = cv2.cvtColor(cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.5)
    m = cv2.GaussianBlur(cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)), (0, 0), 2.0)
    return (m - m.mean()) / (m.std() + 1e-6)


def struct_frame_err(src, gen, width=192):
    """Appearance-independent fallback: ECC affine on gradient magnitude -> (corner displacement / diagonal, cc)."""
    h, w = src.shape[:2]
    hw = (int(round(width * h / w)), width)
    a, b = _grad(src, hw), _grad(gen, hw)
    try:
        cc, A = cv2.findTransformECC(a, b, np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5), None, 5)
    except cv2.error:
        return None, 0.0
    H, W = hw
    c = np.float32([[0, 0], [W, 0], [0, H], [W, H]])
    return float(np.linalg.norm(c @ A[:, :2].T + A[:, 2] - c, axis=1).mean() / np.hypot(H, W)), float(cc)


def struct_unit_err(src_frames, gen_frames):
    r = [struct_frame_err(s, g) for s, g in zip(src_frames, gen_frames) if s is not None and g is not None]
    e = [x for x, _ in r if x is not None]
    return (float(np.median(e)) if e else None), (float(np.median([c for _, c in r])) if r else 0.0)


def check(src_mp4: Path, gen_mp4: Path) -> dict:
    """Gate inputs ``view_err``, ``match_frac`` and, below MIN_MATCH_FRAC, ``struct_err`` / ``struct_cc``."""
    T, G = n_frames(src_mp4), n_frames(gen_mp4)
    js = np.linspace(0, T - 1, K).round().astype(int)
    gs = np.round(js * (G - 1) / max(1, T - 1)).astype(int)
    S, Gf = read_frames(src_mp4, js), read_frames(gen_mp4, gs)
    e, mf = unit_err(S, Gf)
    out = {"view_err": e, "match_frac": round(mf, 2)}
    if mf < MIN_MATCH_FRAC:
        out["struct_err"], out["struct_cc"] = struct_unit_err(S, Gf)
    return out
