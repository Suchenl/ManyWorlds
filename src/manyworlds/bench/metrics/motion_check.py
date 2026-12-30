"""Robot-motion check candidates (gate v8 study): the same tracker on the source and the generated video, compared
with each other instead of with GT, with forward-backward cycle consistency deciding which tracks are trusted.

Inputs are the per-video dicts written by ``scripts/kp_redesign_track.py``: ``kf`` / ``kb`` keypoint tracks from
the frame-0 / last-frame GT keypoints (forward / backward pass), ``fb`` / ``bf`` their cycle tracks, and the coarse
dense fields ``F`` / ``B`` (+ ``Fv`` / ``Bv``). All errors are normalised by the frame diagonal D.
"""

from __future__ import annotations

import numpy as np

from .preservation import keypoint_groups

CYCLE_TOL = 0.03       # a track is trusted when its forward-backward cycle error stays below this (x D) ...
CYCLE_FRAC = 0.9       # ... on at least this share of its frames
PCK_TOL = 0.05
SUSTAIN = 0.15         # window (share of the clip) for the sustained-deviation statistic


def _cyc(a: np.ndarray, b: np.ndarray, diag: float) -> np.ndarray:
    return np.linalg.norm(a - b, axis=-1) / diag


def keypoint_tracks(d: dict, diag: float) -> list[dict]:
    """One entry per (keypoint, pass) whose query was valid: track (T, 2), cycle error (T,), visibility (T,)."""
    out = []
    for pas, tr, cy, vis in (("f", d["kf"], d["fb"], d["kfv"]), ("b", d["kb"], d["bf"], d["kbv"])):
        for j in range(tr.shape[1]):
            if not np.isfinite(tr[:, j]).all():
                continue
            out.append({"j": j, "pass": pas, "tr": tr[:, j], "cyc": _cyc(tr[:, j], cy[:, j], diag),
                        "vis": vis[:, j] > 0.1})
    return out


def trusted(track: dict, tol: float = CYCLE_TOL, frac: float = CYCLE_FRAC) -> bool:
    c = track["cyc"]
    c = c[np.isfinite(c)]
    return bool(len(c)) and float(np.mean(c < tol)) >= frac


def _pair(gen: dict, src: dict, diag: float):
    g = {(t["j"], t["pass"]): t for t in keypoint_tracks(gen, diag)}
    s = {(t["j"], t["pass"]): t for t in keypoint_tracks(src, diag)}
    return [(k, g[k], s[k]) for k in sorted(set(g) & set(s))]


def _split(pairs, T: int):
    """Per keypoint, frames each pass owns: forward up to the middle, backward after (or the whole clip alone)."""
    have = {}
    for (j, p), *_ in pairs:
        have.setdefault(j, set()).add(p)
    own = {}
    half = np.arange(T) < T // 2
    for j, ps in have.items():
        if ps == {"f", "b"}:
            own[(j, "f")], own[(j, "b")] = half, ~half
        else:
            own[(j, next(iter(ps)))] = np.ones(T, bool)
    return own


def symmetric_scores(gen: dict, src: dict, gt_vis: np.ndarray, names, diag: float,
                     tol: float = CYCLE_TOL, frac: float = CYCLE_FRAC) -> dict:
    """Candidate statistics for one unit. gt_vis: (T, K) GT keypoint visibility (strided like the tracks)."""
    T = len(gen["kf"])
    pairs = _pair(gen, src, diag)
    own = _split(pairs, T)
    groups = keypoint_groups(names)
    ee_idx = {g.ee for g in groups if g.ee is not None}
    tip_idx = {i for g in groups if g.tips for i in g.tips}
    arm_of = {}
    for a, g in enumerate(groups):
        for i in ([g.ee] if g.ee is not None else []) + (list(g.tips) if g.tips else []):
            arm_of[i] = a
    rows = []   # per (keypoint, pass): err (T,), frames mask, trusted flags
    for (j, p), tg, ts in pairs:
        m = own[(j, p)] & gt_vis[:, j].astype(bool)
        if not m.any():
            continue
        err = np.linalg.norm(tg["tr"] - ts["tr"], axis=-1) / diag
        rows.append({"j": j, "p": p, "err": err, "m": m, "tg": trusted(tg, tol, frac), "ts": trusted(ts, tol, frac),
                     "cg": tg["cyc"], "cs": ts["cyc"]})
    out: dict = {"n_tracks": len(rows)}
    n_vis = int(gt_vis.astype(bool).sum())
    if not rows:
        return out

    def pck(sel, framewise=False, delta=PCK_TOL):
        e = []
        for r in sel:
            m = r["m"]
            if framewise:
                m = m & (r["cg"] < tol) & (r["cs"] < tol)
            e.append(r["err"][m])
        e = np.concatenate(e) if e else np.zeros(0)
        return (float(np.mean(e < delta)) if len(e) else None), int(len(e))

    out["sym_pck"], n_all = pck(rows)
    out["sym_cov_all"] = n_all / max(n_vis, 1)
    # track-level: share of (keypoint, pass) tracks whose median error over their frames is below PCK_TOL
    med = [float(np.median(r["err"][r["m"]])) for r in rows]
    out["sym_trk"] = float(np.mean(np.asarray(med) < PCK_TOL))
    out["sym_pck03"], _ = pck(rows, delta=0.03)
    out["sym_pck08"], _ = pck(rows, delta=0.08)
    # forward pass only, every GT-visible frame (one tracker pass on the generated video)
    fw = []
    for (j, p), tg, ts in pairs:
        if p == "f" and gt_vis[:, j].any():
            fw.append({"err": np.linalg.norm(tg["tr"] - ts["tr"], axis=-1) / diag, "m": gt_vis[:, j].astype(bool)})
    out["symf_pck"], n_f = pck(fw)
    out["symf_cov"] = n_f / max(n_vis, 1)
    out.update(_ee_stats(rows, groups, ee_idx, tip_idx, arm_of, T, "eeall"))
    out.update(_aperture_stats(pairs, own, gt_vis, groups, diag, T))
    rel = [r for r in rows if r["tg"] and r["ts"]]
    out["rel_pck"], n_rel = pck(rel)
    out["rel_cov"] = n_rel / max(n_all, 1)
    out["relf_pck"], n_relf = pck(rows, framewise=True)
    out["relf_cov"] = n_relf / max(n_all, 1)
    # source-trusted only: the generated video's own reliability is not used (a smeared arm stays a miss)
    rs = [r for r in rows if r["ts"]]
    out["srel_pck"], n_rs = pck(rs)
    out["srel_cov"] = n_rs / max(n_all, 1)
    out["gen_untrusted_frac"] = float(np.mean([not r["tg"] for r in rs])) if rs else None

    out.update(_ee_stats(rs, groups, ee_idx, tip_idx, arm_of, T, "ee"))
    return out


def _sustained(e: np.ndarray, w: int) -> float:
    """Largest error level held over a whole window of ``w`` frames (>= 80% of them valid)."""
    sus = 0.0
    for t0 in range(0, len(e) - w + 1):
        seg = e[t0:t0 + w]
        if np.isfinite(seg).mean() >= 0.8:
            sus = max(sus, float(np.nanmin(seg)))
    return sus


def _ee_stats(rows, groups, ee_idx, tip_idx, arm_of, T: int, prefix: str) -> dict:
    """Per arm, the end-effector error series (EE keypoint, else the fingertips): median, share of frames above
    PCK_TOL and the sustained deviation; the worst arm is reported."""
    w = max(3, int(round(SUSTAIN * T)))
    arm_stats = []
    for a in range(len(groups)):
        sel = [r for r in rows if r["j"] in ee_idx and arm_of.get(r["j"]) == a] or \
              [r for r in rows if r["j"] in tip_idx and arm_of.get(r["j"]) == a]
        if not sel:
            continue
        e = np.full(T, np.nan)
        for r in sel:
            e = np.fmin(e, np.where(r["m"], r["err"], np.nan))
        ef = e[np.isfinite(e)]
        if len(ef) < 3:
            continue
        arm_stats.append({"median": float(np.median(ef)), "frac_gt": float(np.mean(ef > PCK_TOL)),
                          "sustained": _sustained(e, w)})
    if not arm_stats:
        return {}
    return {f"{prefix}_median": max(s["median"] for s in arm_stats),
            f"{prefix}_frac": max(s["frac_gt"] for s in arm_stats),
            f"{prefix}_sustained": max(s["sustained"] for s in arm_stats), f"{prefix}_arms": len(arm_stats)}


def _aperture_stats(pairs, own, gt_vis, groups, diag: float, T: int) -> dict:
    """Gripper timing: per arm with two fingertips, the fingertip distance on the generated vs the source video,
    normalised by the source aperture range; worst arm's sustained difference."""
    tr = {}
    for (j, p), tg, ts in pairs:
        m = own[(j, p)]
        for key, t in (("g", tg), ("s", ts)):
            cur = tr.setdefault((key, j), np.full((T, 2), np.nan))
            cur[m] = t["tr"][m]
    w = max(3, int(round(SUSTAIN * T)))
    best = None
    for g in groups:
        if not g.tips:
            continue
        a, b = g.tips
        if ("g", a) not in tr or ("g", b) not in tr:
            continue
        vis = gt_vis[:, a].astype(bool) & gt_vis[:, b].astype(bool)
        ag = np.linalg.norm(tr[("g", a)] - tr[("g", b)], axis=-1)
        as_ = np.linalg.norm(tr[("s", a)] - tr[("s", b)], axis=-1)
        ok = vis & np.isfinite(ag) & np.isfinite(as_)
        if ok.sum() < 3:
            continue
        rng = max(float(np.percentile(as_[ok], 95) - np.percentile(as_[ok], 5)), 0.01 * diag)
        d = np.where(ok, np.abs(ag - as_) / rng, np.nan)
        s = _sustained(d, w)
        best = s if best is None else max(best, s)
    return {} if best is None else {"ap_sustained": best}


def _coarse_xy(d: dict, shape_hw: tuple[int, int]) -> np.ndarray:
    """Original-pixel coordinates (gh, gw, 2) of the coarse grid cells (frame-0 / last-frame tracker pixels)."""
    gh, gw = d["F"].shape[1:3]
    s = np.asarray(d["grid_scale"], float)
    st = int(d["grid_stride"])
    xs = (np.arange(gw) * st + st // 2 + 0.5) / s[0] - 0.5
    ys = (np.arange(gh) * st + st // 2 + 0.5) / s[1] - 0.5
    return np.stack(np.meshgrid(xs, ys), -1)


def _bilinear_grid(field: np.ndarray, xy_grid: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """field (gh, gw, C) on the regular grid ``xy_grid`` sampled at (N, 2) points."""
    x0, y0 = xy_grid[0, 0]
    dx = xy_grid[0, 1, 0] - x0 if xy_grid.shape[1] > 1 else 1.0
    dy = xy_grid[1, 0, 1] - y0 if xy_grid.shape[0] > 1 else 1.0
    gh, gw = field.shape[:2]
    fx = np.clip((pts[:, 0] - x0) / dx, 0, gw - 1)
    fy = np.clip((pts[:, 1] - y0) / dy, 0, gh - 1)
    ix, iy = np.floor(fx).astype(int), np.floor(fy).astype(int)
    jx, jy = np.minimum(ix + 1, gw - 1), np.minimum(iy + 1, gh - 1)
    ax, ay = (fx - ix)[:, None], (fy - iy)[:, None]
    f = field.reshape(gh, gw, -1)
    return (f[iy, ix] * (1 - ax) + f[iy, jx] * ax) * (1 - ay) + (f[jy, ix] * (1 - ax) + f[jy, jx] * ax) * ay


def region_scores(gen: dict, src: dict, robot_mask0: np.ndarray, robot_maskT: np.ndarray, diag: float,
                  tol: float = CYCLE_TOL) -> dict:
    """Dense robot-region motion: coarse grid cells inside the source robot mask at frame 0 (forward field) and at the
    last frame (backward field), the same cells on both videos; cells whose source track fails the cycle test are
    dropped. Returns the median / p75 over cells of the per-cell median error, and the correlation of the robot speed
    profiles (time warps)."""
    xy = _coarse_xy(src, robot_mask0.shape)
    h, w = robot_mask0.shape
    ix = np.clip(np.round(xy[..., 0]).astype(int), 0, w - 1)
    iy = np.clip(np.round(xy[..., 1]).astype(int), 0, h - 1)
    out: dict = {}
    errs, sp_s, sp_g, n_cells, n_kept = [], [], [], 0, 0
    for fwd, mask in ((True, robot_mask0), (False, robot_maskT)):
        sel = mask[iy, ix]
        if not sel.any():
            continue
        K = "F" if fwd else "B"
        O = "B" if fwd else "F"
        S = src[K][:, sel].astype(np.float32)        # (T, N, 2)
        G = gen[K][:, sel].astype(np.float32)
        end = S[-1] if fwd else S[0]
        back = np.stack([_bilinear_grid(src[O][t].astype(np.float32), xy, end) for t in range(len(S))])
        cyc = np.linalg.norm(S - back, axis=-1) / diag      # (T, N)
        keep = np.mean(cyc < tol, axis=0) >= CYCLE_FRAC
        n_cells += int(sel.sum())
        n_kept += int(keep.sum())
        if not keep.any():
            continue
        e = np.linalg.norm(G[:, keep] - S[:, keep], axis=-1) / diag
        errs.append(np.median(e, axis=0))
        k = max(1, len(S) // 30)
        sp_s.append(np.median(np.linalg.norm(S[k:, keep] - S[:-k, keep], axis=-1), axis=1))
        sp_g.append(np.median(np.linalg.norm(G[k:, keep] - G[:-k, keep], axis=-1), axis=1))
    out["reg_cells"], out["reg_cov"] = n_cells, (n_kept / n_cells if n_cells else None)
    if errs:
        e = np.concatenate(errs)
        out["reg_med"] = float(np.median(e))
        out["reg_p75"] = float(np.percentile(e, 75))
        a, b = np.mean(sp_s, 0), np.mean(sp_g, 0)
        out["reg_speed_corr"] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-6 and b.std() > 1e-6 else None
    return out


# Prior applicability boundary of the v8 check (outputs/tmp/kp_redesign/BOUNDARY_REPORT.md). Only quantities known
# before looking at a label: tracked (keypoint, pass) count, keypoint coverage, embodiment, camera and edit family.
BOUNDARY = {"min_tracks": 5, "min_cov": 0.5, "multi_finger": ("rm2", "dexora", "galaxea"),
            "families": ("robot_appearance",)}
# outside the boundary a v8 reject stands only when the side-by-side VLM (kp_redesign/vlm_motion.py, question
# "same_motion") is not confident the motion matches
VLM_RESCUE_THETA = 0.1483


def applicability(unit: str, family: str, n_tracks, cov, rule: dict = BOUNDARY) -> tuple[bool, list[str]]:
    """(inside, reasons): whether a unit lies in the region where v8 was validated. Report-only; it does not
    change the v8 decision."""
    src = unit.split("__")[0].lower()
    why = []
    if not n_tracks or n_tracks < rule["min_tracks"]:
        why.append("few_keypoints")
    if cov is None or not np.isfinite(cov) or cov < rule["min_cov"]:
        why.append("low_coverage")
    if src.split("-")[0] in rule["multi_finger"]:
        why.append("multi_finger")
    if "wrist" in src:
        why.append("wrist_camera")
    if set((family or "").split("+")) & set(rule["families"]):
        why.append("robot_appearance_edit")
    return not why, why


def boundary_reject(v8_reject: bool, inside: bool, p_same_motion=None, theta: float = VLM_RESCUE_THETA) -> bool:
    """Opt-in "v8 inside, v8 AND VLM outside" motion decision. Inside the boundary, or without a VLM score, it is
    exactly the v8 decision; it never rejects a unit that v8 accepts."""
    if not v8_reject or inside or p_same_motion is None or not np.isfinite(p_same_motion):
        return v8_reject
    return p_same_motion <= theta


def timing_scores(gen: dict, src: dict, gt_vis: np.ndarray, diag: float, max_lag: float = 0.3) -> dict:
    """Time alignment of the generated vs the source keypoint trajectories (report-only): mean |i - j| / T along
    the DTW path (band ``max_lag`` x T) over keypoints visible on >= 60% of frames (gaps interpolated)."""
    pairs = _pair(gen, src, diag)
    T = len(gen["kf"])
    own = _split(pairs, T)
    g, s = {}, {}
    for (j, p), tg, ts in pairs:
        m = own[(j, p)]
        for d, t in ((g, tg), (s, ts)):
            d.setdefault(j, np.full((T, 2), np.nan))[m] = t["tr"][m]
    t_ax = np.arange(T)
    S, G = [], []
    for j in g:
        v = gt_vis[:, j].astype(bool) & np.isfinite(g[j]).all(1) & np.isfinite(s[j]).all(1)
        if v.sum() < 3 or v.mean() < 0.6:
            continue
        for d, out in ((s[j], S), (g[j], G)):
            out.append(np.stack([np.interp(t_ax, t_ax[v], d[v, k] / diag) for k in range(2)], 1))
    if not S:
        return {}
    S, G = np.stack(S, 1), np.stack(G, 1)                       # (T, K, 2)
    C = np.linalg.norm(G[:, None] - S[None], axis=-1).mean(-1)  # (T, T)
    L = max(1, int(max_lag * T))
    D = np.full((T + 1, T + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, T + 1):
        for j in range(max(1, i - L), min(T, i + L) + 1):
            D[i, j] = C[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    i, j, dev = T, T, []
    while i > 0 and j > 0:
        dev.append(abs(i - j) / T)
        k = int(np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]]))
        i, j = (i - 1, j - 1) if k == 0 else (i - 1, j) if k == 1 else (i, j - 1)
    return {"motion_dtw_dev": float(np.mean(dev)), "motion_dtw_k": int(S.shape[1])}
