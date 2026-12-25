"""Stage 2 (bench metric env): SAM 3.1 robot / object masks, CoWTracker keypoints, contact / at-rest,
quality flags -> outputs/bench/pseudo_gt/<id>/{pseudo.npz, gt.npz, pseudo_gt.json}.

Reuses W1's wrappers (``metrics.segment.Sam3Segmenter``, ``metrics.trackers.CoWTrackerWrapper``) without
modifying them. ``gt.npz`` = original GT keys + the pseudo keys that passed their quality gate; every
pseudo key is listed in ``pseudo_gt.json`` with its provenance.
"""

from __future__ import annotations

import json
import os
import re
import time
import traceback

import numpy as np

from . import heuristics as H
from .common import (HIDE_GT, KEEP_WHEN_HIDDEN, MODEL_VERSIONS, PSEUDO_KEYS, alias_keypoint_names, is_bimanual,
                     load_gt, load_source, original_source, out_dir, read_video, write_json)
from .stage_locate import available_frames, gripper_boxes, object_boxes, robot_boxes

ROBOT_TEXT_BOX = "robot"        # W1: box prompts must be paired with a short concept text
ROBOT_TEXT_ONLY = "robot arm"
ROBOT_TEXT_WRIST = "robot gripper"   # wrist / hand-eye cameras only see the gripper
WRIST_CAM = re.compile(r"wrist|hand|^(left|right)_camera$", re.I)  # RoboTwin left/right_camera sit on the arms


def is_wrist(camera: str) -> bool:
    return bool(WRIST_CAM.search(camera or ""))
N_ARM_POINTS = 8
EE_NAME = re.compile(r"fingertip|tcp|gripper_base|flange|eef")
PIPELINE_VERSION = "w8-pseudo-gt-v2.1 (2026-09-29)"


# ----------------------------------------------------------------------------- SAM 3.1 helpers

def _instances(o: dict, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    ms = np.asarray(o.get("out_binary_masks", np.zeros((0, h, w), bool))).astype(bool)[:, :h, :w]
    return ms, np.asarray(o.get("out_obj_ids", []))


def sam3_run(seg, video: str, prompt: dict, fi: int) -> tuple[dict, dict]:
    """SAM 3.1 raises when its tracker ends up with no objects mid-propagation; treat that as no detections."""
    try:
        return seg._run(video, prompt, fi)
    except RuntimeError as e:
        if "No points are provided" not in str(e):
            raise
        return {}, {}


def seg_boxes(seg, video: str, boxes: list, text: str, t_: int, h: int, w: int, fi: int, select: str) -> np.ndarray:
    """One SAM 3.1 session: concept text + all boxes as exemplars on frame ``fi``; keep the prompt-frame
    instances matching any box (``union``: mostly inside a box; ``best``: highest box IoU), then follow them
    through the video by mask overlap (W1 ``assemble_linked``)."""
    from manyworlds.bench.metrics.segment import assemble_linked, select_instances

    rel = [[b[0] / w, b[1] / h, (b[2] - b[0]) / w, (b[3] - b[1]) / h] for b in boxes]
    prompt = {"text": text, "bounding_boxes": rel, "bounding_box_labels": [1] * len(rel)}
    per_frame, first = sam3_run(seg, video, prompt, fi)
    o = per_frame.get(fi, {})
    if not len(o.get("out_obj_ids", [])) and len(first.get("out_obj_ids", [])):
        o = per_frame[fi] = first
    ms, ids = _instances(o, h, w)
    keep: list[int] = []
    for b in boxes:
        for i in select_instances(ms, ids, np.asarray(b, np.float32), select):
            if i not in keep:
                keep.append(i)
    return assemble_linked(per_frame, t_, h, w, fi, keep)


def seg_text_pick(seg, video: str, text: str, t_: int, h: int, w: int, score) -> tuple[np.ndarray, int | None]:
    """Text-only SAM 3.1; on the first frame with detections keep the instance(s) chosen by ``score``
    (callable (masks, frame) -> list of indices), then link by overlap."""
    from manyworlds.bench.metrics.segment import assemble_linked

    per_frame, _ = sam3_run(seg, video, {"text": text}, 0)
    for fi in sorted(per_frame):
        ms, ids = _instances(per_frame[fi], h, w)
        if len(ids):
            pick = score(ms, fi)
            if not pick:
                continue
            return assemble_linked(per_frame, t_, h, w, fi, [int(ids[k]) for k in pick]), fi
    return np.zeros((t_, h, w), bool), None


def sam2_propagate(seg2, frames: np.ndarray, fi: int, prompt_mask: np.ndarray, boxes: list) -> np.ndarray:
    """SAM 2.1 instance propagation from frame ``fi`` (both directions). One object per box: the SAM 3.1
    prompt-frame mask inside that box if non-empty, else the box itself. Returns the union (T, H, W)."""
    import os
    import tempfile

    import cv2
    import torch

    t_, h, w = frames.shape[:3]
    out = np.zeros((t_, h, w), bool)
    p = seg2.predictor
    with tempfile.TemporaryDirectory(prefix="w8_sam2_") as d, torch.inference_mode(), \
            torch.autocast("cuda", dtype=torch.bfloat16):
        for t, f in enumerate(frames):
            cv2.imwrite(os.path.join(d, f"{t:05d}.jpg"), f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        state = p.init_state(d, offload_video_to_cpu=True)
        n = 0
        for i, b in enumerate(boxes):
            x0, y0, x1, y1 = (int(round(v)) for v in b)
            sub = np.zeros((h, w), bool)
            sub[max(0, y0):y1, max(0, x0):x1] = prompt_mask[max(0, y0):y1, max(0, x0):x1]
            if sub.sum() >= 20:
                p.add_new_mask(state, fi, i + 1, sub)
            else:
                p.add_new_points_or_box(state, fi, i + 1, box=np.asarray(b, np.float32))
            n += 1
        if n:
            for reverse in (False, True):
                if reverse and fi == 0:
                    break
                for t, ids, logits in p.propagate_in_video(state, start_frame_idx=fi, reverse=reverse):
                    for lg in logits:
                        out[t] |= (lg[0] > 0).cpu().numpy()[:h, :w]
        p.reset_state(state)
    return out


def robot_score(st: dict, kp_in: float | None) -> float:
    s = st["coverage"] * st["temporal_iou_median"]
    return s * (kp_in if kp_in is not None else 1.0)


# ----------------------------------------------------------------------------- keypoints

def ee_from_gt(gt: dict) -> tuple[list[np.ndarray], list[str]]:
    """End-effector tracks from calibrated keypoints, ordered by name (left_* before right_*)."""
    if "keypoints" not in gt:
        return [], []
    names = [str(n) for n in gt["keypoint_names"]]
    idx = [i for i, n in enumerate(names) if EE_NAME.search(n.lower())]
    if not idx:
        return [], []
    prefix = lambda n: n.rsplit("/", 1)[0] if "/" in n else n.split("_")[0] if n.split("_")[0] in ("left", "right") else ""
    by: dict[str, int] = {}
    for i in idx:  # one ee per prefix, preferring fingertip > tcp > gripper_base > flange
        p = prefix(names[i])
        rank = next(r for r, pat in enumerate(("fingertip", "tcp", "gripper_base", "flange", "eef")) if pat in names[i].lower())
        if p not in by or rank < by[p][1]:
            by[p] = (i, rank)
    order = sorted(by)
    kp, vis = gt["keypoints"], gt["keypoint_visible"].astype(bool)
    tracks = []
    for p in order:
        i = by[p][0]
        tr = kp[:, i].astype(np.float32).copy()
        tr[~vis[:, i]] = np.nan
        tracks.append(tr)
    return tracks, [names[by[p][0]] for p in order]


def track_bidirectional(tracker, frames: np.ndarray, queries: np.ndarray, fi: int) -> tuple[np.ndarray, np.ndarray]:
    """CoWTracker from frame ``fi`` forward and (on the reversed clip) backward."""
    t_ = len(frames)
    tracks = np.full((t_, len(queries), 2), np.nan, np.float32)
    vis = np.zeros((t_, len(queries)), bool)
    fw = tracker.track(frames[fi:], queries)
    tracks[fi:], vis[fi:] = fw.tracks, fw.visible
    if fi > 0:
        bw = tracker.track(frames[: fi + 1][::-1].copy(), queries)
        tracks[: fi + 1] = bw.tracks[::-1]
        vis[: fi + 1] = bw.visible[::-1]
    return tracks, vis


def gripper_points(robot0: np.ndarray, gboxes: list, n: int) -> list[np.ndarray]:
    """Centroid of robot-mask ∩ gripper-box for the n gripper boxes with most robot overlap."""
    scored = []
    for b in gboxes:
        x0, y0, x1, y1 = (int(round(v)) for v in b)
        sub = np.zeros_like(robot0)
        sub[max(0, y0):y1, max(0, x0):x1] = robot0[max(0, y0):y1, max(0, x0):x1]
        a = int(sub.sum())
        if a:
            scored.append((a, H.mask_centroid(sub)))
    scored.sort(key=lambda x: -x[0])
    pts = []
    for _, c in scored:
        if all(np.linalg.norm(c - p) > 0.05 * H.diag(*robot0.shape) for p in pts):
            pts.append(c)
        if len(pts) == n:
            break
    return pts


def pseudo_keypoints(tracker, frames, robot, fi, gboxes, bimanual, camera: str, probe_gt: dict | None = None
                     ) -> tuple[dict, dict]:
    """``probe_gt`` (validation only): hidden GT keypoints; the ones visible on ``fi`` are tracked in the same
    call as extra queries and returned under ``probe_*`` keys, never as pseudo keypoints."""
    t_, h, w = robot.shape
    d_ = H.diag(h, w)
    r0 = robot[fi]
    n_grip = 2 if bimanual else 1
    gps = gripper_points(r0, gboxes, n_grip)
    grip_from = "locateanything_gripper_box"
    if len(gps) < n_grip:  # no usable gripper box: fall back to the mask tip (farthest from the border entry)
        tips = [H.mask_tip(p) for p in H.split_arms(r0, n_grip)]
        tips = [t for t in tips if np.isfinite(t).all()]
        if len(tips) > len(gps):
            gps, grip_from = tips, "robot_mask_tip"
    if bimanual and len(gps) == 2:
        gps.sort(key=lambda p: p[0])
        sides = ["left", "right"]
    elif bimanual:
        sides = ["left" if gps and gps[0][0] < w / 2 else "right"] if gps else []
    else:
        sides = [""]
    names, qs = [], []
    for s, p in zip(sides, gps):
        names.append(f"{s}/gripper_base" if s else "gripper_base")
        qs.append(p)
    cand = np.argwhere(H.erode(r0, max(1, int(0.005 * d_))))[:, ::-1].astype(np.float32)
    if len(cand) == 0:
        cand = np.argwhere(r0)[:, ::-1].astype(np.float32)
    n_arm = N_ARM_POINTS * (2 if bimanual else 1)
    arm = H.farthest_points(cand, n_arm, init=np.asarray(qs) if qs else None)
    for j, p in enumerate(arm):
        if bimanual and gps:
            s = sides[int(np.argmin([np.linalg.norm(p - g) for g in gps]))]
            names.append(f"{s}/arm_{j:02d}")
        else:
            names.append(f"arm_{j:02d}")
        qs.append(p)
    info = {"n_queries": len(qs), "n_gripper_points": len(gps), "gripper_point_from": grip_from, "query_frame": int(fi),
            "side_assignment": "image x (left = smaller x); exact for head/egocentric cameras, may be mirrored "
                               "for cameras facing the robot" if bimanual else None, "camera": camera}
    if not qs:
        return {}, {**info, "ok": False, "why": ["no query points on robot mask"]}
    q = np.asarray(qs, np.float32)
    probe_idx = np.zeros(0, int)
    if probe_gt is not None:
        pk, pv = probe_gt["keypoints"][fi], probe_gt["keypoint_visible"][fi].astype(bool)
        pv &= np.isfinite(pk).all(-1) & (pk[:, 0] >= 0) & (pk[:, 0] < w) & (pk[:, 1] >= 0) & (pk[:, 1] < h)
        probe_idx = np.nonzero(pv)[0]
        q = np.concatenate([q, pk[probe_idx].astype(np.float32)])
    tracks, tvis = track_bidirectional(tracker, frames, q, fi)
    radius = max(2, int(0.01 * d_))
    inside, rate = H.track_in_mask(tracks, tvis, robot, radius)
    nq = len(qs)
    probes = {}
    if probe_gt is not None:
        probes = {"probe_tracks": tracks[:, nq:].astype(np.float32), "probe_visible": (tvis & inside)[:, nq:],
                  "probe_index": probe_idx, "probe_in_mask_rate": rate[nq:].astype(np.float32)}
        tracks, tvis, inside, rate = tracks[:, :nq], tvis[:, :nq], inside[:, :nq], rate[:nq]
    keep = rate >= H.KP_MIN_IN_MASK
    keep[: len(gps)] = rate[: len(gps)] >= H.KP_MIN_IN_MASK_GRIPPER
    grip_kept = [i for i in range(len(gps)) if keep[i]]
    info.update({"in_mask_rate": [round(float(x), 3) for x in rate], "kept": int(keep.sum()),
                 "gripper_points_kept": len(grip_kept)})
    why = []
    if not grip_kept:
        why.append("no gripper point survives the in-mask check")
    if keep.sum() < H.KP_MIN_POINTS:
        why.append(f"only {int(keep.sum())} points survive (< {H.KP_MIN_POINTS})")
    idx = np.nonzero(keep)[0]
    out = {"keypoints": tracks[:, idx].astype(np.float32),
           "keypoint_visible": (tvis & inside)[:, idx],
           "keypoint_names": np.asarray([names[i] for i in idx]), **probes}
    info["query_points"] = q[:nq].tolist()
    info["query_names"] = names
    info["ok"] = not why
    info["why"] = why
    return out, info


# ----------------------------------------------------------------------------- per source

def choose_robot_prompt(rec: dict, gt: dict, h: int, w: int, bimanual: bool) -> tuple[int | None, list, str]:
    """Pick the prompt frame and robot boxes. Calibrated sources: LA boxes that contain the projected
    keypoints, else the keypoint box itself."""
    kp = gt.get("keypoints")
    kv = gt.get("keypoint_visible")
    for fi in available_frames(rec):
        arm = H.nms_boxes(H.filter_boxes(robot_boxes(rec, fi), h, w))
        grip = H.nms_boxes(H.filter_boxes(gripper_boxes(rec, fi), h, w, max_frac=0.5))
        if kp is not None:
            p = kp[fi][kv[fi].astype(bool) & np.isfinite(kp[fi]).all(-1)]
            p = p[(p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)]
            if len(p) == 0:
                continue
            good = [b for b in arm + grip if H.points_in_box_frac(p, b) > 0 or H.box_iou(b, H.keypoint_box(p, h, w) or b) > 0.2]
            kb = H.keypoint_box(p, h, w)
            if good:
                return fi, good, "locateanything+kp_check"
            if kb is not None:
                return fi, [kb], "kp_box"
            continue
        objs = object_boxes(rec, fi)
        arm = [b for b in arm if all(H.box_iou(b, o) < 0.8 for o in objs)]
        grip = [b for b in grip if all(H.box_iou(b, o) < 0.8 for o in objs)]
        k = 2 if bimanual else 1
        chosen = sorted(arm, key=H.box_area, reverse=True)[:k]
        chosen += [g for g in grip if all(H.box_iou(g, c) < 0.9 for c in chosen)][:k]
        if chosen:
            return fi, chosen, "locateanything"
    return None, [], "none"


def kp_prompt(gt: dict, h: int, w: int) -> tuple[int | None, list]:
    """Frame with the most visible in-image calibrated keypoints and their box."""
    kp, kv = gt["keypoints"], gt["keypoint_visible"].astype(bool)
    inside = kv & np.isfinite(kp).all(-1) & (kp[..., 0] >= 0) & (kp[..., 0] < w) & (kp[..., 1] >= 0) & (kp[..., 1] < h)
    fi = int(np.argmax(inside.sum(1)))
    kb = H.keypoint_box(kp[fi][inside[fi]], h, w) if inside[fi].any() else None
    return (fi, [kb]) if kb is not None else (None, [])


def _base_gt(s: dict, width: int) -> tuple[dict, set]:
    """Calibrated GT when ``gt_path`` is set. Real demos with an empty path start from nothing
    and every pseudo key is pending. ``gt_pending: true`` means the same full set."""
    raw = (s.get("extra") or {}).get("gt_pending")
    path = s.get("gt_path") or ""
    if not path:
        return {}, set(PSEUDO_KEYS)
    gt = load_gt(path, width)
    if raw is True:
        return gt, set(PSEUDO_KEYS)
    if isinstance(raw, (list, tuple, set)):
        return gt, set(raw)
    return gt, set()


def build_one(sid: str, seg, tracker, seg2=None) -> dict:
    t0 = time.time()
    s = original_source(sid)
    live = load_source(sid)
    rec_path = out_dir(sid) / "locate.json"
    if not rec_path.exists():
        raise FileNotFoundError(f"missing {rec_path}")
    rec = json.loads(rec_path.read_text())
    frames = read_video(live["video_path"])
    t_, h, w = frames.shape[:3]
    gt, pending = _base_gt(s, w)
    hidden = None
    if HIDE_GT:
        hidden, gt = gt, {k: gt[k] for k in KEEP_WHEN_HIDDEN if k in gt}
        pending = set(PSEUDO_KEYS)
    bim = is_bimanual(s, gt)
    d_ = H.diag(h, w)
    info: dict = {"source_id": sid, "domain": s["domain"], "gt_kind": s["gt_kind"], "bimanual": bim,
                  "object_name": rec.get("object_name"), "frames": t_, "hw": [h, w], "pending_before": sorted(pending)}
    pseudo: dict = {}

    # robot
    fi, boxes, how = choose_robot_prompt(rec, gt, h, w, bim)
    info["robot_prompt"] = {"frame": fi, "boxes": boxes, "from": how}
    wrist = is_wrist(s["camera"])
    moving = bool(s.get("camera_moving")) or wrist
    box_text = ROBOT_TEXT_WRIST if wrist else ROBOT_TEXT_BOX
    kp_r = max(2, int(0.02 * d_))

    def evaluate(mode: str, m: np.ndarray, extra: dict | None = None) -> dict:
        k = None if "keypoints" not in gt else H.keypoints_in_mask(gt["keypoints"], gt["keypoint_visible"].astype(bool), m, kp_r)
        st_ = H.mask_stats(m)
        ok_, why_ = H.robot_quality(st_, moving)
        return {"mode": mode, "mask": m, "stats": st_, "kp_in_mask": k, "ok": ok_, "why": why_,
                "score": robot_score(st_, k), **(extra or {})}

    # cascade: SAM 3.1 box+text -> SAM 2.1 propagation seeded by the SAM 3.1 prompt-frame mask -> SAM 3.1 text
    tried = []

    def box_cascade(f_, bxs, tag):
        m3 = seg_boxes(seg, live["video_path"], bxs, box_text, t_, h, w, f_, "union")
        tried.append(evaluate("sam3_box+text", m3, {"text": box_text, "prompt": tag, "frame": f_}))
        if not tried[-1]["ok"] and seg2 is not None:
            m2 = sam2_propagate(seg2, frames, f_, m3[f_], bxs)
            tried.append(evaluate("sam3_prompt_frame+sam2_propagation", m2,
                                  {"seed": "sam3 mask" if m3[f_].any() else "prompt boxes", "prompt": tag, "frame": f_}))

    def agrees(c):
        return c["kp_in_mask"] is None or c["kp_in_mask"] >= H.ROBOT_HARD_MIN_KP_IN_MASK

    if fi is not None:
        box_cascade(fi, boxes, how)
    if "keypoints" in gt and not any(c["ok"] and agrees(c) for c in tried) and how != "kp_box":
        kf, kb = kp_prompt(gt, h, w)
        if kf is not None:
            box_cascade(kf, kb, "kp_box")
    if not any(c["ok"] and agrees(c) for c in tried):
        def pick(ms, f):
            if not boxes:
                return list(range(len(ms)))
            sel = []
            for k, m in enumerate(ms):
                bb = H.mask_centroid(m)
                if any(b[0] <= bb[0] <= b[2] and b[1] <= bb[1] <= b[3] for b in boxes):
                    sel.append(k)
            return sel or list(range(len(ms)))

        mt, f2 = seg_text_pick(seg, live["video_path"], ROBOT_TEXT_WRIST if wrist else ROBOT_TEXT_ONLY, t_, h, w, pick)
        tried.append(evaluate("sam3_text_only", mt, {"frame": f2}))
    passing = [c for c in tried if c["ok"] and agrees(c)]
    if "keypoints" in gt and passing:
        best = max(passing, key=lambda c: c["score"])
    else:
        best = (passing or [None])[0] or max(tried, key=lambda c: c["score"])
    if best.get("frame") is not None:
        fi = best["frame"]
    robot, st, kp_in, ok, why = best["mask"], best["stats"], best["kp_in_mask"], best["ok"], list(best["why"])
    if ok and not agrees(best):
        ok = False
        why.append(f"calibrated keypoints inside robot mask {kp_in:.2f} < {H.ROBOT_HARD_MIN_KP_IN_MASK} "
                   "(mask is on something else)")
    agree, agree_why = H.kp_agreement(kp_in)
    info["robot_seg_mode"] = best["mode"]
    info["robot_candidates"] = [{k: v for k, v in c.items() if k != "mask"} for c in tried]
    info["robot"] = {"stats": st, "kp_in_mask": kp_in, "kp_agreement": agree, "ok": ok, "why": why,
                     "notes": agree_why}
    pseudo["robot_mask"] = robot

    # keypoints (only where not calibrated)
    kp_info = {"ok": None, "why": ["calibrated keypoints kept"]} if "keypoints" in gt else {}
    if "keypoints" not in gt and ok and fi is not None:
        gb = H.nms_boxes(H.filter_boxes(gripper_boxes(rec, fi), h, w, max_frac=0.5)) if str(fi) in rec["frames"] else []
        kps, kp_info = pseudo_keypoints(tracker, frames, robot, fi, gb, bim, s["camera"],
                                        hidden if hidden is not None and "keypoints" in hidden else None)
        pseudo.update(kps)
    elif "keypoints" not in gt:
        kp_info = {"ok": False, "why": ["robot mask unreliable; keypoints not attempted"]}
    info["keypoints"] = kp_info

    # end-effector tracks for object choice / contact
    if "keypoints" in gt and info["robot"].get("kp_agreement") is not False:
        ee, ee_names = ee_from_gt(gt)
    elif "keypoints" in gt:  # calibrated keypoints disagree with the mask: use the mask tip instead
        ee, ee_names = [], []
    elif kp_info.get("ok") or "keypoints" in pseudo:
        names = [str(n) for n in pseudo.get("keypoint_names", [])]
        gi = [i for i, n in enumerate(names) if n.endswith("gripper_base")]
        ee = []
        for i in gi:
            tr = pseudo["keypoints"][:, i].copy()
            tr[~pseudo["keypoint_visible"][:, i]] = np.nan
            ee.append(tr)
        ee_names = [names[i] for i in gi]
    else:
        ee, ee_names = [], []
    n_arms = 2 if bim else 1
    if ok and (not ee or min(np.isfinite(e).all(-1).mean() for e in ee) < 0.5):
        ee = H.mask_tip_track(robot, n_arms)
        ee_names = [f"{s_}/mask_tip" for s_ in ("left", "right")] if bim else ["mask_tip"]
    info["ee"] = ee_names
    info["ee_from"] = ("mask_tip" if ee_names and ee_names[-1].endswith("mask_tip")
                       else "calibrated" if ee_names and "keypoints" in gt else "pseudo" if ee_names else None)

    # object
    obj_name = rec.get("object_name")
    obj = None
    if obj_name:
        cands = []
        for f in available_frames(rec):
            for b in H.nms_boxes(H.filter_boxes(object_boxes(rec, f), h, w, max_frac=0.5)):
                cands.append((f, b))

        def near_ee(c):
            if not ee:
                return 0.0
            cx, cy = (c[0] + c[2]) / 2, (c[1] + c[3]) / 2
            ds = [np.nanmin(np.linalg.norm(e - [cx, cy], axis=-1)) for e in ee if np.isfinite(e).any()]
            return float(min(ds)) if ds else 0.0

        how_o = "none"
        if cands:
            # manipulated object ≈ the candidate the end effector comes closest to; ties -> earliest frame
            f, b = min(cands, key=lambda fb: (near_ee(fb[1]), fb[0]))
            obj = seg_boxes(seg, live["video_path"], [b], obj_name, t_, h, w, f, "best")
            how_o = "sam3_box+text"
            info["object_prompt"] = {"frame": f, "box": b, "n_candidates": len(cands),
                                     "ee_min_dist_px": round(near_ee(b), 1) if ee else None}
            if not H.object_quality(H.mask_stats(obj))[0] and seg2 is not None:
                o2 = sam2_propagate(seg2, frames, f, obj[f], [b])
                s1, s2 = H.mask_stats(obj), H.mask_stats(o2)
                if H.object_quality(s2)[0] or s2["coverage"] * s2["temporal_iou_median"] > \
                        s1["coverage"] * s1["temporal_iou_median"]:
                    obj, how_o = o2, "sam3_prompt_frame+sam2_propagation"
        if obj is None or not obj.any():
            def pick_obj(ms, f):
                if not ee:
                    return [int(np.argmax(ms.reshape(len(ms), -1).sum(1)))]
                cs = [H.mask_centroid(m) for m in ms]
                return [int(np.argmin([near_ee((c[0], c[1], c[0], c[1])) for c in cs]))]

            obj, f = seg_text_pick(seg, live["video_path"], obj_name, t_, h, w, pick_obj)
            how_o = "text_only" if obj.any() else "none"
        ost = H.mask_stats(obj)
        o_ok, o_why = H.object_quality(ost)
        if how_o == "text_only":
            o_why = o_why + ["text-only prompt (no LocateAnything box)"]
        info["object"] = {"name": obj_name, "stats": ost, "ok": o_ok, "why": o_why, "from": how_o}
        if ok and obj.any():
            c_in = H.containment(robot, obj)
            info["robot"]["in_object"] = round(c_in, 3)
            if c_in > H.MAX_ROBOT_IN_OBJECT:
                o_ok = False
                info["object"]["ok"] = False
                info["object"]["why"].append(f"robot mask {c_in:.2f} inside object mask > {H.MAX_ROBOT_IN_OBJECT} "
                                             "(object mask is on the arm)")
        pseudo["object_mask"] = obj
        pseudo["object_centroid"] = H.centroids(obj)
        closed = []
        gc = gt.get("gripper_closed")
        for i in range(len(ee)):
            if gc is None:
                closed.append(None)
            elif gc.ndim == 1:
                closed.append(gc.astype(bool))
            elif gc.shape[1] == len(ee):
                closed.append(gc[:, i].astype(bool))
            else:
                closed.append(gc[:, min(i, gc.shape[1] - 1)].astype(bool))
        if len(ee):
            contact, rest, cst = H.contact_and_rest(ee, closed, obj, float(s["fps"]), h, w, robot if ok else None)
            pseudo["contact"] = contact
            info["contact"] = {**cst, "gripper_gate": [c is not None for c in closed]}
        else:
            _, rest, cst = H.contact_and_rest([], [], obj, float(s["fps"]), h, w)
            info["contact"] = {"skipped": "no end-effector track", **cst}
        pseudo["object_at_rest"] = rest
    else:
        info["object"] = {"ok": None, "why": ["no manipulated object named for this task"], "from": "none"}

    info["seconds"] = round(time.time() - t0, 1)
    return finalize(sid, s, gt, pseudo, info, pending)


def accepted_keys(info: dict, pseudo: dict, gt: dict) -> dict[str, str]:
    """pseudo key -> reason it was accepted; keys absent here are withheld from the merged gt."""
    acc = {}
    r_ok = info["robot"]["ok"]
    o_ok = info.get("object", {}).get("ok")
    if r_ok:
        acc["robot_mask"] = "robot quality gate passed"
    if r_ok and info["keypoints"].get("ok") and "keypoints" in pseudo:
        for k in ("keypoints", "keypoint_visible", "keypoint_names"):
            acc[k] = "CoWTracker points kept by in-mask check"
    if o_ok:
        acc["object_mask"] = "object quality gate passed"
        acc["object_at_rest"] = "object gate passed"
        c0 = gt.get("object_centroid")
        if c0 is None or not np.isfinite(c0).any():
            acc["object_centroid"] = "centroid of pseudo object mask"
        if "contact" in pseudo and (r_ok or info.get("ee_from") == "calibrated"):
            acc["contact"] = "object gate passed + end-effector track"
    return acc


def quality_flag(info: dict, gt_has_kp: bool) -> str:
    if not info["robot"]["ok"]:
        return "robot_fail"
    kp_ok = (gt_has_kp and info["robot"].get("kp_agreement") is not False) or bool(info["keypoints"].get("ok"))
    o = info.get("object", {}).get("ok")
    obj_ok = o is None or o
    return "good" if kp_ok and obj_ok else "partial"


def finalize(sid: str, s: dict, gt: dict, pseudo: dict, info: dict, pending: set) -> dict:
    d = out_dir(sid)
    d.mkdir(parents=True, exist_ok=True)
    w = s["width"]
    pack = lambda m: np.packbits(m.astype(bool), axis=-1)
    store = {k: (pack(v) if k.endswith("_mask") else v) for k, v in pseudo.items()}
    np.savez_compressed(d / "pseudo.npz", **store)
    acc = accepted_keys(info, pseudo, gt)
    info["quality"] = quality_flag(info, "keypoints" in gt)
    info["accepted_keys"] = acc
    info["withheld_keys"] = sorted(set(pseudo) - set(acc))
    info["pending_after"] = sorted(pending - set(acc))
    info["provenance"] = {"gt_source": "pseudo", "pipeline": PIPELINE_VERSION, "models": MODEL_VERSIONS,
                          "object_name_from": "configs/bench/pseudo_gt_objects.json (W8, hand-written from task text)",
                          "contact_rule": "object mask within %.3f D of the gripper region (robot mask within %.2f D "
                                          "of the ee point) and gripper closed (object moving if no gripper signal), "
                                          "runs >= %d frames" % (H.CONTACT_RADIUS_FRAC, H.GRIPPER_REGION_FRAC, H.MIN_RUN),
                          "at_rest_rule": "object present, smoothed centroid speed < %.2f D/s, no contact"
                                          % H.AT_REST_SPEED_FRAC_PER_S}
    merged = {k: gt[k] for k in gt}
    for k in ("robot_mask", "object_mask"):
        if k in merged and merged[k].dtype == bool:
            merged[k] = pack(merged[k])
    for k in acc:
        merged[k] = store[k]
    alias = None if "keypoint_names" in acc else alias_keypoint_names(merged.get("keypoint_names", []))
    if alias is not None:
        merged["keypoint_names_orig"], merged["keypoint_names"] = merged["keypoint_names"], alias
    merged["pseudo_gt_keys"] = np.asarray(sorted(acc))
    merged["pseudo_gt_quality"] = np.asarray(info["quality"])
    np.savez_compressed(d / "gt.npz", **merged)
    write_json(info, d / "pseudo_gt.json")
    return info


def run(sids: list[str], overwrite: bool = False) -> None:
    from manyworlds.bench.metrics.segment import Sam2PromptSegmenter, Sam3Segmenter
    from manyworlds.bench.metrics.trackers import CoWTrackerWrapper

    seg = Sam3Segmenter()
    tracker = CoWTrackerWrapper()
    seg2 = Sam2PromptSegmenter()
    # PSEUDO_GT_CLAIM_DIR: shared work queue across workers (atomic mkdir per source)
    claims = os.environ.get("PSEUDO_GT_CLAIM_DIR")
    for sid in sids:
        if (out_dir(sid) / "pseudo_gt.json").exists() and not overwrite:
            continue
        if claims:
            try:
                os.makedirs(os.path.join(claims, sid))
            except FileExistsError:
                continue
        try:
            info = build_one(sid, seg, tracker, seg2)
            print(f"[build] {sid} {info['quality']} {info['seconds']}s", flush=True)
        except Exception as e:
            write_json({"source_id": sid, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-3000:]},
                       out_dir(sid) / "build_error.json")
            print(f"[build] {sid} FAILED {e}\n{traceback.format_exc()}", flush=True)
        finally:
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass
