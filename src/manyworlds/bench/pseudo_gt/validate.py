"""Accuracy of the pseudo-GT pipeline on sim sources with exact GT (GT hidden at build time).

Build with ``PSEUDO_GT_OUT=<BENCH_OUT>/pseudo_gt/_val_sim PSEUDO_GT_HIDE_GT=1`` (locate + build), then ``score``.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..paths import BENCH_OUT
from . import heuristics as H
from .common import load_gt, load_source, write_json

VAL_OUT = BENCH_OUT / "pseudo_gt" / "_val_sim"
PCK_FRAC = 0.02
PCK_FRAC_LOOSE = 0.05
NEAR_GT_FRAC = 0.03  # a pseudo query point is matched to the nearest GT keypoint within this distance / D
IOU_OK = 0.5


def sample(n_robocasa: int = 40, n_robotwin: int = 40, seed: int = 0) -> list[str]:
    """RoboCasa dense tier stratified by camera (2:2:1 left/right/eye_in_hand), distinct tasks first;
    RoboTwin broad tier: every embodiment x camera once, the rest round-robin over embodiments."""
    rng = random.Random(seed)
    rc, rt = defaultdict(list), defaultdict(list)
    for p in sorted((BENCH_OUT / "sources").glob("*/source.json")):
        s = json.loads(p.read_text())
        if s["domain"] == "robocasa" and s["tier"] == "dense":
            rc[s["camera"]].append(s)
        elif s["domain"] == "robotwin" and s["tier"] == "broad":
            rt[(s["embodiment"], s["camera"])].append(s)
    out = []
    quota = {"agentview_left": 2, "agentview_right": 2, "eye_in_hand": 1}
    tot = sum(quota.values())
    for cam, k in quota.items():
        pool = rc[cam][:]
        rng.shuffle(pool)
        seen, pick = set(), []
        for s in pool + pool:
            if len(pick) >= n_robocasa * k // tot:
                break
            if s["task"] in seen and len(seen) < len({x["task"] for x in pool}):
                continue
            if s["source_id"] in {x["source_id"] for x in pick}:
                continue
            seen.add(s["task"])
            pick.append(s)
        out += [s["source_id"] for s in pick]
    keys = sorted(rt)
    for k in keys:
        rng.shuffle(rt[k])
    picked = [rt[k].pop() for k in keys]
    embs = sorted({k[0] for k in keys})
    i = 0
    while len(picked) < n_robotwin:
        e = embs[i % len(embs)]
        cams = [k for k in keys if k[0] == e and rt[k]]
        if cams:
            picked.append(rt[cams[i // len(embs) % len(cams)]].pop())
        i += 1
    out += [s["source_id"] for s in picked[:n_robotwin]]
    return out


# ----------------------------------------------------------------------------- metrics


def _unpack(z, k, w):
    m = z[k]
    return np.unpackbits(m, axis=-1, count=w).astype(bool) if m.dtype == np.uint8 else m.astype(bool)


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float | None:
    """Mean per-frame IoU over frames where either mask is non-empty (empty-vs-empty frames skipped)."""
    p, g = pred.reshape(len(pred), -1), gt.reshape(len(gt), -1)
    inter, union = (p & g).sum(1), (p | g).sum(1)
    sel = union > 0
    return float(np.mean(inter[sel] / union[sel])) if sel.any() else None


def pixel_pr(pred: np.ndarray, gt: np.ndarray) -> tuple[float | None, float | None, float]:
    """Pixel precision / recall pooled over all frames, plus the GT foreground fraction."""
    p, g = pred.astype(bool), gt.astype(bool)
    inter = float((p & g).sum())
    return (inter / p.sum() if p.any() else None), (inter / g.sum() if g.any() else None), float(g.mean())


def presence(pred: np.ndarray, gt: np.ndarray, min_px: int = 20) -> dict:
    pp = pred.reshape(len(pred), -1).sum(1) >= min_px
    gp = gt.reshape(len(gt), -1).sum(1) >= min_px
    return {"acc": float((pp == gp).mean()), **_prf(pp, gp)}


def _prf(p: np.ndarray, g: np.ndarray) -> dict:
    tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def tolerant_f1(p: np.ndarray, g: np.ndarray, tol: int = 2) -> dict:
    """Per-frame F1 where a prediction within ``tol`` frames of a positive GT frame counts (and vice versa)."""
    k = np.ones(2 * tol + 1, bool)
    gd = np.convolve(g, k, "same") > 0
    pd = np.convolve(p, k, "same") > 0
    tp_p, fp = int((p & gd).sum()), int((p & ~gd).sum())
    tp_g, fn = int((g & pd).sum()), int((g & ~pd).sum())
    prec = tp_p / (tp_p + fp) if tp_p + fp else None
    rec = tp_g / (tp_g + fn) if tp_g + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if prec is not None and rec is not None else None)
    return {"precision": prec, "recall": rec, "f1": f1}


def pck(pred: np.ndarray, pvis: np.ndarray, gt: np.ndarray, gvis: np.ndarray, thr: float) -> tuple[float | None, int]:
    """Fraction of frames (GT visible and prediction visible) with error <= thr; also returns the count.
    Frames where GT is visible but the prediction is not count as misses."""
    ok_g = gvis & np.isfinite(gt).all(-1)
    if not ok_g.any():
        return None, 0
    err = np.linalg.norm(pred - gt, axis=-1)
    hit = ok_g & pvis & np.isfinite(pred).all(-1) & (err <= thr)
    return float(hit.sum() / ok_g.sum()), int(ok_g.sum())


def score_one(sid: str) -> dict:
    s = load_source(sid)
    d = VAL_OUT / sid
    r: dict = {"source_id": sid, "domain": s["domain"], "embodiment": s.get("embodiment"), "camera": s["camera"]}
    if not (d / "pseudo_gt.json").exists():
        r["error"] = json.loads((d / "build_error.json").read_text())["error"] if (d / "build_error.json").exists() \
            else "not built"
        return r
    info = json.loads((d / "pseudo_gt.json").read_text())
    h, w = info["hw"]
    D = H.diag(h, w)
    gt = load_gt(s["gt_path"], w)
    z = np.load(d / "pseudo.npz", allow_pickle=True)
    acc = set(info["accepted_keys"])
    r.update({"quality": info["quality"], "accepted": sorted(acc), "object_name": info.get("object_name"),
              "robot_ok": info["robot"]["ok"], "object_ok": info.get("object", {}).get("ok"),
              "keypoints_ok": info.get("keypoints", {}).get("ok")})
    # robot
    rm = _unpack(z, "robot_mask", w)
    r["robot_iou"] = mask_iou(rm, gt["robot_mask"])
    r["robot_prec"], r["robot_rec"], r["robot_gt_frac"] = pixel_pr(rm, gt["robot_mask"])
    # object
    if "object_mask" in z.files and "object_mask" in gt:
        om = _unpack(z, "object_mask", w)
        r["object_iou"] = mask_iou(om, gt["object_mask"])
        r["object_presence"] = presence(om, gt["object_mask"])
    if "object_at_rest" in z.files and "object_at_rest" in gt:
        pr, gr = z["object_at_rest"].astype(bool), gt["object_at_rest"].astype(bool)
        r["at_rest_acc"] = float((pr == gr).mean())
        r["at_rest_gt_frac"] = float(gr.mean())
    if "contact" in z.files and "contact" in gt:
        pc, gc = z["contact"].astype(bool), gt["contact"].astype(bool)
        r["contact"] = _prf(pc, gc)
        r["contact_tol2"] = tolerant_f1(pc, gc, 2)
        r["contact_gt_frac"] = float(gc.mean())
    # keypoints: probes (GT keypoints tracked by the same tracker call) and pseudo points vs nearest GT keypoint
    thr = PCK_FRAC * D
    gk, gv = gt["keypoints"], gt["keypoint_visible"].astype(bool)
    if "probe_tracks" in z.files and len(z["probe_index"]):
        pt, pv, pi, prate = z["probe_tracks"], z["probe_visible"].astype(bool), z["probe_index"], z["probe_in_mask_rate"]
        kept = prate >= H.KP_MIN_IN_MASK
        per = [pck(pt[:, j], pv[:, j], gk[:, k], gv[:, k], thr) for j, k in enumerate(pi)]
        per_l = [pck(pt[:, j], pv[:, j], gk[:, k], gv[:, k], PCK_FRAC_LOOSE * D) for j, k in enumerate(pi)]
        r["probe_pck"] = _wmean(per)
        r["probe_pck_gate_kept"] = _wmean([p for p, k in zip(per, kept) if k])
        r["probe_pck_gate_rejected"] = _wmean([p for p, k in zip(per, kept) if not k])
        r["probe_pck05_gate_kept"] = _wmean([p for p, k in zip(per_l, kept) if k])
        r["probe_n"], r["probe_kept"] = int(len(pi)), int(kept.sum())
    kpinfo = info.get("keypoints", {})
    if "keypoints" in z.files and kpinfo.get("query_points"):
        fi = kpinfo["query_frame"]
        names = [str(n) for n in z["keypoint_names"]]
        qn = kpinfo["query_names"]
        qp = np.asarray(kpinfo["query_points"])
        per, per_ee, per_l = [], [], []
        ok_g = gv[fi] & np.isfinite(gk[fi]).all(-1)
        for j, n in enumerate(names):
            q = qp[qn.index(n)]
            if not ok_g.any():
                break
            dist = np.where(ok_g, np.linalg.norm(gk[fi] - q, axis=-1), np.inf)
            k = int(np.argmin(dist))
            if dist[k] > NEAR_GT_FRAC * D:
                continue
            off = gk[fi, k] - q  # displacement error: pseudo point motion vs its nearest GT keypoint's motion
            pvis = z["keypoint_visible"][:, j].astype(bool)
            res = pck(z["keypoints"][:, j] + off, pvis, gk[:, k], gv[:, k], thr)
            per.append(res)
            per_l.append(pck(z["keypoints"][:, j] + off, pvis, gk[:, k], gv[:, k], PCK_FRAC_LOOSE * D))
            if n.endswith("gripper_base"):
                per_ee.append(res)
        r["pseudo_kp_matched"] = len(per)
        r["pseudo_kp_pck"] = _wmean(per)
        r["pseudo_kp_pck05"] = _wmean(per_l)
        r["pseudo_gripper_pck"] = _wmean(per_ee)
    return r


def _wmean(pairs) -> float | None:
    pairs = [(p, n) for p, n in pairs if p is not None and n]
    return float(sum(p * n for p, n in pairs) / sum(n for _, n in pairs)) if pairs else None


# ----------------------------------------------------------------------------- aggregate


def _stats(xs) -> dict | None:
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"n": len(xs), "mean": round(float(np.mean(xs)), 3), "median": round(float(np.median(xs)), 3)}


def aggregate(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]

    def block(rs):
        acc = lambda k: [r for r in rs if k in r["accepted"]]
        f1 = lambda xs, key: _stats([x[key]["f1"] for x in xs if x.get(key)])
        out = {
            "n": len(rs),
            "quality": {q: sum(r["quality"] == q for r in rs) for q in ("good", "partial", "robot_fail")},
            "robot_iou_all": _stats([r["robot_iou"] for r in rs]),
            "robot_iou_accepted": _stats([r["robot_iou"] for r in acc("robot_mask")]),
            "robot_iou_rejected": _stats([r["robot_iou"] for r in rs if "robot_mask" not in r["accepted"]]),
            "robot_pixel_precision_accepted": _stats([r.get("robot_prec") for r in acc("robot_mask")]),
            "robot_pixel_recall_accepted": _stats([r.get("robot_rec") for r in acc("robot_mask")]),
            "robot_gt_frac": _stats([r.get("robot_gt_frac") for r in rs]),
            "robot_accept_precision@0.5": _frac([r["robot_iou"] >= IOU_OK for r in acc("robot_mask")]),
            "robot_false_reject_rate@0.5": _frac([r["robot_iou"] >= IOU_OK for r in rs
                                                  if "robot_mask" not in r["accepted"] and r["robot_iou"] is not None]),
            "object_iou_all": _stats([r.get("object_iou") for r in rs]),
            "object_iou_accepted": _stats([r.get("object_iou") for r in acc("object_mask")]),
            "object_accept_precision@0.5": _frac([(r.get("object_iou") or 0) >= IOU_OK for r in acc("object_mask")]),
            "object_presence_acc_accepted": _stats([r["object_presence"]["acc"] for r in acc("object_mask")]),
            "at_rest_acc_accepted": _stats([r.get("at_rest_acc") for r in acc("object_at_rest")]),
            "contact_f1_accepted": f1(acc("contact"), "contact"),
            "contact_f1_tol2_accepted": f1(acc("contact"), "contact_tol2"),
            "contact_f1_all": f1(rs, "contact"),
            "probe_pck_all": _stats([r.get("probe_pck") for r in rs]),
            "probe_pck_gate_kept": _stats([r.get("probe_pck_gate_kept") for r in rs]),
            "probe_pck_gate_rejected": _stats([r.get("probe_pck_gate_rejected") for r in rs]),
            "pseudo_kp_pck_accepted": _stats([r.get("pseudo_kp_pck") for r in acc("keypoints")]),
            "pseudo_gripper_pck_accepted": _stats([r.get("pseudo_gripper_pck") for r in acc("keypoints")]),
        }
        out["pseudo_kp_pck05_accepted"] = _stats([r.get("pseudo_kp_pck05") for r in acc("keypoints")])
        out["probe_pck05_gate_kept"] = _stats([r.get("probe_pck05_gate_kept") for r in rs])
        good = [r for r in rs if r["quality"] == "good"]
        out["good_flag_precision"] = _frac([_truly_good(r) for r in good])
        out["good_flag_precision_def"] = (f"robot IoU>={IOU_OK} and (object IoU>={IOU_OK} if object accepted) and "
                                          f"(pseudo kp PCK@{PCK_FRAC}>=0.5 if keypoints accepted; unmatched = fail)")
        out["non_good_truly_good_rate"] = _frac([_truly_good(r) for r in rs if r["quality"] != "good"])
        for name, kw in GOOD_VARIANTS.items():
            out[f"good_flag_precision[{name}]"] = _frac([_truly_good(r, **kw) for r in good])
        # which condition fails among "good" sources (each evaluated only where it applies)
        out["good_component_pass"] = {
            "robot_iou>=0.5": _frac([(r["robot_iou"] or 0) >= IOU_OK for r in good]),
            "object_iou>=0.5|accepted": _frac([(r.get("object_iou") or 0) >= IOU_OK for r in good
                                              if "object_mask" in r["accepted"]]),
            "pseudo_kp_pck>=0.5|accepted,matched": _frac([r["pseudo_kp_pck"] >= 0.5 for r in good
                                                          if "keypoints" in r["accepted"]
                                                          and r.get("pseudo_kp_pck") is not None]),
            "pseudo_kp_unmatched|accepted": _frac([r.get("pseudo_kp_pck") is None for r in good
                                                   if "keypoints" in r["accepted"]]),
            "contact_f1_tol2>=0.5|accepted": _frac([((r.get("contact_tol2") or {}).get("f1") or 0) >= 0.5
                                                    for r in good if "contact" in r["accepted"]]),
        }
        return out

    res = {"n_sources": len(rows), "n_errors": len(rows) - len(ok), "pck_threshold_frac_of_diag": PCK_FRAC,
           "overall": block(ok)}
    for key in ("domain", "camera", "embodiment"):
        groups = defaultdict(list)
        for r in ok:
            groups[r[key] if key != "camera" else f"{r['domain']}:{r['camera']}"].append(r)
        if key == "embodiment":
            groups = {k: v for k, v in groups.items() if v[0]["domain"] == "robotwin"}
        res[f"by_{key}"] = {k: block(v) for k, v in sorted(groups.items())}
    return res


GOOD_VARIANTS = {
    # keypoints judged by GT probes that pass the same in-mask gate (tracker accuracy, no nearest-GT matching)
    "kp_by_probe@0.02": {"kp_keys": ("probe_pck_gate_kept",)},
    "kp_by_probe@0.05": {"kp_keys": ("probe_pck05_gate_kept",)},
    "kp_pseudo@0.05": {"kp_keys": ("pseudo_kp_pck05", "probe_pck05_gate_kept")},
    "masks_only": {"kp_keys": None},
}


def _truly_good(r: dict, kp_keys: tuple | None = ("pseudo_kp_pck",)) -> bool:
    """``kp_keys``: first available per-source keypoint score is used; None skips the keypoint criterion."""
    if r["robot_iou"] is None or r["robot_iou"] < IOU_OK:
        return False
    if "object_mask" in r["accepted"] and (r.get("object_iou") or 0) < IOU_OK:
        return False
    if kp_keys and "keypoints" in r["accepted"]:
        v = next((r[k] for k in kp_keys if r.get(k) is not None), None)
        if v is None or v < 0.5:
            return False
    return True


def _frac(bs) -> dict | None:
    bs = list(bs)
    return {"n": len(bs), "rate": round(sum(bs) / len(bs), 3)} if bs else None


def run(ids: list[str], out: Path | None = None) -> dict:
    rows = [score_one(i) for i in ids]
    res = {"_doc": "Pseudo-GT pipeline run with GT hidden (only gripper_closed kept) on sim sources; "
                   "metrics vs exact sim GT. See docs/bench_pseudo_gt.md.",
           **aggregate(rows), "per_source": rows}
    write_json(res, out or BENCH_OUT / "pseudo_gt" / "validation_sim.json")
    return res
