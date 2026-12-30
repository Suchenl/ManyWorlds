#!/usr/bin/env python3
"""W1: calibrate and validate the gripper-state-free contact F1 on sources and W3 reference videos.

    python scripts/bench_contact_validate.py select                       # items.json (CPU)
    python scripts/bench_contact_validate.py measure --shard i --nshard n # SAM 2.1 object + CoWTracker (GPU)
    python scripts/bench_contact_validate.py evaluate                     # calibrate + AUROC tables (CPU)

Only third-person cameras. MotionContactParams are fit on calibration sources (source-as-generated,
measured signals vs GT contact) with a 2-fold split by episode; each reference video is scored with
the parameters of the fold it is not in, since W3 references are replays of calibration episodes.
Outputs under outputs/bench/cache/w1/contact/.
"""

from __future__ import annotations

import argparse
import ast
import itertools
import json
import re
import sys
import time
import traceback
import zlib
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import bench_score_preservation as S  # noqa: E402
from manyworlds.bench import metrics as M  # noqa: E402
from manyworlds.bench.metrics import preservation as P  # noqa: E402
from manyworlds.bench.paths import BENCH_OUT  # noqa: E402

OUT = BENCH_OUT / "cache" / "w1" / "contact"
REF = BENCH_OUT / "reference" / "videos"
THIRD_PERSON = {"robot0_agentview_left", "robot0_agentview_right", "agentview_left", "agentview_right", "head_camera"}
POSITIVE_TYPES = {"edit_positive", "control"}
CAP_PER_GROUP = 8
CAP_POSITIVES = 80
GATE = {M.CONTACT_F1: True, "contact_f1_vs_src": True, M.PCK_MAIN: True, M.OBJ_PRESENCE: True, M.OBJ_TRAJ_ERR: False, M.OBJ_SHAPE_ERR: False,
        M.OBJ_REST_DISP: False, M.BG_DRIFT: False, "robot_mask_iou_oracle": True}
GRID = {"r_scale": (0.8, 1.0, 1.2, 1.5), "v0": (0.01, 0.02, 0.05, 0.1), "eps": (0.25, 0.5, 0.75, 1.0),
        "smooth": (5,)}
FIT_TOL = 0.01


def episode_key(rec: dict) -> str:
    """Episode shared by a W4 source and the W3 references replayed from it."""
    if rec.get("w4_job_id"):
        return rec["w4_job_id"]
    raw = (rec.get("extra") or {}).get("raw_frames")
    if raw:
        return Path(raw).parent.name
    return re.sub(r"-(left|right|head)$", "", rec["source_id"])


def fold(key: str) -> int:
    return zlib.crc32(key.encode()) % 2


def isolation(ref: dict) -> dict:
    iso = ref.get("isolation")
    if isinstance(iso, str):
        try:
            iso = ast.literal_eval(iso)
        except (ValueError, SyntaxError):
            iso = None
    return iso if isinstance(iso, dict) else {}


def cmd_select(args) -> None:
    items = []
    cal = json.loads((REPO / "configs/bench/sources_calibration.json").read_text())["sources"]
    for sid in sorted(s for v in cal.values() for s in v):
        f = BENCH_OUT / "sources" / sid / "source.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        if r["camera"] not in THIRD_PERSON:
            continue
        ep = episode_key(r)
        items.append({"id": sid, "kind": "source", "ref_type": "source", "magnitude": None, "domain": r["domain"],
                      "interaction_type": r.get("interaction_type"), "video": r["video_path"], "gt": r["gt_path"],
                      "fps": r["fps"], "camera_moving": bool(r["camera_moving"]), "episode": ep, "fold": fold(ep)})
    groups = defaultdict(list)
    for f in sorted(REF.glob("*/ref.json")):
        r = json.loads(f.read_text())
        if r.get("camera") not in THIRD_PERSON or r.get("status") not in (None, "ok"):
            continue
        if not Path(r["video_path"]).exists():
            continue
        mag = (r.get("perturbation") or {}).get("magnitude")
        key = (r["domain"], "positive" if r["ref_type"] in POSITIVE_TYPES else r["ref_type"],
               None if r["ref_type"] in POSITIVE_TYPES else mag)
        groups[key].append(r)
    for key, rows in sorted(groups.items(), key=str):
        rows.sort(key=lambda r: (not (OUT / "meas" / f"{r['ref_id']}.npz").exists(), zlib.crc32(r["ref_id"].encode())))
        by_task = defaultdict(list)
        for r in rows:
            by_task[r.get("interaction_type")].append(r)
        cap = CAP_POSITIVES if key[1] == "positive" else CAP_PER_GROUP
        picked = [r for r in itertools.chain(*itertools.zip_longest(*by_task.values())) if r is not None][:cap]
        picked += [r for r in rows if r["ref_type"] == "control" and r not in picked]
        for r in picked:
            ep = episode_key(r)
            iso = isolation(r)
            items.append({"id": r["ref_id"], "kind": "reference", "ref_type": key[1], "magnitude": key[2],
                          "domain": r["domain"], "interaction_type": r.get("interaction_type"),
                          "video": r["video_path"], "gt": r["gt_path"], "fps": float(r.get("fps") or 20.0),
                          "camera_moving": bool(r.get("camera_moving", False)), "episode": ep, "fold": fold(ep),
                          "camera": r["camera"], "control": r["ref_type"] == "control",
                          "robot_mask_iou_oracle": iso.get("robot_mask_iou_mean"),
                          "gt_contact_diff_frames": iso.get("contact_diff_frames")})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "items.json").write_text(json.dumps(items, indent=0))
    cnt = defaultdict(int)
    for it in items:
        cnt[(it["domain"], it["ref_type"])] += 1
    for k, v in sorted(cnt.items()):
        print(k, v)
    print("total", len(items))


PER_FRAME = ("keypoints", "keypoint_visible", "contact", "object_centroid", "object_at_rest", "gripper_closed",
             "robot_mask", "object_mask")


def trim(gt: dict, n: int) -> dict:
    return {k: (v[:n] if k in PER_FRAME else v) for k, v in gt.items()}


def cmd_measure(args) -> None:
    items = json.loads((OUT / "items.json").read_text())
    items = items[args.shard::args.nshard]
    models = S.Models(Namespace(vlm_url=None))
    d = OUT / "meas"
    d.mkdir(parents=True, exist_ok=True)
    for it in items:
        f = d / f"{it['id']}.npz"
        if f.exists():
            continue
        t0 = time.time()
        try:
            frames = S.read_video(it["video"])
            gt = S.load_gt(it["gt"], *frames.shape[1:3])
            n = min(len(frames), len(gt["keypoints"]), len(gt["robot_mask"]))
            frames, gt = frames[:n], trim(gt, n)
            prompts = S.gt_instance_prompts(gt)
            obj = S.sam_instances(models.get("sam2"), frames, prompts, None).get(S.OBJ_PROMPT_ID) if prompts else None
            layout = P.build_queries(gt, it["camera_moving"])
            tracks, vis = S.track_video(models, "cowtracker", frames, layout)
            seg = P.segment_scores(gt, None, None, obj)
            rebase(models, it, frames, gt, tracks[:, : len(layout.keypoints)])
            np.savez_compressed(f, tracks=tracks.astype(np.float32), visible=vis,
                                obj_c=(P.mask_centroids(obj) if obj is not None else np.full((n, 2), np.nan)
                                       ).astype(np.float32),
                                seg=json.dumps({k: seg.get(k) for k in (M.OBJ_TRAJ_ERR, M.OBJ_PRESENCE,
                                                                        M.OBJ_SHAPE_ERR)}))
            print(f"[meas] {it['id']} {n}f {time.time() - t0:.1f}s", flush=True)
        except Exception:
            print(f"[meas] {it['id']} FAILED\n{traceback.format_exc()}", flush=True)


def rebase(models, it: dict, frames: np.ndarray, gt: dict, kp_tracks: np.ndarray) -> None:
    plan, _ = S.first_visible_plan(gt)
    n = kp_tracks.shape[1]
    b, _ = S.requery_keypoints(models, "cowtracker", frames, gt, plan, (kp_tracks, np.ones(kp_tracks.shape[:2], bool)), n)
    np.savez_compressed(OUT / "meas" / f"{it['id']}.base.npz", kp=b)


def cmd_rebase(args) -> None:
    """Late-query keypoint tracks (first visible frame) for items measured before re-querying existed."""
    items = json.loads((OUT / "items.json").read_text())[args.shard::args.nshard]
    models = S.Models(Namespace(vlm_url=None))
    for it in items:
        f = OUT / "meas" / f"{it['id']}.npz"
        if not f.exists() or (OUT / "meas" / f"{it['id']}.base.npz").exists():
            continue
        try:
            z = np.load(f)
            raw = np.load(it["gt"], allow_pickle=True)
            if all(bool(raw["keypoint_visible"][0, j]) for j in P.gripper_base_indices(raw["keypoint_names"])):
                np.savez_compressed(OUT / "meas" / f"{it['id']}.base.npz", kp=z["tracks"][:, : raw["keypoints"].shape[1]])
                continue
            frames = S.read_video(it["video"])[: len(z["tracks"])]
            gt = trim(S.load_gt(it["gt"], *frames.shape[1:3]), len(frames))
            rebase(models, it, frames, gt, z["tracks"][:, : gt["keypoints"].shape[1]])
            print(f"[rebase] {it['id']}", flush=True)
        except Exception:
            print(f"[rebase] {it['id']} FAILED\n{traceback.format_exc()}", flush=True)


def _signals(it: dict):
    f = OUT / "meas" / f"{it['id']}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    tracks, vis, obj_c = z["tracks"], z["visible"], z["obj_c"]
    raw = np.load(it["gt"], allow_pickle=True)
    w = int(raw["masks_packed_width"]) if "masks_packed_width" in raw.files else raw["robot_mask"].shape[-1] * 8
    g = trim(S.load_gt(it["gt"], raw["robot_mask"].shape[1], w), len(tracks))
    b = OUT / "meas" / f"{it['id']}.base.npz"
    if b.exists():
        tracks = tracks.copy()
        tracks[:, : g["keypoints"].shape[1]] = np.load(b)["kp"]
    elif any(not g["keypoint_visible"][0, j] for j in P.gripper_base_indices(g["keypoint_names"])):
        return None
    return g, tracks, vis, obj_c, json.loads(str(z["seg"]))


def contact_f1(g: dict, tracks: np.ndarray, obj_c: np.ndarray, fps: float, p: P.MotionContactParams) -> float | None:
    kp = tracks[:, : g["keypoints"].shape[1]]
    return P.motion_contact_f1(g, obj_c, kp, fps, p)[M.CONTACT_F1]


def contact_pred(g: dict, tracks: np.ndarray, obj_c: np.ndarray, fps: float, p: P.MotionContactParams) -> np.ndarray:
    idx = P.gripper_base_indices(g["keypoint_names"])
    diag = float(np.hypot(*g["robot_mask"].shape[1:]))
    r_src = P.motion_contact_radius(g["object_centroid"], [g["keypoints"][:, j] for j in idx], g["contact"], diag)
    r = p.r_default if r_src is None else p.r_scale * r_src
    return P.motion_contact(obj_c, [tracks[:, j] for j in idx], r, fps, diag, p)


def auroc(pos: list[float], neg: list[float], higher_better: bool) -> float | None:
    pos = np.array([x for x in pos if x is not None and np.isfinite(x)], float)
    neg = np.array([x for x in neg if x is not None and np.isfinite(x)], float)
    if len(pos) < 3 or len(neg) < 3:
        return None
    if not higher_better:
        pos, neg = -pos, -neg
    gt = (pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()
    return float(gt)


def cmd_evaluate(args) -> None:
    items = json.loads((OUT / "items.json").read_text())
    sig = {}
    for it in items:
        s = _signals(it)
        if s is not None:
            sig[it["id"]] = s
    print(f"[eval] {len(sig)}/{len(items)} measured", flush=True)
    src = [it for it in items if it["kind"] == "source" and it["id"] in sig]
    grid = [P.MotionContactParams(r_scale=a, v0=b, eps=c, smooth=d) for a, b, c, d in
            itertools.product(GRID["r_scale"], GRID["v0"], GRID["eps"], GRID["smooth"])]

    def fit(subset):
        """Max mean source F1; sources have no negatives, so among fits within FIT_TOL of the best the
        strictest (smallest eps, v0, r_scale) wins."""
        scored = []
        for p in grid:
            rd = [P.motion_contact_radius(sig[i["id"]][0]["object_centroid"],
                                          [sig[i["id"]][0]["keypoints"][:, j] for j in
                                           P.gripper_base_indices(sig[i["id"]][0]["keypoint_names"])],
                                          sig[i["id"]][0]["contact"],
                                          float(np.hypot(*sig[i["id"]][0]["robot_mask"].shape[1:]))) for i in subset]
            rd = [x for x in rd if x is not None]
            p = P.MotionContactParams(p.r_scale, float(p.r_scale * np.median(rd)) if rd else 0.1, p.v0, p.eps,
                                      p.smooth)
            fs = [contact_f1(sig[i["id"]][0], sig[i["id"]][1], sig[i["id"]][3], i["fps"], p) for i in subset]
            fs = [x for x in fs if x is not None]
            scored.append((float(np.mean(fs)) if fs else -1.0, p))
        top = max(s for s, _ in scored)
        return min(((s, p) for s, p in scored if s >= top - FIT_TOL), key=lambda sp: (sp[1].eps, sp[1].v0,
                                                                                       sp[1].r_scale))[::-1]

    params = {}
    for k in (0, 1):
        params[k], f_ = fit([i for i in src if i["fold"] == k])
        print(f"[eval] fold {k} params {params[k]} train F1 {f_:.3f}", flush=True)
    params["all"], f_ = fit(src)
    print(f"[eval] all params {params['all']} F1 {f_:.3f}", flush=True)

    for it in items:
        if it["kind"] == "reference" and it.get("robot_mask_iou_oracle") is None:
            f = Path(it["video"]).parent / "ref.json"
            it["robot_mask_iou_oracle"] = isolation(json.loads(f.read_text())).get("robot_mask_iou_mean")
    controls = {(it["episode"], it.get("camera")): it for it in items if it.get("control") and it["id"] in sig}
    rows = []
    for it in items:
        if it["id"] not in sig:
            continue
        g, tracks, vis, obj_c, seg = sig[it["id"]]
        p = params[1 - it["fold"]]
        ctrl = controls.get((it["episode"], it.get("camera")))
        vs_src = None
        if ctrl is not None and it["kind"] == "reference" and not it.get("control"):
            gc, tc, _, oc, _ = sig[ctrl["id"]]
            a, b = contact_pred(g, tracks, obj_c, it["fps"], p), contact_pred(gc, tc, oc, ctrl["fps"], p)
            n_ = min(len(a), len(b))
            vs_src = P.f1(a[:n_], b[:n_])
        layout_k = g["keypoints"].shape[1]
        row = {k: it[k] for k in ("id", "kind", "ref_type", "magnitude", "domain", "interaction_type", "fold")}
        row[M.CONTACT_F1] = contact_f1(g, tracks, obj_c, it["fps"], p)
        row["contact_f1_vs_src"] = vs_src
        row["gt_contact_frames"] = int(np.asarray(g["contact"], bool).sum())
        kp = tracks[:, :layout_k]
        diag = float(np.hypot(*g["robot_mask"].shape[1:]))
        row[M.PCK_MAIN] = P.pck_metrics(kp, g["keypoints"], g["keypoint_visible"].astype(bool), diag)[M.PCK_MAIN]
        lay = P.build_queries({"robot_mask": g["robot_mask"], "object_mask": g.get("object_mask"),
                               "keypoints": g["keypoints"]}, it["camera_moving"])
        _, obj_t, bg_t = lay.split(tracks)
        _, _, bg_v = lay.split(vis)
        if "object_at_rest" in g and obj_t.shape[1]:
            row[M.OBJ_REST_DISP] = P.passive_stability(np.median(obj_t, 1), g["object_centroid"], g["object_at_rest"],
                                                       diag)[M.OBJ_REST_DISP]
        row[M.BG_DRIFT] = None if it["camera_moving"] else P.background_drift(bg_t, bg_v, diag)[M.BG_DRIFT]
        row.update(seg)
        row["robot_mask_iou_oracle"] = it.get("robot_mask_iou_oracle")
        rows.append(row)
    (OUT / "rows.json").write_text(json.dumps(rows))

    report = {"params": {str(k): {f: getattr(v, f) for f in ("r_scale", "r_default", "v0", "eps", "smooth")}
                         for k, v in params.items()}}
    sa = defaultdict(list)
    for r in rows:
        if r["kind"] == "source":
            sa[(r["domain"], r["interaction_type"])].append(r[M.CONTACT_F1])
    report["source_as_generated"] = {f"{d}:{t}": {"n": len(v), "mean": _m(v), "median": _md(v)}
                                     for (d, t), v in sorted(sa.items(), key=str)}
    tables = {}
    for dom in sorted({r["domain"] for r in rows}):
        for task in sorted({r["interaction_type"] for r in rows if r["domain"] == dom}, key=str) + ["all"]:
            sel = [r for r in rows if r["domain"] == dom and r["kind"] == "reference"
                   and (task == "all" or r["interaction_type"] == task)]
            pos = [r for r in sel if r["ref_type"] == "positive"]
            if len(pos) < 3:
                continue
            kinds = sorted({(r["ref_type"], r["magnitude"]) for r in sel if r["ref_type"] != "positive"}, key=str)
            kinds += sorted({(rt, "all") for rt, _ in kinds})
            for (rt, mag) in kinds:
                neg = [r for r in sel if r["ref_type"] == rt and (mag == "all" or r["magnitude"] == mag)]
                ent = {"n_pos": len(pos), "n_neg": len(neg),
                       "contact_f1_pos_mean": _m([r[M.CONTACT_F1] for r in pos]),
                       "contact_f1_neg_mean": _m([r[M.CONTACT_F1] for r in neg]),
                       "vs_src_pos_mean": _m([r["contact_f1_vs_src"] for r in pos]),
                       "vs_src_neg_mean": _m([r["contact_f1_vs_src"] for r in neg])}
                for k, hb in GATE.items():
                    ent[k] = auroc([r.get(k) for r in pos], [r.get(k) for r in neg], hb)
                tables[f"{dom}|{task}|{rt}|{mag}"] = ent
    report["auroc"] = tables
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["params"], indent=1))
    print(json.dumps(report["source_as_generated"], indent=1))
    for k, v in tables.items():
        if k.endswith("|all"):
            print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})


def _m(v):
    v = [x for x in v if x is not None]
    return round(float(np.mean(v)), 3) if v else None


def _md(v):
    v = [x for x in v if x is not None]
    return round(float(np.median(v)), 3) if v else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "measure", "rebase", "evaluate"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    args = ap.parse_args()
    globals()[f"cmd_{args.cmd}"](args)


if __name__ == "__main__":
    main()
