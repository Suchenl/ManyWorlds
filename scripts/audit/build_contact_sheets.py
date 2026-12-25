#!/usr/bin/env python3
"""Blinded contact sheets for the model auditor (and the human-calibration check): per video ONE JPEG with

  * 8 time-aligned frame pairs, laid out as two blocks of 4 columns: row "S" = source, row "G" = generated directly
    below it at the same time index (the generated video is aligned to the source exactly like the W1 scorer,
    scripts/kp_redesign_track.load_job: same frame mapping, valid-box crop);
  * a robot-crop strip: the same 8 times cropped to the box around the source's ground-truth / pseudo-GT robot
    keypoints (union over the clip, padded), source above generated, with the source end-effector position drawn as
    a small red ring at the same pixel on BOTH crops (a fixed reference for judging robot position / timing).
No unit name, run, attempt, gate score or decision is drawn; the header only has the anonymous item id.
CPU only; run on a remote node.

    python scripts/audit/build_contact_sheets.py --sample outputs/tmp/model_audit/sample.jsonl
    python scripts/audit/build_contact_sheets.py --eye120          # the 120 development labels (prompt validation)

Writes <audit>/sheets/<item>.jpg and <audit>/sheets_meta.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))
W = Path(os.environ.get("W", os.path.expandvars("${MANYWORLDS_OUTPUT}/prod")))
os.environ.setdefault("KP_MAX_FRAMES", "100000")

N_T = 8
CELL_W = 360
CROP_H = 180
FR = np.linspace(0.02, 0.98, N_T)


def _K():
    import kp_redesign_track as K
    return K


def label(img, text, color=(255, 255, 255)):
    cv2.rectangle(img, (0, 0), (8 + 9 * len(text), 20), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return img


def fit(im, w):
    return cv2.resize(im, (w, max(1, int(round(im.shape[0] * w / im.shape[1])))), interpolation=cv2.INTER_AREA)


def robot_box(kp, kv, H, W_):
    pts = kp[kv.astype(bool)] if kp.size else np.zeros((0, 2))
    pts = pts[np.isfinite(pts).all(1)] if len(pts) else pts
    if len(pts) < 2:
        return None
    x0, y0 = np.percentile(pts, 1, axis=0)
    x1, y1 = np.percentile(pts, 99, axis=0)
    pad = 0.25 * max(x1 - x0, y1 - y0, 40)
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(W_, x1 + pad), min(H, y1 + pad)
    if x1 - x0 < 24 or y1 - y0 < 24:
        return None
    return int(x0), int(y0), int(x1), int(y1)


def one(job: dict, out: str) -> dict:
    from manyworlds.bench.metrics.preservation import keypoint_groups
    K = _K()
    dst = Path(out) / f"{job['item']}.jpg"
    try:
        g, srec, pol, src, gen, gt, key, info, stride = K.load_job(job)
    except Exception as e:  # noqa: BLE001
        return {"item": job["item"], "error": f"{type(e).__name__}: {e}"[:300]}
    T = min(len(src), len(gen))
    ts = [int(f * (T - 1)) for f in FR]
    H, Wd = src.shape[1:3]
    blocks = []
    for half in (ts[:4], ts[4:]):
        rs, rg = [], []
        for t in half:
            rs.append(label(fit(src[t], CELL_W), f"S t={t}"))
            rg.append(label(fit(gen[t], CELL_W), f"G t={t}", (255, 230, 120)))
        sep = np.full((4, CELL_W * 4, 3), 255, np.uint8)
        blocks += [np.hstack(rs), np.hstack(rg), sep, sep]
    grid = np.vstack(blocks[:-2])
    box, ee_ok = None, False
    if "keypoints" in gt:
        kp, kv = gt["keypoints"][::stride], gt["keypoint_visible"][::stride]
        box = robot_box(kp[:T], kv[:T], H, Wd)
        groups = keypoint_groups(gt["keypoint_names"])
        ees = [gr.ee for gr in groups if gr.ee is not None]
    strip = None
    if box is not None:
        x0, y0, x1, y1 = box
        cw = max(1, int(round(CROP_H * (x1 - x0) / (y1 - y0))))
        cw = min(cw, CELL_W * 4 // N_T)
        rows = []
        for vid, tag in ((src, "S"), (gen, "G")):
            cells = []
            for t in ts:
                c = vid[t, y0:y1, x0:x1].copy()
                for j in ees:
                    p, v = kp[t, j], kv[t, j]
                    if v and np.isfinite(p).all():
                        ee_ok = True
                        cv2.circle(c, (int(p[0] - x0), int(p[1] - y0)), max(4, int(0.03 * (x1 - x0))), (255, 0, 0), 2)
                cells.append(cv2.resize(c, (cw, CROP_H), interpolation=cv2.INTER_AREA))
            row = np.hstack(cells)
            rows.append(label(np.pad(row, ((0, 0), (0, CELL_W * 4 - row.shape[1]), (0, 0))), f"{tag} robot crop"))
        strip = np.vstack([np.full((8, CELL_W * 4, 3), 255, np.uint8), rows[0], rows[1]])
    head = np.zeros((26, CELL_W * 4, 3), np.uint8)
    cv2.putText(head, f"item {job['item']}  |  S = source (top), G = generated (below), same time index"
                + ("  |  red ring = source end-effector" if ee_ok else ""), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    sheet = np.vstack([head, grid] + ([strip] if strip is not None else []))
    cv2.imwrite(str(dst), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    return {"item": job["item"], "frames": T, "ts": ts, "crop": box is not None, "ee_marked": ee_ok,
            "wh": [sheet.shape[1], sheet.shape[0]], "frame_map": {k: v for k, v in info.items() if k != "valid_box"}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", default=str(REPO / "outputs/tmp/model_audit/sample.jsonl"))
    ap.add_argument("--eye120", action="store_true", help="build the 120 development-label sheets into <out>/eye120")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    if args.eye120:
        a = json.loads((REPO / "outputs/bench/cache/w1/pilot/report/eye_audit_2026-10-01.json").read_text())
        jobs = [{"item": f"e{i:03d}", "root": str(REPO / "outputs/bench/generations" / r / "w1root"), "model": m, "unit": u}
                for i, (r, m, u) in enumerate(a["items"])]
        out = Path(args.out or REPO / "outputs/tmp/model_audit/eye120")
    else:
        jobs = [{"item": s["item"], "root": str(W), "model": s["run"], "unit": s["unit"]}
                for s in map(json.loads, open(args.sample))]
        out = Path(args.out or Path(args.sample).parent)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(one, jobs, [str(out / "sheets")] * len(jobs), chunksize=4))
    (out / "sheets_meta.json").write_text(json.dumps({r["item"]: r for r in res}, indent=0))
    bad = [r for r in res if "error" in r]
    print(json.dumps({"sheets": len(res) - len(bad), "errors": len(bad), "no_crop": sum(1 for r in res if r.get("crop") is False),
                      "first_errors": bad[:3]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
