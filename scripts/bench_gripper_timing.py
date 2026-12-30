#!/usr/bin/env python3
"""W1: source-relative gripper timing check on W3 reference videos (no absolute open/closed reading).

    python scripts/bench_gripper_timing.py select                        # items.json (CPU)
    python scripts/bench_gripper_timing.py measure --shard i --nshard n  # per-frame change signals (GPU)
    python scripts/bench_gripper_timing.py evaluate                      # lags + AUROC tables (CPU)

Source V = the W3 control replay of the same source + camera; V̂ = an edited positive or a
gripper_mistime replay. Both videos are cropped with the same per-frame geometry, taken from the
source GT (centre = mean of gripper-base and the two finger keypoints). Per-frame change signals
(DINOv3 crop-feature cosine distance to the previous frame, base-compensated Farneback flow residual,
mean absolute pixel difference) are compared near each source open/close transition (source GT
finger aperture) by the normalised cross-correlation lag. Outputs under outputs/bench/cache/w1/gtiming/.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from manyworlds.bench.metrics import gripper_state as G  # noqa: E402
from manyworlds.bench.paths import BENCH_OUT  # noqa: E402

OUT = BENCH_OUT / "cache" / "w1" / "gtiming"
REF = BENCH_OUT / "reference"
THIRD_PERSON = {"robot0_agentview_left", "robot0_agentview_right", "agentview_left", "agentview_right", "head_camera"}
SIGNALS = ("dino", "flow", "pix")
MAIN_SIGNAL = "dino"
CROP_OUT = 224
SMALL = 112
CROP_SCALE = 3.0
TIGHT_SCALE = 2.0
WIN = 24        # frames either side of a source transition
MAX_LAG = 16
MIN_STATE_FRAMES = 3


def manifest_rows() -> dict[str, dict]:
    rows = {}
    for f in [REF / "manifest.jsonl", *sorted((REF / "manifest_parts").glob("*.jsonl"))]:
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["ref_id"]] = r
    return rows


def cmd_select(args) -> None:
    rows = [r for r in manifest_rows().values()
            if r.get("camera") in THIRD_PERSON and r.get("status") in (None, "ok") and Path(r["video_path"]).exists()]
    controls = {(r["source_id"], r["camera"]): r for r in rows if r["ref_type"] == "control"}
    items = [{"id": r["ref_id"], "ref_type": "control", "video": r["video_path"], "gt": r["gt_path"],
              "control": r["ref_id"], "source_id": r["source_id"]} for r in controls.values()]
    for r in rows:
        if r["ref_type"] not in ("edit_positive", "gripper_mistime"):
            continue
        c = controls.get((r["source_id"], r["camera"]))
        if c is None:
            continue
        items.append({"id": r["ref_id"], "ref_type": r["ref_type"], "video": r["video_path"], "gt": r["gt_path"],
                      "control": c["ref_id"], "source_id": r["source_id"],
                      "family": (r.get("edit") or {}).get("family") or "noedit",
                      "magnitude": (r.get("perturbation") or {}).get("magnitude")})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "items.json").write_text(json.dumps(items, indent=0))
    cnt = defaultdict(int)
    for it in items:
        cnt[(it["source_id"][:2], it["ref_type"], it.get("magnitude"))] += 1
    for k, v in sorted(cnt.items(), key=str):
        print(k, v)
    print("total", len(items))


def arm_keypoints(names) -> list[tuple[int, int, int]]:
    """(base, finger, finger) keypoint indices per arm, arms in sorted prefix order (= aperture columns)."""
    by_arm: dict[str, list[int]] = {}
    for i, n in enumerate(str(n) for n in names):
        by_arm.setdefault(re.split(r"[:/]", n)[0] if re.search(r"[:/]", n) else "", []).append(i)
    return [(idx[-3], idx[-2], idx[-1]) for _, idx in sorted(by_arm.items()) if len(idx) >= 3]


def crop_geometry(gt, h: int, w: int, crop: str = "wide") -> list[tuple[np.ndarray, float, np.ndarray]]:
    """Per arm: (T, 2) crop centre, crop side px, (T,) centre-in-frame, from the source GT keypoints.
    wide: centre of base + fingers, side CROP_SCALE x base-to-finger reach; tight: finger midpoint,
    side TIGHT_SCALE x finger spread (the fingers are a few hundred px at 480p and vanish in a wide crop)."""
    kp = np.asarray(gt["keypoints"], float)
    out = []
    for b, f1, f2 in arm_keypoints(gt["keypoint_names"]):
        pts = kp[:, [b, f1, f2]]
        if crop == "tight":
            c = pts[:, 1:].mean(1)
            ext = np.linalg.norm(pts[:, 1] - pts[:, 2], axis=-1)
            scale, lo, hi = TIGHT_SCALE, 32 * h / 480, 0.25 * min(h, w)
        else:
            c = pts.mean(1)
            ext = np.linalg.norm(pts[:, 1:] - pts[:, :1], axis=-1).max(1)
            scale, lo, hi = CROP_SCALE, 64 * h / 480, 0.4 * min(h, w)
        ok = G.in_frame_xy(c, h, w)
        ext = ext[ok]
        ext = ext[np.isfinite(ext)]
        side = float(np.clip(scale * np.percentile(ext, 90), lo, hi)) if len(ext) else lo
        out.append((c, side, ok))
    return out


def _pool(x: np.ndarray, crop: str) -> float:
    return float(np.percentile(x, 95)) if crop == "tight" else float(x.mean())


def change_signals(frames: np.ndarray, geom, dino, crop: str = "wide") -> dict[str, np.ndarray]:
    """(n_arm, T) per-frame change to the previous frame for each signal; NaN where the centre is off-frame.
    Pixel / flow change is pooled by the mean (wide) or the 95th percentile (tight)."""
    import cv2

    t_ = len(frames)
    res = {k: np.full((len(geom), t_), np.nan, np.float32) for k in SIGNALS}
    for a, (c, side, ok) in enumerate(geom):
        crops, _ = G.crop_frames(frames, c[:t_], side, CROP_OUT)
        f = dino(crops).astype(np.float32)
        f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-8
        res["dino"][a, 1:] = 1.0 - (f[1:] * f[:-1]).sum(1)
        gray = np.stack([cv2.resize(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (SMALL, SMALL), interpolation=cv2.INTER_AREA)
                         for x in crops]).astype(np.float32)
        for t in range(1, t_):
            res["pix"][a, t] = _pool(np.abs(gray[t] - gray[t - 1]), crop) / 255.0
            fl = cv2.calcOpticalFlowFarneback(gray[t - 1].astype(np.uint8), gray[t].astype(np.uint8), None,
                                              0.5, 3, 15, 3, 5, 1.2, 0)
            fl = fl - np.median(fl.reshape(-1, 2), 0)
            res["flow"][a, t] = _pool(np.linalg.norm(fl, axis=-1), crop)
        bad = ~(ok[:t_] & np.roll(ok[:t_], 1))
        bad[0] = True
        for k in SIGNALS:
            res[k][a, bad] = np.nan
    return res


def sig_dir(crop: str) -> Path:
    return OUT / ("sig" if crop == "wide" else f"sig_{crop}")


def cmd_measure(args) -> None:
    import bench_score_preservation as S

    items = json.loads((OUT / "items.json").read_text())[args.shard::args.nshard]
    by_id = {it["id"]: it for it in json.loads((OUT / "items.json").read_text())}
    dino = G.DinoFeatures(grid=4)
    d = sig_dir(args.crop)
    d.mkdir(parents=True, exist_ok=True)
    for it in items:
        f = d / f"{it['id']}.npz"
        if f.exists():
            continue
        t0 = time.time()
        try:
            frames = S.read_video(it["video"])
            h, w = frames.shape[1:3]
            ctrl_gt = np.load(by_id[it["control"]]["gt"], allow_pickle=True)
            n = min(len(frames), len(ctrl_gt["keypoints"]))
            geom = crop_geometry(ctrl_gt, h, w, args.crop)
            sig = change_signals(frames[:n], geom, dino, args.crop)
            np.savez_compressed(f, **sig)
            print(f"[sig] {it['id']} {n}f {len(geom)}arm {time.time() - t0:.1f}s", flush=True)
        except Exception:
            print(f"[sig] {it['id']} FAILED\n{traceback.format_exc()}", flush=True)


def transitions(aperture: np.ndarray, embodiment: str) -> list[int]:
    """Frames where the source finger-aperture state flips, holding >= MIN_STATE_FRAMES on both sides."""
    closed = G.median_smooth(G.closed_from_aperture(aperture, embodiment).astype(float), 5) > 0.5
    k = MIN_STATE_FRAMES
    return [t for t in range(k, len(closed) - k + 1)
            if closed[t] != closed[t - 1] and (closed[t:t + k] == closed[t]).all()
            and (closed[t - k:t] == closed[t - 1]).all()]


def ncc_lag(a: np.ndarray, b: np.ndarray, t: int) -> tuple[float | None, float | None]:
    """(xcorr lag, peak offset) of b relative to a in the window around source transition t (+ = b later)."""
    n = len(a)
    lo, hi = max(1, t - WIN), min(n, t + WIN + 1)
    best, lag = -np.inf, None
    for l_ in range(-MAX_LAG, MAX_LAG + 1):
        i = np.arange(lo, hi)
        j = i + l_
        m = (j >= 1) & (j < len(b))
        x, y = a[i[m]], b[j[m]]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 8:
            continue
        x, y = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
        den = np.sqrt((x * x).sum() * (y * y).sum())
        if den <= 0:
            continue
        r = float((x * y).sum() / den)
        if r > best:
            best, lag = r, l_
    lo2, hi2 = max(1, t - WIN), min(n, len(b), t + WIN + 1)
    wa, wb = a[lo2:hi2], b[lo2:hi2]
    peak = None
    if np.isfinite(wa).any() and np.isfinite(wb).any():
        peak = float(np.nanargmax(wb) - np.nanargmax(wa))
    return (None if lag is None else float(lag)), peak


def auroc_lower_better(pos, neg) -> float | None:
    pos = np.array([x for x in pos if x is not None and np.isfinite(x)], float)
    neg = np.array([x for x in neg if x is not None and np.isfinite(x)], float)
    if len(pos) < 3 or len(neg) < 3:
        return None
    return float((neg[None] > pos[:, None]).mean() + 0.5 * (neg[None] == pos[:, None]).mean())


def cmd_evaluate(args) -> None:
    items = json.loads((OUT / "items.json").read_text())
    by_id = {it["id"]: it for it in items}
    rows = []
    n_missing = 0
    for it in items:
        if it["ref_type"] == "control":
            continue
        fs, fc = sig_dir(args.crop) / f"{it['id']}.npz", sig_dir(args.crop) / f"{it['control']}.npz"
        if not (fs.exists() and fc.exists()):
            n_missing += 1
            continue
        s, c = np.load(fs), np.load(fc)
        ctrl_gt = np.load(by_id[it["control"]]["gt"], allow_pickle=True)
        ap = ctrl_gt["gripper_aperture_m"].reshape(len(ctrl_gt["gripper_aperture_m"]), -1)
        embs = G.arm_embodiments(it["source_id"]) if it["source_id"].startswith("rt-") else ["panda"]
        for col in range(min(ap.shape[1], s["dino"].shape[0])):
            ts = transitions(ap[:, col], embs[col])
            if not ts:
                continue
            row = {k: it.get(k) for k in ("id", "ref_type", "family", "magnitude", "source_id")}
            row.update(domain="rt" if it["source_id"].startswith("rt-") else "rc", arm=col, embodiment=embs[col], n_trans=len(ts))
            for k in SIGNALS:
                lags, peaks = zip(*[ncc_lag(c[k][col], s[k][col], t) for t in ts])
                lg = [x for x in lags if x is not None]
                pk = [x for x in peaks if x is not None]
                row[f"{k}_lag"] = float(np.mean(np.abs(lg))) if lg else None
                row[f"{k}_lag_signed"] = float(np.median(lg)) if lg else None
                row[f"{k}_peak"] = float(np.mean(np.abs(pk))) if pk else None
            rows.append(row)
    sfx = "" if args.crop == "wide" else f"_{args.crop}"
    (OUT / f"rows{sfx}.json").write_text(json.dumps(rows))
    print(f"[eval] {len(rows)} arm rows, {n_missing} items missing signals", flush=True)

    scores = [f"{k}_{m}" for k in SIGNALS for m in ("lag", "peak")]
    tables = {}

    def add(name, pos, neg):
        ent = {"n_pos": len(pos), "n_neg": len(neg)}
        for sc in scores:
            ent[sc] = auroc_lower_better([r[sc] for r in pos], [r[sc] for r in neg])
        ent["pos_lag_mean"] = _m([r[f"{MAIN_SIGNAL}_lag"] for r in pos])
        ent["neg_lag_mean"] = _m([r[f"{MAIN_SIGNAL}_lag"] for r in neg])
        ent["neg_signed_lag_median"] = _m([r[f"{MAIN_SIGNAL}_lag_signed"] for r in neg], np.median)
        tables[name] = ent

    groups = {"all": lambda r: True, "robocasa": lambda r: r["domain"] == "rc", "robotwin": lambda r: r["domain"] == "rt"}
    for e in sorted({r["embodiment"] for r in rows}):
        groups[f"emb:{e}"] = lambda r, e=e: r["embodiment"] == e
    for gname, gf in groups.items():
        sel = [r for r in rows if gf(r)]
        pos = [r for r in sel if r["ref_type"] == "edit_positive"]
        for shift in (3, 6, 12):
            add(f"{gname}|shift{shift}", pos, [r for r in sel if r["ref_type"] == "gripper_mistime"
                                                and abs(r["magnitude"]) == shift])
        for fam in sorted({r["family"] for r in pos}):
            add(f"{gname}|pos_family:{fam}|shift12", [r for r in pos if r["family"] == fam],
                [r for r in sel if r["ref_type"] == "gripper_mistime" and abs(r["magnitude"]) == 12])
    (OUT / f"report{sfx}.json").write_text(json.dumps({"crop": args.crop, "tables": tables}, indent=1))
    for k, v in tables.items():
        if "pos_family" not in k:
            print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})


def _m(v, f=np.mean):
    v = [x for x in v if x is not None]
    return round(float(f(v)), 3) if v else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "measure", "evaluate"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--crop", choices=["wide", "tight"], default="wide")
    args = ap.parse_args()
    globals()[f"cmd_{args.cmd}"](args)


if __name__ == "__main__":
    main()
