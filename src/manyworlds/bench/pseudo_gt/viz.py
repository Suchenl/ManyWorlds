"""Overlay contact sheets for the manual spot-check -> outputs/bench/pseudo_gt/_viz/<domain>__<id>.jpg.

Red = robot mask, green = object mask, yellow dots = calibrated keypoints, cyan dots = pseudo keypoints
(hollow = not visible), white boxes = LocateAnything prompt boxes on the prompt frame. The caption lists
frame index, contact (C) / at-rest (R) state and the source's quality flag.
"""

from __future__ import annotations

import json

import numpy as np

from .common import OUT, load_gt, original_source, out_dir, read_video

N_TILES = 6
TILE_W = 400


def _tint(img, m, color, a=0.45):
    img[m] = (img[m] * (1 - a) + np.asarray(color) * a).astype(np.uint8)


def sheet(sid: str) -> np.ndarray:
    import cv2

    s = original_source(sid)
    info = json.loads((out_dir(sid) / "pseudo_gt.json").read_text())
    frames = read_video(s["video_path"])
    t_, h, w = frames.shape[:3]
    orig = load_gt(s["gt_path"], w)
    ps = load_gt(out_dir(sid) / "pseudo.npz", w)
    idx = np.unique(np.linspace(0, t_ - 1, N_TILES).round().astype(int))
    pf = info.get("robot_prompt", {}).get("frame")
    tiles = []
    for t in idx:
        img = frames[t].copy()
        if "robot_mask" in ps:
            _tint(img, ps["robot_mask"][t], (255, 0, 0))
        if "object_mask" in ps:
            _tint(img, ps["object_mask"][t], (0, 255, 0))
        img = np.ascontiguousarray(img)
        for src, col in ((orig, (255, 255, 0)), (ps, (0, 255, 255))):
            if "keypoints" in src:
                for p, v in zip(src["keypoints"][t], src["keypoint_visible"][t]):
                    if np.isfinite(p).all():
                        cv2.circle(img, (int(p[0]), int(p[1])), 3, col, -1 if v else 1)
        if pf is not None and abs(int(t) - int(pf)) <= (t_ // (2 * N_TILES)):
            for b in info["robot_prompt"]["boxes"]:
                cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 255, 255), 1)
        c = "C" if "contact" in ps and ps["contact"][t] else "-"
        r = "R" if "object_at_rest" in ps and ps["object_at_rest"][t] else "-"
        scale = TILE_W / w
        img = cv2.resize(img, (TILE_W, int(round(h * scale))))
        cv2.putText(img, f"t={t} {c}{r}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        tiles.append(img)
    row = np.concatenate(tiles, axis=1)
    cap = np.zeros((44, row.shape[1], 3), np.uint8)
    o = info.get("object", {})
    txt1 = f"{sid} [{info['quality']}] robot={info['robot']['ok']}({info.get('robot_seg_mode')}) " \
           f"kp={info['keypoints'].get('ok')} obj={o.get('ok')}:{info.get('object_name')}"
    txt2 = "; ".join(info["robot"]["why"] + o.get("why", []) + info["keypoints"].get("why", []))[:200]
    cv2.putText(cap, txt1, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(cap, txt2, (5, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return np.concatenate([cap, row], axis=0)


def run(sids: list[str]) -> None:
    import cv2

    d = OUT / "_viz"
    d.mkdir(parents=True, exist_ok=True)
    for sid in sids:
        if not (out_dir(sid) / "pseudo_gt.json").exists():
            print(f"[viz] {sid} not built", flush=True)
            continue
        s = original_source(sid)
        img = sheet(sid)
        p = d / f"{s['domain']}__{sid}.jpg"
        cv2.imwrite(str(p), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"[viz] {p}", flush=True)
