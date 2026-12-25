"""Stage 1 (LocateAnything env): robot / gripper / object boxes on a few frames per source -> locate.json."""

from __future__ import annotations

import time
import traceback

import numpy as np

from .common import MODEL_VERSIONS, load_source, object_name, out_dir, read_video, write_json

ROBOT_PHRASES = ("robot arm", "robot gripper")
N_FRAMES = 3
MIN_LONG_SIDE = 640


def frame_indices(t_: int, n: int = N_FRAMES) -> list[int]:
    return sorted({int(round(i * (t_ - 1) / max(1, n))) for i in range(n)})


def run(sids: list[str], overwrite: bool = False) -> None:
    from PIL import Image

    from .locate import LocateAnything

    loc = LocateAnything()
    for sid in sids:
        dst = out_dir(sid) / "locate.json"
        if dst.exists() and not overwrite:
            continue
        t0 = time.time()
        try:
            s = load_source(sid)
            frames = read_video(s["video_path"])
            h, w = frames.shape[1:3]
            scale = max(1.0, MIN_LONG_SIDE / max(h, w))
            obj = object_name(s)
            rec = {"source_id": sid, "object_name": obj, "height": h, "width": w, "upscale": scale,
                   "model": MODEL_VERSIONS["locator"], "frames": {}}
            phrases = list(ROBOT_PHRASES) + ([obj] if obj else [])
            for fi in frame_indices(len(frames)):
                img = Image.fromarray(frames[fi])
                if scale > 1:
                    img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.BICUBIC)
                per = {}
                for ph in phrases:
                    boxes, raw = loc.ground(img, ph, multi=True, seed=fi)
                    per[ph] = {"boxes": [[v / scale for v in b] for b in boxes], "raw": raw[:400]}
                rec["frames"][str(fi)] = per
            rec["seconds"] = round(time.time() - t0, 2)
            write_json(rec, dst)
            print(f"[locate] {sid} {rec['seconds']}s", flush=True)
        except Exception as e:  # keep going; the build stage flags sources without locate.json
            write_json({"source_id": sid, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-2000:]},
                       out_dir(sid) / "locate_error.json")
            print(f"[locate] {sid} FAILED {e}", flush=True)


def robot_boxes(rec: dict, fi: int) -> list:
    return [tuple(b) for b in rec["frames"][str(fi)]["robot arm"]["boxes"]]


def gripper_boxes(rec: dict, fi: int) -> list:
    return [tuple(b) for b in rec["frames"][str(fi)]["robot gripper"]["boxes"]]


def object_boxes(rec: dict, fi: int) -> list:
    obj = rec.get("object_name")
    if not obj:
        return []
    return [tuple(b) for b in rec["frames"][str(fi)].get(obj, {}).get("boxes", [])]


def available_frames(rec: dict) -> list[int]:
    return sorted(int(k) for k in rec.get("frames", {}))


def as_array(boxes) -> np.ndarray:
    return np.asarray(boxes, np.float32).reshape(-1, 4)
