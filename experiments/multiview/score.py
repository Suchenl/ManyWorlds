#!/usr/bin/env python
"""Score finished multi-view runs (remote GPU for DINOv3; optional Qwen3.8-27B vLLM judge).

  python experiments/multiview/score.py --runs outputs/multiview/runs_turbo [--vlm-url http://<ip>:18300/v1]
Writes <run>/scores.json and outputs/multiview/cache/floor_<episode>.json (source-clip floor).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.metrics.vlm_judge import FIDELITY_PREFIX, VLMJudge, encode_jpeg  # noqa: E402
from manyworlds.bench.metrics.transformation import p_yes_from_top_logprobs, sample_indices  # noqa: E402
from manyworlds.bench.paths import resolve  # noqa: E402
from manyworlds.multiview import metrics as M  # noqa: E402
from manyworlds.multiview import prompts as P  # noqa: E402
from manyworlds.multiview.data import DATA, MV_OUT, load_meta, load_view  # noqa: E402

CACHE = MV_OUT / "cache"
PAIR_Q = ("The first {n} images are frames from camera A and the next {n} images are frames at the same moments from "
          "camera B, filming one robot scene from different viewpoints. Viewpoints are expected to differ. Do both "
          "cameras show the same physical scene: the same table or counter material and color, the same background "
          "and walls, and the same lighting color?")


def read_video(path: Path) -> np.ndarray:
    import imageio.v2 as imageio

    r = imageio.get_reader(str(path))
    try:
        return np.stack([f for f in r])
    finally:
        r.close()


def pair_p_yes(judge: VLMJudge, a: np.ndarray, b: np.ndarray, n: int = 4) -> float | None:
    ia, ib = a[sample_indices(len(a), n)], b[sample_indices(len(b), n)]
    content = [{"type": "image_url", "image_url": {"url": encode_jpeg(f, max_side=480)}} for f in list(ia) + list(ib)]
    content.append({"type": "text", "text": PAIR_Q.format(n=n) + " Answer with a single word: Yes or No."})
    body = {"model": judge.model, "messages": [{"role": "user", "content": content}], "temperature": 0.0,
            "max_tokens": 1, "logprobs": True, "top_logprobs": 20, "chat_template_kwargs": {"enable_thinking": False}}
    r = judge.session.post(f"{judge.base_url}/chat/completions", json=body, timeout=judge.timeout)
    r.raise_for_status()
    first = r.json()["choices"][0]["logprobs"]["content"][0]
    tops = {t["token"]: t["logprob"] for t in first.get("top_logprobs", [])}
    tops.setdefault(first["token"], first["logprob"])
    return p_yes_from_top_logprobs(tops)


CLEAN_Q = ("Does this video look like clean, natural camera footage, without visible seams, pasted patches, "
           "misaligned regions, smears, or blending artifacts?")


def vlm_block(judge, meta, edit, clips) -> dict:
    q = FIDELITY_PREFIX + P.fidelity_question(edit, meta["domain"])
    out = {"fid": {v: judge.p_yes(c, q) for v, c in clips.items()},
           "clean": {v: judge.p_yes(c, FIDELITY_PREFIX + CLEAN_Q) for v, c in clips.items()}, "pair": {}}
    for a, b in itertools.combinations(list(clips), 2):
        out["pair"][f"{a}|{b}"] = pair_p_yes(judge, clips[a], clips[b])
    return out


def read_json(path: Path) -> dict:
    """Empty / truncated files (e.g. a scorer killed mid-write) count as missing."""
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def write_json(path: Path, obj: dict) -> None:
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def _bad(x) -> bool:
    return x is None or not np.isfinite(x)


FREE_CACHE: dict = {}
VIEWS: dict = {}


def free_masks(ep: Path, meta: dict, views: dict) -> dict:
    if ep.name not in FREE_CACHE:
        a = meta["anchor_view"]
        FREE_CACHE[ep.name] = {v: M.known_pixels(views[v], views[a], meta["num_frames"]) for v in views if v != a}
    return FREE_CACHE[ep.name]


def floor(ep: Path, views: dict, dino, judge, edits) -> dict:
    path = CACHE / f"floor_{ep.name}.json"
    fl = read_json(path)
    meta = load_meta(ep)
    clips = {v: views[v]["rgb"] for v in views}
    if "pair_free" not in fl or (dino is not None and not fl.get("dino_ok")):
        fl["pair"] = M.pair_stats(views, clips, dino)
        fl["pair_free"] = M.pair_stats(views, clips, dino, free=free_masks(ep, meta, views))
        fl["dino_ok"] = dino is not None
    if judge is not None:
        for e in edits:
            if f"vlm_{e}" not in fl:
                fl[f"vlm_{e}"] = vlm_block(judge, meta, e, clips)
    write_json(path, fl)
    return fl


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--vlm-url", default=None)
    p.add_argument("--no-dino", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--filter", default="")
    p.add_argument("--shard", default="0/1", help="k/n: score every n-th run starting at k")
    a = p.parse_args()
    dino = None if a.no_dino else M.Dino(str(resolve("metrics", "dinov3_vitl16")))
    judge = VLMJudge(base_url=a.vlm_url) if a.vlm_url else None
    runs = sorted(Path(a.runs).glob("*/*/done.json"), key=lambda p: (p.parent.name, p.parent.parent.name))
    k, n = (int(x) for x in a.shard.split("/"))
    runs = [r for i, r in enumerate(runs) if i % n == k]
    for done in runs:
        rd = done.parent
        if a.filter and a.filter not in str(rd):
            continue
        out = rd / "scores.json"
        old = read_json(out)
        geo_ok = bool(old) and "pair_free" in old and (dino is None or bool(old.get("dino_ok")))
        if old and not a.force and geo_ok and (judge is None or "vlm" in old):
            continue
        info = json.loads(done.read_text())
        ep = DATA / info["episode"]
        meta = load_meta(ep)
        if ep.name not in VIEWS:
            VIEWS[ep.name] = {v: load_view(ep, v) for v in meta["views"]}
        views = VIEWS[ep.name]
        H, W = meta["height"], meta["width"]
        clips = {}
        for v in meta["views"]:
            c = read_video(rd / f"{v}.mp4")[:meta["num_frames"]]
            if c.shape[1:3] != (H, W):
                import cv2
                c = np.stack([cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) for f in c])
            clips[v] = c
        fl = floor(ep, views, dino, judge, [info["edit"]])
        sc = old if (old and not a.force) else {}
        if "pair" not in sc or not geo_ok:
            sc["pair"] = M.pair_stats(views, clips, dino)
            sc["pair_free"] = M.pair_stats(views, clips, dino, free=free_masks(ep, meta, views))
            sc["floor"] = {k: fl["pair"][k] for k in ("dE", "dino")}
            sc["floor_free"] = {k: fl["pair_free"][k] for k in ("dE", "dino")}
            sc["per_view"] = {v: M.per_view(views[v], clips[v]) for v in meta["views"]}
            sc["dino_ok"] = dino is not None
        if judge is not None and "vlm" not in sc:
            sc["vlm"] = vlm_block(judge, meta, info["edit"], clips)
            sc["vlm_floor"] = fl.get(f"vlm_{info['edit']}")
        sc.update(episode=info["episode"], edit=info["edit"], method=rd.parent.name, domain=meta["domain"],
                  anchor=meta["anchor_view"], gpu_seconds=info.get("gpu_seconds"))
        write_json(out, sc)
        print("SCORED", rd.parent.name, rd.name, round(sc["pair"]["dE"] or -1, 2), round(sc["floor"]["dE"] or -1, 2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
