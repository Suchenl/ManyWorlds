#!/usr/bin/env python
"""Cross-view consistency for the camera-transfer canary (anchor vs no_anchor).

For every target-view run the frozen VLM compares the canonical anchor video
(Image A) with the generated target-view video (Image B) at the same time
steps and scores scene / object identity and temporal synchronization. The
judge is not told which condition produced B.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from score_action_preserving_runs import read_frames
from manyworlds.engine.vlm_judge import JudgeConfig, _data_url, strip

import re
import urllib.request

RUBRIC = """Image A is a strip of frames (left to right = time) from one camera of a robot kitchen scene.
Image B is a strip of frames at the SAME time steps from a different camera that should show the SAME
scene at the same moments. Viewpoints are expected to differ.
Answer strictly in JSON with keys:
"scene_consistency": integer 0-10 (same room style, walls, cabinets, counters, materials, lighting),
"object_consistency": integer 0-10 (the same task objects/fixtures, same colors and identity),
"temporal_sync": integer 0-10 (robot arm progress in B matches A at each time step),
"notes": one short sentence."""


def ask(a_img, b_img, cfg: JudgeConfig) -> dict:
    body = {"model": cfg.model, "temperature": 0.0, "max_tokens": 300, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Image A:"}, {"type": "image_url", "image_url": {"url": _data_url(a_img)}},
        {"type": "text", "text": "Image B:"}, {"type": "image_url", "image_url": {"url": _data_url(b_img)}},
        {"type": "text", "text": RUBRIC}]}]}
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(cfg.base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with op.open(req, timeout=cfg.timeout) as r:
        text = json.loads(r.read().decode())["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", text, re.S)
    return {"raw": text, "parsed": json.loads(m.group(0)) if m else {}}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--exp-dir", required=True)
    p.add_argument("--vlm-url", required=True)
    a = p.parse_args()
    exp = Path(a.exp_dir)
    spec = {s["source_action_id"]: s for s in json.loads((exp / "spec.json").read_text())}
    cfg = JudgeConfig(base_url=a.vlm_url)
    rows = []
    for run in sorted((exp / "runs").glob("h3/*/*/seed_*")):
        if not (run / "generated.mp4").exists():
            continue
        job = json.loads((run / "job.json").read_text())
        sid = job["case_id"].split("__")[0]
        anchor = spec[sid]["anchor_video"]
        n = 124
        idx = [0, 41, 82, 123]
        A = read_frames(Path(anchor), n, (256, 256))
        B = read_frames(run / "generated.mp4", n, (256, 256))
        out = ask(strip([A[i] for i in idx]), strip([B[i] for i in idx]), cfg)
        rec = {"run": str(run), "source": sid, "camera": job["case_id"].split("__")[-1], "condition": job["route"],
               "seed": job["seed"], **{k: out["parsed"].get(k) for k in ("scene_consistency", "object_consistency", "temporal_sync")},
               "judge_raw": out["raw"]}
        (run / "cross_view_consistency.json").write_text(json.dumps(rec, indent=2) + "\n")
        rows.append(rec)
        print(json.dumps({k: rec[k] for k in ("source", "camera", "condition", "seed", "scene_consistency", "object_consistency", "temporal_sync")}), flush=True)
    (exp / "analysis").mkdir(exist_ok=True)
    (exp / "analysis" / "cross_view_consistency.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
