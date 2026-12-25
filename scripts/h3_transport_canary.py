#!/usr/bin/env python
"""H3 multi-reference transport canary (Todo 00 section 4).

Exercises the Ref2VA reference layouts at minimum practical size. This checks
transport (token indexing / reference ordering / output written), not quality.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from manyworlds.experiments.pool import EndpointPool, discover_endpoints

PROMPT = (
    "subject_definitions:\n- <Video 1> is the robot motion reference.\n"
    "summary:\nA robot arm moves over a tabletop.\n"
    "retention_analysis:\nKeep the robot and camera from <Video 1>.\n"
    "detailed_description:\nA robot arm moves over a simple wooden tabletop.\n"
    "overall_soundscape:\nNone.\nnon_diegetic_music:\nNone.\n"
)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--endpoints", required=True)
    p.add_argument("--video1", required=True, help="Visual Action frame dir or video")
    p.add_argument("--picture1", required=True)
    p.add_argument("--video2", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--frames", type=int, default=33)
    p.add_argument("--steps", type=int, default=8)
    args = p.parse_args()

    cases = {
        "v1_only": ([], []),
        "p1_v1": ([args.picture1], []),
        "v1_v2": ([], [args.video2]),
        "p1_v1_v2": ([args.picture1], [args.video2]),
    }
    out = Path(args.out_dir)
    (out / "run_meta").mkdir(parents=True, exist_ok=True)
    pool = EndpointPool(discover_endpoints(args.endpoints))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def run(name: str) -> dict:
        pics, vids = cases[name]
        body = {
            "robot_rgb_dir": str(Path(args.video1).resolve()),
            "out": str((out / "media" / f"{name}.mp4").resolve()),
            "prompt": PROMPT,
            "picture_refs": [str(Path(x).resolve()) for x in pics],
            "video_refs": [str(Path(x).resolve()) for x in vids],
            "height": args.height,
            "width": args.width,
            "num_frames": args.frames,
            "steps": args.steps,
            "seed": 42,
        }
        (out / "media").mkdir(exist_ok=True)
        url = pool.acquire()
        t0 = time.time()
        try:
            req = urllib.request.Request(
                url + "/v1/ref2va", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
            )
            with opener.open(req, timeout=3600) as r:
                summary = json.loads(r.read().decode())
            status = "pass" if Path(body["out"]).exists() else "no_output"
            err = None
        except Exception as exc:
            summary, status, err = None, "fail", f"{type(exc).__name__}: {exc}"
            if hasattr(exc, "read"):
                err += " " + exc.read().decode(errors="replace")[-2000:]
        finally:
            pool.release(url)
        meta = {
            "case": name,
            "status": status,
            "error": err,
            "endpoint": url,
            "elapsed_sec": round(time.time() - t0, 1),
            "reference_order_requested": ["<Video 1>"]
            + [f"<Picture {i + 1}>" for i in range(len(pics))]
            + [f"<Video {i + 2}>" for i in range(len(vids))],
            "request": body,
            "server_summary": summary,
        }
        (out / "run_meta" / f"{name}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps({"case": name, "status": status, "error": (err or "")[:300]}), flush=True)
        return meta

    with ThreadPoolExecutor(len(pool.urls)) as ex:
        results = list(ex.map(run, cases))
    summary = {r["case"]: r["status"] for r in results}
    (out / "transport_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if all(v == "pass" for v in summary.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
