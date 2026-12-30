#!/usr/bin/env python
"""Todo 03 camera-transfer / multi-view canary on RoboCasa (deferred-scope exploration).

For each source, one accepted canonical-view generation is the anchor. For every
target camera:
  anchor     Video 1 = target-camera FK Visual Action, Video 2 = the SAME anchor video
  no_anchor  Video 1 = target-camera FK Visual Action only
Target views are never chained from other generated views. Run dirs follow the
paired-runner layout so score_action_preserving_runs.py scores target-view robot
fidelity against that camera's ground-truth mask.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py

from manyworlds.experiments.pool import EndpointPool, discover_endpoints

PROMPT = """subject_definitions:
- <Video 1> is the kinematics-rendered robot motion seen from the TARGET camera. It is authoritative for the camera viewpoint, robot projection, articulation, trajectory and timing.
{anchor_line}- The robot is performing this task in a kitchen: {task}.
- The requested visual variation is: {target}

summary:
The same robot performs "{task}" filmed from the target camera of <Video 1>{anchor_summary}.

retention_analysis:
Keep the camera exactly as in <Video 1>; do not copy the viewpoint of any other reference. Keep the robot geometry, arm and gripper trajectory and timing from <Video 1>. No extra robot, arm or gripper.

detailed_description:
{target}{anchor_detail}

overall_soundscape:
None.

non_diegetic_music:
None.
"""
ANCHOR_LINE = "- <Video 2> is the same moment of the same scene recorded by a different camera. Use it only for scene, object and material appearance; never copy its viewpoint.\n"


def prompt(task: str, target: str, anchored: bool) -> str:
    return PROMPT.format(
        task=task, target=target,
        anchor_line=ANCHOR_LINE if anchored else "",
        anchor_summary=", in the same scene and with the same objects as <Video 2>" if anchored else "",
        anchor_detail=" Scene layout, fixtures, objects and materials must match <Video 2> as seen from the target viewpoint." if anchored else "",
    )


def camera_record(hdf5: str, demo: str, camera: str, h: int, w: int) -> dict:
    with h5py.File(hdf5, "r") as f:
        cfg = json.loads(f["data"][demo].attrs["ep_meta"])["cam_configs"].get(camera, {})
    fovy = float((cfg.get("camera_attribs") or {}).get("fovy", 60))
    fy = 0.5 * h / math.tan(math.radians(fovy) / 2)
    return {
        "camera": camera,
        "K": [[fy, 0, w / 2], [0, fy, h / 2], [0, 0, 1]],
        "fovy_deg": fovy,
        "parent_body": cfg.get("parent_body"),
        "pos_in_parent": cfg.get("pos"),
        "quat_wxyz_in_parent": cfg.get("quat"),
        "note": "pose relative to the moving mount body; world pose follows the recorded base/arm state per step",
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--spec", required=True, help="JSON list of {source_action_id, anchor_video, target_prompt, target_id, views:{camera: ledger_row}}")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--endpoints", required=True)
    p.add_argument("--seed", type=int, action="append", default=[])
    p.add_argument("--size", type=int, default=480)
    p.add_argument("--frames", type=int, default=124)
    p.add_argument("--steps", type=int, default=40)
    args = p.parse_args()
    seeds = args.seed or [7, 42, 123]
    spec = json.loads(Path(args.spec).read_text())
    out = Path(args.out_dir)
    pool = EndpointPool(discover_endpoints(args.endpoints))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    jobs, cameras = [], {}
    for item in spec:
        for cam, row in item["views"].items():
            meta = row["metadata"]
            cameras.setdefault(item["source_action_id"], {})[cam] = camera_record(
                meta["hdf5"], meta["demo"], cam, args.size, args.size)
            for cond in ("anchor", "no_anchor"):
                for seed in seeds:
                    case = f"{item['source_action_id']}__{item['target_id']}__{cam}"
                    run = out / "runs" / "h3" / case / cond / f"seed_{seed:06d}"
                    jobs.append((item, cam, row, cond, seed, case, run))
    (out / "cameras.json").write_text(json.dumps(cameras, indent=2) + "\n")

    def run_one(j):
        item, cam, row, cond, seed, case, run = j
        run.mkdir(parents=True, exist_ok=True)
        if (run / "generated.mp4").exists() and (run / "generated.json").exists():
            return
        text = prompt(row["metadata"]["lang"], item["target_prompt"], cond == "anchor")
        (run / "prompt.txt").write_text(text)
        job = {
            "experiment_id": "camera_multiview_canary_v1", "backbone": "h3", "case_id": case,
            "source_action_id": row["source_action_id"], "target_id": item["target_id"],
            "target_family": "scene_background", "route": cond, "seed": seed,
            "target_prompt": item["target_prompt"], "source_video": row["source_video"],
            "visual_action": row["visual_action"], "anchor_video": item["anchor_video"] if cond == "anchor" else None,
            "reference_order": ["<Video 1> target Visual Action"] + (["<Video 2> canonical anchor"] if cond == "anchor" else []),
            "case_metadata": row["metadata"],
        }
        (run / "job.json").write_text(json.dumps(job, indent=2) + "\n")
        body = {
            "robot_rgb_dir": str(Path(row["visual_action"]).resolve()), "out": str((run / "generated.mp4").resolve()),
            "prompt": text, "picture_refs": [],
            "video_refs": [str(Path(item["anchor_video"]).resolve())] if cond == "anchor" else [],
            "height": args.size, "width": args.size, "num_frames": args.frames, "steps": args.steps, "seed": seed,
        }
        url = pool.acquire()
        t0 = time.time()
        try:
            req = urllib.request.Request(url + "/v1/ref2va", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with opener.open(req, timeout=7200) as r:
                summary = json.loads(r.read().decode())
            res = {"status": "success", **job, "provider": summary, "elapsed_sec": round(time.time() - t0, 1)}
        except Exception as exc:
            res = {"status": "failed", **job, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            pool.release(url)
        (run / "result.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps({"case": case, "cond": cond, "seed": seed, "status": res["status"]}), flush=True)

    with ThreadPoolExecutor(len(pool.urls)) as ex:
        list(ex.map(run_one, jobs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
