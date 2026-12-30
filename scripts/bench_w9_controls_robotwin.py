#!/usr/bin/env python
"""RoboTwin broad-tier control signals + robot-only renders (W9), in the W5 input contract
(outputs/bench/generations/_queue/INPUT_SCHEMA.md): files in sources/<sid>/, marker inputs_meta.json last.

    npz    -> controls/{depth.mp4, depth_m.npz, normal.mp4, seg.mp4} from the simulator GT that W4 already
              recorded with the source frames (_staging/robotwin_raw/<job>/w4_frames.npz: {cam}_depth =
              -Position.z metres, {cam}_seg actor ids, {cam}_K). CPU only, any env with numpy + imageio.
    robot  -> robot_only.mp4: kinematic replay of the W4 episode (robotwin_scene.replay: same seed + stored joint
              path) with every non-robot render body made invisible; robot pixels from the actor segmentation of
              that render, black elsewhere. RoboTwin env on a Vulkan GPU node. W9_NO_PLANNER=1 skips cuRobo
              (not needed for stored-path replay; its torch build lacks sm_120 kernels).

Frames are 1:1 with source.mp4 (same recorder, same T, same camera).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench import w9_inputs as W  # noqa: E402
from manyworlds.bench.models.media import write_video  # noqa: E402
from manyworlds.bench.paths import BENCH_OUT  # noqa: E402

CAM_KEY = {"head_camera": "head", "left_camera": "left", "right_camera": "right"}
ROBOT_RGB = (200, 200, 200)


def seg_palette(seg: np.ndarray, robot_ids: np.ndarray) -> np.ndarray:
    """Colour per actor id (fixed palette), all robot links one colour, id 0 black."""
    rng = np.random.default_rng(0)
    n = int(max(seg.max(), robot_ids.max() if len(robot_ids) else 0)) + 1
    pal = rng.integers(40, 255, size=(n, 3), dtype=np.uint8)
    pal[0] = 0
    pal[robot_ids[robot_ids < n]] = ROBOT_RGB
    return pal[np.clip(seg, 0, n - 1)]


def cmd_npz(src: dict, overwrite: bool = False) -> dict:
    sid = src["source_id"]
    sd = W.SOURCES / sid
    mp = sd / "inputs_meta.json"
    if not overwrite and mp.exists() and "depth" in json.loads(mp.read_text()).get("controls", {}):
        return {"skipped": True}
    t0 = time.time()
    cam = CAM_KEY[src["camera"]]
    z = np.load(src["extra"]["raw_frames"])
    depth = z[f"{cam}_depth"].astype(np.float32)
    seg = z[f"{cam}_seg"].astype(np.int32)
    K = np.asarray(z[f"{cam}_K"]).reshape(-1, 3, 3)[0]
    robot_ids = np.asarray(z["robot_ids"]).astype(np.int64)
    T = len(depth)
    if T != src["num_frames"] or depth.shape[1:] != (src["height"], src["width"]):
        raise RuntimeError(f"{sid}: npz {depth.shape} vs source {src['num_frames']}x{src['height']}x{src['width']}")
    invalid = ~np.isfinite(depth) | (depth <= 1e-4)
    far = float(np.percentile(depth[~invalid], 99.9)) if (~invalid).any() else 10.0
    depth = np.where(invalid, far, depth)
    fps = float(src["fps"])
    c = sd / "controls"
    write_video([np.repeat(d[..., None], 3, -1) for d in W.depth_vis(depth)], c / "depth.mp4", fps)
    write_video([W.normal_rgb(W.normals_from_depth(d, K[0, 0], K[1, 1], K[0, 2], K[1, 2])) for d in depth],
                c / "normal.mp4", fps)
    write_video([seg_palette(s, robot_ids) for s in seg], c / "seg.mp4", fps)
    W.save_depth_m(c / "depth_m.npz", depth)
    controls = {
        "depth": {"path": "controls/depth.mp4", "provenance": "sim_gt"},
        "seg": {"path": "controls/seg.mp4", "provenance": "sim_gt"},
        "depth_m": {"path": "controls/depth_m.npz", "provenance": "sim_gt"},
        "normal": {"path": "controls/normal.mp4", "provenance": "sim_gt_depth_normals"},
    }
    extra = {"controls_from": "W4 collection recorder w4_frames.npz (SAPIEN Position/Segmentation of the source frames)",
             "depth_vis": W.DEPTH_VIS, "normal_frame": W.NORMAL_FRAME + "; finite differences of GT depth with GT K",
             "seg": "SAPIEN actor-level ids, fixed palette (seed 0), all robot links rgb(200,200,200), id 0 black",
             "depth_invalid_fraction": float(invalid.mean()), "depth_range_m": [float(depth.min()), float(depth.max())],
             "controls_script": "scripts/bench_w9_controls_robotwin.py npz"}
    W.update_marker(sid, src, controls=controls, extra=extra)
    return {"frames": T, "invalid": float(invalid.mean()), "s": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ robot-only (RoboTwin env, GPU)
def _job(job_id: str) -> dict:
    plan = json.loads((REPO / "configs" / "bench" / "sources_robotwin.json").read_text())
    jobs = plan["jobs"] + plan.get("articulated_extension", {}).get("jobs", [])
    return next(j for j in jobs if j["job_id"] == job_id)


def _RobotScene(RS, env, rec, meta, job):
    """robotwin_scene.Scene without the task-object / arm bookkeeping (it rejects articulated-object tasks);
    only state write-back and rendering are needed here."""
    import sapien

    s = RS.Scene.__new__(RS.Scene)
    s.sapien, s.env, s.rec, s.meta, s.job = sapien, env, rec, meta, job
    fr = rec.frames
    s.T = len(fr)
    s.base = RS.States(
        [np.stack([f["robot_q"][i] for f in fr]) for i in range(len(rec.robot_entities))],
        np.stack([f["actor_pose"] for f in fr]), [np.stack([f["art_q"][i] for f in fr]) for i in range(len(rec.arts))],
        np.stack([f["art_root"] for f in fr]), np.stack([f["grip_cmd"] for f in fr]))
    s.robot_ids = rec.fr.robot_ids
    s.robot_root = [e.get_root_pose() for e in rec.robot_entities]
    return s


def _replay(RS, job: dict):
    """robotwin_scene.replay, except articulated-extension jobs build W4's PartNet-Mobility task
    (robotwin_art.make_task_class + env.w4_inst, as in sources.robotwin.run_job) so the part state matches."""
    if not job.get("art"):
        return RS.replay(job)
    import importlib

    from manyworlds.bench.sources import robotwin_art as ra

    raw = RS.rt.RAW / job["job_id"]
    meta = json.loads((raw / "w4_frames.json").read_text())
    if not meta.get("ok"):
        raise RuntimeError(f"W4 replay of {job['job_id']} was not successful")
    args = RS.job_args(job, raw)
    importlib.import_module("script.collect_data")
    ra.prepare_asset(job["art"]["model_id"])
    env = ra.make_task_class()()
    env.w4_inst = job["art"]
    args.update(need_plan=False, save_data=True, render_freq=0)
    env.setup_demo(now_ep_num=0, seed=int(meta["seed"]), **args)
    traj = env.load_tran_data(0)
    args["left_joint_path"], args["right_joint_path"] = traj["left_joint_path"], traj["right_joint_path"]
    env.set_path_lst(args)
    rec = RS.StateRecorder(env)
    env._take_picture = rec
    env.play_once()
    meta["replay_success"] = bool(env.check_success())
    return env, rec, meta


def render_robot_only(job_id: str, srcs: list[dict]) -> list[str]:
    """One replay per W4 job; renders the robot-only video of each listed source (camera) of that job."""
    import sapien

    from manyworlds.bench.reference import robotwin_scene as RS
    from manyworlds.bench.sources import robotwin as rt

    job = _job(job_id)
    os.chdir(rt.ROBOTWIN_ROOT)
    sys.path.insert(0, str(rt.ROBOTWIN_ROOT))
    if os.environ.get("W9_NO_PLANNER") == "1":
        _orig = RS.job_args
        RS.job_args = lambda j, p: {**_orig(j, p), "load_planner": False}
    t0 = time.time()
    env, rec, meta = _replay(RS, job)
    scene = _RobotScene(RS, env, rec, meta, job)
    robot_ids = [int(i) for i in scene.robot_ids.tolist()]
    hidden = []
    for e in env.scene.get_entities():
        if int(e.per_scene_id) in robot_ids:
            continue
        rb = e.find_component_by_type(sapien.render.RenderBodyComponent)
        if rb is not None:
            hidden.append((rb, rb.visibility))
            rb.visibility = 0.0
    done = []
    try:
        for src in srcs:
            cam = CAM_KEY[src["camera"]]
            sd = W.SOURCES / src["source_id"]
            frames, frac = [], []
            for t in range(scene.T):
                scene.set_state(scene.base, t)
                fr = scene.render([cam], seg=True)[cam]
                m = np.isin(fr["seg"], robot_ids)
                frac.append(float(m.mean()))
                frames.append(np.where(m[..., None], fr["rgb"], 0).astype(np.uint8))
            if len(frames) != src["num_frames"] or frames[0].shape[:2] != (src["height"], src["width"]):
                raise RuntimeError(f"{src['source_id']}: replay {len(frames)}x{frames[0].shape} != source")
            W.write_mp4_ffmpeg(frames, sd / "robot_only.mp4", float(src["fps"]))
            W.update_marker(src["source_id"], src,
                            robot_only={"path": "robot_only.mp4", "provenance": "sim_kinematic_replay"},
                            extra={"robot_only_from": "SAPIEN kinematic replay of the W4 episode (seed + stored joint "
                                                      "path, robotwin_scene.replay); non-robot render bodies invisible; "
                                                      "robot pixels by actor segmentation; black background",
                                   "robot_only_mask_fraction_mean": float(np.mean(frac)),
                                   "robot_only_replay_success": bool(meta.get("replay_success")),
                                   "robot_only_script": "scripts/bench_w9_controls_robotwin.py robot"})
            done.append(src["source_id"])
    finally:
        for rb, vis in hidden:
            rb.visibility = vis
        scene.close()
    return done


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("npz", "robot"))
    ap.add_argument("--assignments", default=str(BENCH_OUT / "assignments_all.jsonl"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--ids", default="", help="comma list of source ids")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--list-jobs", action="store_true", help="robot: print '<job_id> <sid,...>' still to render")
    args = ap.parse_args()
    i, n = (int(x) for x in args.shard.split("/"))
    ids = W.source_ids(Path(args.assignments), {"robotwin"})
    if args.ids:
        keep = set(args.ids.split(","))
        ids = [s for s in ids if s in keep]
    srcs = [W.load_source(s) for s in ids]
    if args.cmd == "npz":
        for k, s in enumerate(srcs):
            if k % n != i:
                continue
            try:
                print(json.dumps({"ok": s["source_id"], **cmd_npz(s, args.overwrite)}), flush=True)
            except Exception as exc:  # noqa: BLE001
                print(json.dumps({"failed": s["source_id"], "error": f"{type(exc).__name__}: {exc}"[:500]}), flush=True)
        return 0
    by_job: dict[str, list[dict]] = {}
    for s in srcs:
        by_job.setdefault(Path(s["extra"]["raw_frames"]).parent.name, []).append(s)
    for k, (job_id, ss) in enumerate(sorted(by_job.items())):
        if k % n != i:
            continue
        todo = [s for s in ss if args.overwrite or not (W.SOURCES / s["source_id"] / "robot_only.mp4").exists()]
        if not todo:
            continue
        if args.list_jobs:
            print(job_id, ",".join(s["source_id"] for s in todo))
            continue
        t0 = time.time()
        try:
            done = render_robot_only(job_id, todo)
            print(json.dumps({"ok": job_id, "sources": done, "s": round(time.time() - t0, 1)}), flush=True)
        except BaseException as exc:  # noqa: BLE001  (RoboTwin JobTimeout is a BaseException)
            if isinstance(exc, KeyboardInterrupt):
                raise
            print(json.dumps({"failed": job_id, "error": f"{type(exc).__name__}: {exc}"[:500],
                              "trace": traceback.format_exc()[-1200:]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
