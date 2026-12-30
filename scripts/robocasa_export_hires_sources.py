#!/usr/bin/env python
"""High-resolution input ablation: native 480 px sources for the core RoboCasa set.

For every row of an existing source ledger, the same trajectory indices are
re-rendered natively at HxW instead of upsampling the stored 128 px frames:
  source_video   full-scene simulator replay of the recorded states (episode camera)
  visual_action  robot-only FK render (same camera)
GT robot masks and all other metadata are reused, so scores pair 1:1 with the
low-resolution core runs. Needs the anchordream-robocasa env (matching simulator).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
import robosuite

from robocasa_replay_render_probe import apply_ep_meta_cameras, remap_asset_paths, reset_to
from manyworlds.rendering.robocasa_replay import RobotOnlyRenderer, ensure_headless_gl


def write_mp4(frames, path: Path, fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(str(path), fps=fps, quality=9, macro_block_size=1)
    for f in frames:
        w.append_data(np.asarray(f))
    w.close()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--sources", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--size", type=int, default=480)
    p.add_argument("--fps", type=int, default=24)
    args = p.parse_args()
    ensure_headless_gl()
    out = Path(args.out_dir)
    rows = [json.loads(x) for x in Path(args.sources).read_text().splitlines() if x.strip()]
    new_rows = []
    for row in rows:
        m = row["metadata"]
        cam, idx, s = m["camera"], m["frame_indices"], args.size
        with h5py.File(m["hdf5"], "r") as f:
            env_meta = json.loads(f["data"].attrs["env_args"])
            ep = f["data"][m["demo"]]
            states = ep["states"][()]
            raw_model = ep.attrs["model_file"]
            model_xml = remap_asset_paths(raw_model)
            ep_meta = remap_asset_paths(ep.attrs["ep_meta"])
            raw_meta = json.loads(ep.attrs["ep_meta"])
        kw = dict(env_meta["env_kwargs"], env_name=env_meta["env_name"], has_renderer=False,
                  renderer="mjviewer", has_offscreen_renderer=True, use_camera_obs=False)
        env = robosuite.make(**kw)
        reset_to(env, {"states": states[0], "model": model_xml, "ep_meta": ep_meta})
        apply_ep_meta_cameras(env.sim, ep_meta)
        full = []
        for i in idx:
            env.sim.set_state_from_flattened(states[i])
            env.sim.forward()
            # robosuite renders in OpenGL (bottom-up) orientation; stored obs are top-down.
            full.append(env.sim.render(camera_name=cam, height=s, width=s)[::-1])
        env.close()
        robot = RobotOnlyRenderer(raw_model, cam_configs=raw_meta.get("cam_configs"), camera=cam, height=s, width=s)
        va = [robot.render(states[i])[0] for i in idx]
        robot.close()
        sid = row["source_action_id"]
        src_path, va_path = out / "source" / f"{sid}.mp4", out / "visual_action" / f"{sid}.mp4"
        write_mp4(full, src_path, args.fps)
        write_mp4(va, va_path, args.fps)
        new_rows.append({**row, "source_video": str(src_path.resolve()), "visual_action": str(va_path.resolve()),
                         "metadata": {**m, "export_resolution": [s, s], "source_render": "native simulator replay",
                                      "lowres_source_action_ledger_row": row["source_video"]}})
        print(json.dumps({"exported": sid}), flush=True)
    (out / "sources.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
