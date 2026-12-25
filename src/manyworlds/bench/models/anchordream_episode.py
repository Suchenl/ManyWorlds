"""Export a W4 RoboCasa365 episode into the HDF5 layout AnchorDream's official loader reads.

AnchorDream (examples/traj_video2world_robocasa.parse_data_from_robocasa) needs, per demo:
  obs/<cam>_image                 (T,128,128,3) uint8, rows top-down
  obs/<cam>_segmentation_class    (T,128,128,1) int32, rows bottom-up (the loader flips them);
                                  robot pixels = the top class ids (loader keeps >= max-2)
  obs/robot0_base_to_eef_pos|quat, obs/robot0_gripper_qpos, attrs ep_meta (with "lang")
for cams robot0_agentview_left/right and robot0_eye_in_hand. We replay the recorded
states of the W4 source (robocasa env, EGL, remote), so AnchorDream runs on exactly
the trajectories every other model receives. One file per episode (all cameras):
  generations/_shared/anchordream_episodes/<task>-ep<idx>.hdf5, group data/demo_0.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from manyworlds.bench.schema import SourceRecord

CAMS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
SIZE = 128
ROBOT_CLASS = 100


def episode_key(source_id: str) -> str:
    return source_id.rsplit("-", 1)[0]


def main() -> int:
    import h5py
    import mujoco
    import robocasa  # noqa: F401
    import robosuite

    from manyworlds.bench.paths import BENCH_OUT
    from manyworlds.bench.sources.robocasa import ROBOT_PREFIXES, _apply_cam_configs, _body_roots, _reset_to

    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="dir with source.json (any camera of the episode)")
    p.add_argument("--out-dir", default=str(BENCH_OUT / "generations" / "_shared" / "anchordream_episodes"))
    p.add_argument("--max-frames", type=int, default=None)
    args = p.parse_args()

    src = SourceRecord(**json.loads((Path(args.source) / "source.json").read_text()))
    ep_dir = Path(src.extra["states_file"]).parent
    states = np.load(ep_dir / "states.npz")["states"]
    T = min(len(states), args.max_frames or len(states), src.num_frames)
    model_xml = gzip.open(ep_dir / "model.xml.gz").read().decode()
    ep_meta = json.loads((ep_dir / "ep_meta.json").read_text())
    env_meta = json.loads((ep_dir / "dataset_meta.json").read_text())["env_args"]
    env = robosuite.make(**dict(env_meta["env_kwargs"], env_name=env_meta["env_name"], has_renderer=False,
                                renderer="mjviewer", has_offscreen_renderer=True, use_camera_obs=False))
    _reset_to(env, model_xml, ep_meta, states[0])
    _apply_cam_configs(env.sim, ep_meta.get("cam_configs", {}))
    sim = env.sim
    m = sim.model._model
    geom_is_robot = np.array([n.startswith(ROBOT_PREFIXES) for n in _body_roots(m)])[m.geom_bodyid]
    GEOM = int(mujoco.mjtObj.mjOBJ_GEOM)

    img = {c: [] for c in CAMS}
    seg = {c: [] for c in CAMS}
    prop = {k: [] for k in ("robot0_base_to_eef_pos", "robot0_base_to_eef_quat", "robot0_gripper_qpos")}
    for t in range(T):
        sim.set_state_from_flattened(states[t])
        sim.forward()
        obs = env._get_observations(force_update=True)
        for k in prop:
            prop[k].append(np.asarray(obs[k]))
        for c in CAMS:
            img[c].append(sim.render(width=SIZE, height=SIZE, camera_name=c)[::-1])
            s = sim.render(width=SIZE, height=SIZE, camera_name=c, segmentation=True)   # bottom-up, as stored
            gid = np.where(s[..., 0] == GEOM, s[..., 1], -1)
            robot = (gid >= 0) & geom_is_robot[np.clip(gid, 0, None)]
            seg[c].append(np.where(robot, ROBOT_CLASS, 0).astype(np.int32)[..., None])
    env.close()

    out = Path(args.out_dir) / f"{episode_key(src.source_id)}.hdf5"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".partial.hdf5")
    with h5py.File(tmp, "w") as f:
        d = f.create_group("data/demo_0")
        lang = src.task_sentence or ep_meta.get("lang", "")
        d.attrs["ep_meta"] = json.dumps({**ep_meta, "lang": lang})
        d.attrs["ubench_source"] = src.source_id
        d.create_dataset("states", data=states[:T])
        o = d.create_group("obs")
        for c in CAMS:
            o.create_dataset(f"{c}_image", data=np.stack(img[c]), compression="gzip")
            s = np.stack(seg[c])
            if c == CAMS[0] and s.max() == 0:
                s[0, 0, 0, 0] = ROBOT_CLASS           # loader derives the threshold from this camera
            o.create_dataset(f"{c}_segmentation_class", data=s, compression="gzip")
        for k, v in prop.items():
            o.create_dataset(k, data=np.stack(v))
    tmp.replace(out)
    print(json.dumps({"episode": str(out), "frames": T, "lang": lang}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
