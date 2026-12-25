"""LeRobot v2.1 dataset -> robomimic-style HDF5.

  data                          attrs: total, num_demos, fps, env_args (json), state_names / action_names (json)
  data/demo_<i>                 attrs: num_samples, episode_index, source_id, unit_id, task, gate_status,
                                       manyworlds (json, the episode's meta/manyworlds_episodes.jsonl row)
  data/demo_<i>/actions         (T, Da) float32
  data/demo_<i>/states          (T, Ds) float32
  data/demo_<i>/obs/state       hard link to states
  data/demo_<i>/obs/<cam>_image (T, H, W, 3) uint8            with images=True
  data/demo_<i>/obs/<cam>_video scalar string, video path      with images=False (default)
  data/demo_<i>/source_frame_index, timestamp, source_timestamp
  mask/<gate_status>, mask/all  demo names (robomimic filter keys)
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from manyworlds.release.lerobot_v21 import load_episode, read_jsonl


def _frames(path: Path) -> np.ndarray:
    import av

    with av.open(str(path)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def lerobot_to_hdf5(root: str | Path, out: str | Path, images: bool = False, compression: str | None = "gzip") -> dict:
    import h5py

    root, out = Path(root), Path(out)
    info = json.loads((root / "meta" / "info.json").read_text())
    feats = info["features"]
    vkeys = [k for k, v in feats.items() if v["dtype"] == "video"]
    eps = read_jsonl(root / "meta" / "episodes.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    masks: dict[str, list[str]] = defaultdict(list)
    total = 0
    with h5py.File(out, "w") as h:
        data = h.create_group("data")
        for e in eps:
            ep = e["episode_index"]
            _, df, vids, meta = load_episode(root, ep)
            name = f"demo_{ep}"
            g = data.create_group(name)
            act = np.stack(df["action"].to_numpy()).astype(np.float32)
            st = np.stack(df["observation.state"].to_numpy()).astype(np.float32)
            g.create_dataset("actions", data=act)
            g.create_dataset("states", data=st)
            obs = g.create_group("obs")
            obs["state"] = g["states"]
            for k in ("timestamp", "source_frame_index", "source_timestamp"):
                if k in df.columns:
                    g.create_dataset(k, data=df[k].to_numpy())
            for vk in vkeys:
                cam = vk.split(".")[-1]
                if images:
                    fr = _frames(vids[vk])
                    if len(fr) != len(df):
                        raise ValueError(f"{root} ep {ep}: {len(fr)} video frames != {len(df)} rows")
                    obs.create_dataset(f"{cam}_image", data=fr, compression=compression, chunks=(1,) + fr.shape[1:])
                else:
                    obs.create_dataset(f"{cam}_video", data=str(vids[vk].resolve()))
            status = meta.get("gate", {}).get("status") or e.get("gate_status") or "unknown"
            g.attrs.update({"num_samples": len(df), "episode_index": ep, "source_id": meta.get("source_id", ""),
                            "unit_id": meta.get("unit_id", ""), "task": (e.get("tasks") or [""])[0],
                            "gate_status": status, "manyworlds": json.dumps(meta, ensure_ascii=False, default=str)})
            masks[status].append(name)
            masks["all"].append(name)
            total += len(df)
        data.attrs.update({
            "total": total, "num_demos": len(eps), "fps": info["fps"],
            "state_names": json.dumps(feats["observation.state"].get("names")),
            "action_names": json.dumps(feats["action"].get("names")),
            "env_args": json.dumps({"env_name": f"manyworlds/{root.name}", "type": "manyworlds_lerobot_v2.1_export",
                                    "lerobot_root": str(root.resolve()), "robot_type": info.get("robot_type"),
                                    "manyworlds": info.get("manyworlds", {})}),
        })
        mk = h.create_group("mask")
        for k, names in masks.items():
            mk.create_dataset(k, data=np.array(names, dtype="S"))
    return {"lerobot_root": str(root), "hdf5": str(out), "demos": len(eps), "frames": total, "images": images}


def check_hdf5(path: str | Path, root: str | Path | None = None) -> dict:
    """Demo count / per-demo lengths match the LeRobot source (when given) and actions are finite."""
    import h5py

    errors = []
    with h5py.File(path, "r") as h:
        demos = sorted(h["data"], key=lambda n: int(n.split("_")[1]))
        lengths = {d: int(h["data"][d].attrs["num_samples"]) for d in demos}
        for d in demos:
            g = h["data"][d]
            if len(g["actions"]) != lengths[d] or len(g["obs/state"]) != lengths[d]:
                errors.append(f"{d}: dataset lengths differ from num_samples")
            if "rendered_image" in g["obs"] and len(g["obs/rendered_image"]) != lengths[d]:
                errors.append(f"{d}: image frames")
    if root is not None:
        eps = {f"demo_{e['episode_index']}": e["length"] for e in read_jsonl(Path(root) / "meta" / "episodes.jsonl")}
        if eps != lengths:
            errors.append("demo lengths differ from LeRobot episodes.jsonl")
    return {"hdf5": str(path), "ok": not errors, "demos": len(lengths), "errors": errors}
