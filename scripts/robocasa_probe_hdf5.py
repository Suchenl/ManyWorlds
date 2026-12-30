#!/usr/bin/env python
"""Print a structure summary of AnchorDream/RoboCasa human HDF5 files.

Usage:
  python scripts/robocasa_probe_hdf5.py [--demo demo_0] FILE [FILE ...]
"""
import argparse
import json

import h5py
import numpy as np


def describe(name, obj, indent="    "):
    if isinstance(obj, h5py.Dataset):
        return f"{indent}{name}: {obj.shape} {obj.dtype}"
    return f"{indent}{name}/ (group: {list(obj.keys())})"


def probe(path, demo):
    out = [f"=== {path}"]
    with h5py.File(path, "r") as f:
        out.append(f"top-level keys: {list(f.keys())}")
        data = f["data"]
        out.append(f"data.attrs keys: {list(data.attrs.keys())}")
        if "total" in data.attrs:
            out.append(f"data.attrs['total'] = {data.attrs['total']}")
        env_args = json.loads(data.attrs["env_args"])
        kw = env_args.get("env_kwargs", {})
        out.append(
            "env_args: env_name={} env_version={} type={} robots={} controller={} "
            "camera_names={} camera_hw=({}, {}) randomize_cameras={} generative_textures={}".format(
                env_args.get("env_name"), env_args.get("env_version"), env_args.get("type"),
                kw.get("robots"), kw.get("controller_configs", {}).get("type"),
                kw.get("camera_names"), kw.get("camera_heights"), kw.get("camera_widths"),
                kw.get("randomize_cameras"), kw.get("generative_textures"),
            )
        )
        demos = sorted(data.keys(), key=lambda k: int(k.split("_")[-1]))
        lens = np.array([data[d]["actions"].shape[0] for d in demos])
        out.append(
            f"num demos: {len(demos)}; per-demo length (actions T): min={lens.min()} "
            f"median={int(np.median(lens))} mean={lens.mean():.1f} max={lens.max()} total={lens.sum()}"
        )
        if "mask" in f:
            m = f["mask"]
            out.append(f"mask group: { {k: len(m[k]) for k in m.keys()} }")

        g = data[demo]
        out.append(f"--- data/{demo}")
        attrs = dict(g.attrs)
        out.append(f"attrs keys: {list(attrs.keys())}")
        out.append(f"  model_file present: {'model_file' in attrs} (len={len(attrs.get('model_file', ''))})")
        out.append(f"  ep_meta present: {'ep_meta' in attrs}")
        if "ep_meta" in attrs:
            em = json.loads(attrs["ep_meta"])
            out.append(f"  ep_meta keys: {list(em.keys())}")
            out.append(f"  ep_meta.lang: {em.get('lang')!r}  layout_id={em.get('layout_id')} style_id={em.get('style_id')}")
        if "num_samples" in attrs:
            out.append(f"  num_samples: {attrs['num_samples']}")
        for k in g.keys():
            if k == "obs":
                continue
            out.append(describe(k, g[k], "  "))
            if isinstance(g[k], h5py.Group):
                for kk in g[k].keys():
                    out.append(describe(kk, g[k][kk], "      "))
        out.append("  obs/")
        for k in g["obs"].keys():
            out.append(describe(k, g["obs"][k], "      "))
        T = g["actions"].shape[0]
        out.append(
            f"  consistency: actions T={T}, states T={g['states'].shape[0]}, "
            f"obs image T={g['obs/robot0_agentview_left_image'].shape[0]}"
        )
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--demo", default="demo_0")
    args = ap.parse_args()
    for p in args.files:
        print(probe(p, args.demo))
        print()


if __name__ == "__main__":
    main()
