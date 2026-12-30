#!/usr/bin/env python
"""Audit action / RGB observation lengths before AnchorDream-style policy training."""
from __future__ import annotations

import argparse
import json


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--hdf5", required=True)
    p.add_argument("--camera", default="robot0_agentview_left_image")
    p.add_argument("--suffix", action="append", default=[])
    args = p.parse_args()

    try:
        import h5py
    except Exception as exc:
        raise SystemExit("h5py is required for this audit") from exc

    report = {
        "hdf5": args.hdf5,
        "camera": args.camera,
        "suffixes": args.suffix,
        "episodes": 0,
        "mismatches": [],
        "missing": [],
    }
    with h5py.File(args.hdf5, "r") as f:
        data = f["data"]
        for episode_key in sorted(data.keys()):
            ep = data[episode_key]
            report["episodes"] += 1
            action_len = int(ep["actions"].shape[0])
            obs = ep["obs"]
            source_key = args.camera
            if source_key not in obs:
                report["missing"].append({"episode": episode_key, "key": source_key})
                continue
            source_len = int(obs[source_key].shape[0])
            if source_len != action_len:
                report["mismatches"].append(
                    {
                        "episode": episode_key,
                        "key": source_key,
                        "actions": action_len,
                        "observations": source_len,
                    }
                )
            for suffix in args.suffix:
                key = f"{args.camera}_image{suffix}"
                if key not in obs:
                    report["missing"].append({"episode": episode_key, "key": key})
                    continue
                n = int(obs[key].shape[0])
                if n != action_len:
                    report["mismatches"].append(
                        {
                            "episode": episode_key,
                            "key": key,
                            "actions": action_len,
                            "observations": n,
                        }
                    )

    report["ok"] = not report["mismatches"] and not report["missing"]
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
