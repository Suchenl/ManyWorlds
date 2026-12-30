#!/usr/bin/env python
"""Patch AnchorDream's released RoboCasa robomimic config for matched evaluation.

This keeps their BC-Transformer recipe but can:
- restrict observation to one RGB camera (matching this paper's single-view scope),
- restrict to a small task subset for the pilot,
- switch the synthetic observation suffix between AnchorDream and ours,
- remove synthetic rows for the source-only condition.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base-config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--camera", default="robot0_agentview_left_image")
    p.add_argument("--task", action="append", default=[])
    p.add_argument("--source-only", action="store_true")
    p.add_argument("--synthetic-rgb-suffix", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--synthetic-hdf5", action="append", default=[],
                   help="TASK=path: read that task's synthetic rows from an injected HDF5 copy")
    p.add_argument("--synthetic-filter-key", default=None,
                   help="matched accepted subset written by inject_singleview_generated_hdf5.py")
    p.add_argument("--num-epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--epoch-every-n-steps", type=int, default=None)
    p.add_argument("--save-epochs", type=int, action="append", default=[])
    p.add_argument("--no-rollout", action="store_true", help="evaluate saved checkpoints offline instead")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    cfg = json.loads(Path(args.base_config).read_text(encoding="utf-8"))
    cfg["experiment"]["name"] = args.name
    cfg["observation"]["modalities"]["obs"]["rgb"] = [args.camera]
    if args.output_dir:
        cfg["train"]["output_dir"] = args.output_dir

    rows = list(cfg["train"]["data"])
    if args.task:
        wanted = set(args.task)
        rows = [
            row for row in rows
            if any(f"/{task}/" in str(row.get("path", "")) for task in wanted)
        ]
        missing = [
            task for task in sorted(wanted)
            if not any(f"/{task}/" in str(row.get("path", "")) for row in rows)
        ]
        if missing:
            raise SystemExit(f"tasks not found in base config: {missing}")

    def is_synthetic(row):
        return "/mg/" in str(row.get("path", "")) or "rgb_suffix" in row

    if args.source_only:
        rows = [row for row in rows if not is_synthetic(row)]
    else:
        remap = dict(x.split("=", 1) for x in args.synthetic_hdf5)
        for row in rows:
            if not is_synthetic(row):
                continue
            if args.synthetic_rgb_suffix is not None:
                if args.synthetic_rgb_suffix:
                    row["rgb_suffix"] = args.synthetic_rgb_suffix
                else:
                    row.pop("rgb_suffix", None)
            for task, path in remap.items():
                if f"/{task}/" in str(row.get("path", "")):
                    row["path"] = path
            if args.synthetic_filter_key:
                row["filter_key"] = args.synthetic_filter_key

    if args.num_epochs is not None:
        cfg["train"]["num_epochs"] = args.num_epochs
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.epoch_every_n_steps is not None:
        cfg["experiment"]["epoch_every_n_steps"] = args.epoch_every_n_steps
    if args.save_epochs:
        cfg["experiment"]["save"]["enabled"] = True
        cfg["experiment"]["save"]["epochs"] = args.save_epochs
        cfg["experiment"]["save"]["every_n_epochs"] = None
        cfg["experiment"]["save"]["on_best_rollout_success_rate"] = False
    if args.no_rollout:
        cfg["experiment"]["rollout"]["enabled"] = False
    if args.seed is not None:
        cfg["train"]["seed"] = args.seed

    if not rows:
        raise SystemExit("patched config has no training datasets")
    cfg["train"]["data"] = rows

    # robomimic key-locks its config, so provenance lives in a sidecar file.
    provenance = {
        "camera": args.camera,
        "tasks": args.task,
        "source_only": args.source_only,
        "synthetic_rgb_suffix": args.synthetic_rgb_suffix,
        "synthetic_hdf5": args.synthetic_hdf5,
        "synthetic_filter_key": args.synthetic_filter_key,
        "num_epochs": args.num_epochs,
        "batch_size": args.batch_size,
        "epoch_every_n_steps": args.epoch_every_n_steps,
        "save_epochs": args.save_epochs,
        "rollout_enabled": not args.no_rollout,
        "seed": args.seed,
        "base_config": str(Path(args.base_config).resolve()),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(out),
                "datasets": len(rows),
                "camera": args.camera,
                "tasks": args.task,
                "source_only": args.source_only,
                "synthetic_rgb_suffix": args.synthetic_rgb_suffix,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
