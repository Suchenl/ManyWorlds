#!/usr/bin/env python
"""Build configs/bench/realism_pool.json (entries + reserved_for_eval). Light IO only (globs, parquet, hdf5 keys)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.realism import pool as P  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "configs/bench/realism_pool.json"))
    ap.add_argument("--openx-root", default=str(REPO / "outputs/bench/realism_cache/openx_frames"))
    ap.add_argument("--n-droid", type=int, default=350)
    ap.add_argument("--n-robomind2", type=int, default=350)
    ap.add_argument("--n-agibot", type=int, default=96)
    ap.add_argument("--n-bridge", type=int, default=350)
    ap.add_argument("--n-openx", default="fractal20220817_data=150,jaco_play=150,viola=27")
    ap.add_argument("--n-robocasa", type=int, default=450)
    ap.add_argument("--n-robotwin-per-config", type=int, default=60)
    ap.add_argument("--n-libero", type=int, default=400)
    args = ap.parse_args()

    entries, reserved = [], {}
    e, reserved["droid"] = P.droid_entries(args.n_droid)
    entries += e
    e, reserved["robomind2"] = P.robomind2_entries(args.n_robomind2)
    entries += e
    entries += P.agibot_entries(args.n_agibot)
    entries += P.bridge_entries(args.n_bridge)
    n_openx = {k: int(v) for k, v in (kv.split("=") for kv in args.n_openx.split(",") if kv)}
    if Path(args.openx_root).exists():
        entries += P.openx_entries(args.openx_root, n_openx)
    e, reserved["robotwin"] = P.robotwin_entries(args.n_robotwin_per_config)
    entries += e
    e, reserved["robocasa365"] = P.robocasa365_entries(args.n_robocasa)
    entries += e
    entries += P.libero_entries(args.n_libero)
    for x in entries:
        x.split = P.probe_split(x.id)

    ids = [x.id for x in entries]
    assert len(ids) == len(set(ids)), "duplicate pool ids"
    for x in entries:
        assert not P.is_reserved_for_eval(x.source if x.source in P.RESERVED_DOMAINS else
                                          {"robotwin2": "robotwin"}.get(x.source, x.source), x.episode_key), x.id

    cfg = {
        "version": 1,
        "description": "W2 realism pool. label 1 = real camera footage, 0 = simulator render. See src/manyworlds/bench/realism/pool.py.",
        "canonical": "src/manyworlds/bench/realism/preprocess.py::CANON",
        "reserved_for_eval": {
            "rule": "u = int(sha256(f'{domain}:{episode_key}').hexdigest()[:8], 16) / 2**32; reserved iff u < fraction",
            "fraction": P.RESERVE_FRACTION,
            "function": "manyworlds.bench.realism.pool.is_reserved_for_eval(domain, episode_key)",
            "episode_key_format": {
                "droid": "episode_%06d (lerobot episode_index; all cameras of the episode)",
                "robomind2": "<task>/<episode_dir>",
                "robotwin": "<task>/<config>/episode<N>; listed below as {'<task>/<config>': [N, ...]}",
                "robocasa365": "<source_prefix>/<source_episode_index> (RoboCasa365 lerobot v3)",
            },
            "counts": P.reserved_counts(reserved),
            "episodes": reserved,
        },
        "summary": P.summarize(entries),
        "entries": P.entries_to_json(entries),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
    print(json.dumps(cfg["summary"], indent=1), "\nreserved:", cfg["reserved_for_eval"]["counts"])


if __name__ == "__main__":
    main()
