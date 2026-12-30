"""Paths, bench-exclusion keys and embodiment groups for the dataset source pool."""

from __future__ import annotations

import json
import os
from pathlib import Path

from manyworlds.bench.paths import BENCH_OUT, REPO

# UNIROBO_DATASET_OUT: a separate pool root (new collections), so the v1 pool's manifest is never rewritten
DATASET_OUT = Path(os.environ.get("UNIROBO_DATASET_OUT", REPO / "outputs" / "dataset"))
SOURCES = DATASET_OUT / "sources"
STAGE = DATASET_OUT / "_staging"
PLANS = DATASET_OUT / "plans"
LOGS = DATASET_OUT / "logs"
PSEUDO = DATASET_OUT / "pseudo_gt"
MANIFEST = DATASET_OUT / "sources_manifest.jsonl"
POOL_TAG = os.environ.get("UNIROBO_POOL_TAG", "dataset_v1")


def episode_key(domain: str, s_extra: dict, task: str = "") -> list[str]:
    """Normalised episode keys of a source (bench or dataset); a source may carry several aliases."""
    e = s_extra
    keys = []
    if domain == "robocasa":
        keys.append(f"robocasa:{Path(e.get('tar', '')).parts[-3] if e.get('tar') else task}:{int(e['episode_index'])}")
    elif domain == "robotwin":
        if e.get("published_episode"):
            keys.append(f"robotwin:{e['published_episode']}")
        if e.get("seed") is not None:
            keys.append(f"robotwin-seed:{e.get('config')}:{task}:{e.get('seed')}")
    elif e.get("episode_key"):
        keys.append(f"{domain}:{e['episode_key']}")
    return keys


def bench_keys() -> set[str]:
    out: set[str] = set()
    for p in sorted((BENCH_OUT / "sources").glob("*/source.json")):
        s = json.loads(p.read_text())
        dom = s["domain"]
        sc = s.get("scene_condition", "")
        ks = episode_key(dom, s.get("extra", {}), s.get("task", ""))
        if dom == "robotwin":   # bench seeds are scene specific; key by scene too
            ks += [k + f":{sc}" for k in ks if k.startswith("robotwin-seed:")]
        out.update(ks)
    return out


# balance unit -> description; each plan row carries its group
GROUPS = {
    "pandaomron": "RoboCasa365 Panda+Omron (sim)",
    "rt-aloha-agilex": "RoboTwin2.0 ALOHA-AgileX dual arm (sim)",
    "rt-franka": "RoboTwin2.0 Franka x2 (sim)",
    "rt-ur5": "RoboTwin2.0 UR5+WSG x2 (sim)",
    "rt-piper": "RoboTwin2.0 Piper x2 (sim)",
    "rt-arx-x5": "RoboTwin2.0 ARX-X5 x2 (sim)",
    "franka-robotiq": "DROID Franka+Robotiq 2F-85",
    "tianyi": "RoboMIND2.0 Tianyi mobile dual arm",
    "widowx250": "OXE BridgeData V2 WidowX 250",
    "google-robot": "OXE fractal (RT-1) Google robot",
    "xarm-pusher": "OXE Language-Table xArm pusher",
    "franka-toto": "OXE TOTO Franka (tools)",
    "flexiv": "RH20T Flexiv Rizon + Dahuan AG-95",
    "ur5-real": "RH20T UR5 (WSG-50 / Robotiq) + Table30 UR5",
    "kuka": "RH20T KUKA iiwa + Robotiq",
    "franka-rh20t": "RH20T Franka",
    "agibot-g1": "AgiBot World Beta + RoboCOIN AgiBot G1",
    "galaxea-r1lite": "Galaxea Open-World + RoboCOIN R1 Lite",
    "arx5": "Table30 ARX5",
    "aloha-real": "Table30 ALOHA + RoboCOIN Cobot Magic",
    "realman-rs02": "RealSource-World Realman RS-02",
    "dexora": "Dexora AIRBOT + dexterous hands",
    # new collections (pool dataset_v2, UNIROBO_DATASET_OUT=<W>/newsrc/dataset)
    "coin-unitree-g1": "RoboCOIN Unitree G1 humanoid + Dex3 hands",
    "coin-leju-kuavo4": "RoboCOIN Leju Kuavo 4 humanoid + dexterous hands",
    "coin-galbot-g1": "RoboCOIN Galbot G1 wheeled dual arm",
    "coin-airbot-mmk2": "RoboCOIN AIRBOT MMK2 mobile dual arm + multi-finger hands",
    "coin-alphabot2": "RoboCOIN AI2 AlphaBot 2 wheeled half-humanoid",
    "yam-bimanual": "MolmoAct2 bimanual YAM (i2rt) arms",
}
