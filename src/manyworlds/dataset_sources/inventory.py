"""Local availability per source / embodiment from metadata only (listings, index / info files).

No video decode, no recursive walks: every count comes from a two-level listing or an index file
(LeRobot ``meta/episodes.jsonl``, RLDS ``dataset_info.json``, RH20T ``trial_index.jsonl``, cached tar
indexes). Counts are episodes available locally, before bench exclusion and quality filters.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from manyworlds.bench.paths import BENCH_OUT


def _lerobot_eps(d: Path) -> int:
    p = d / "meta" / "episodes.jsonl"
    if p.exists():
        return sum(1 for l in p.read_text().splitlines() if l.strip())
    try:
        return int(json.loads((d / "meta" / "info.json").read_text())["total_episodes"])
    except Exception:
        return 0


def robotwin() -> dict:
    from manyworlds.bench.sources import robotwin as rt

    out = Counter()
    for task in sorted(p.name for p in rt.UNPACKED.iterdir()):
        for e in ("aloha-agilex", "franka", "ur5", "piper", "arx-x5"):
            for sc in ("clean_50", "randomized_500"):
                f = rt.UNPACKED / task / f"{e}_{sc}" / "seed.txt"
                if f.exists():
                    out[e] += len(f.read_text().split())
    return dict(out)


def lerobot_sets() -> dict:
    from manyworlds.bench.sources_extra import lerobot21 as L

    out: dict[str, Counter] = defaultdict(Counter)
    for name in sorted(p.name for p in L.ROBOCOIN_ROOT.iterdir()):
        plat = L.robocoin_platform(name)
        if plat:
            out["robocoin"][plat[0]] += _lerobot_eps(L.ROBOCOIN_ROOT / name)
    for name in sorted(p.name for p in L.GALAXEA_ROOT.iterdir()):
        out["galaxea"]["galaxea-r1lite"] += _lerobot_eps(L.GALAXEA_ROOT / name)
    for name in sorted(p.name for p in L.REALSOURCE_ROOT.iterdir()):
        if not name.startswith("Long_Term") and (L.REALSOURCE_ROOT / name / "meta" / "info.json").exists():
            out["realsource"]["realman-rs02"] += _lerobot_eps(L.REALSOURCE_ROOT / name)
    for name in ("airbot_pick_and_place", "airbot_assemble", "airbot_articulation", "airbot_dexterous"):
        out["dexora"]["dexora"] += _lerobot_eps(L.DEXORA_ROOT / name)
    return {k: dict(v) for k, v in out.items()}


def rh20t() -> dict:
    from manyworlds.bench.sources_extra import rh20t as R

    confs = R.robot_configs()
    c = Counter()
    local = {}
    for line in R.TRIAL_INDEX.read_text().splitlines():
        r = json.loads(line)
        if r["is_human"]:
            continue
        cfg = r["cfg"]
        if cfg not in local:
            local[cfg] = (R.RGB_ROOT / f"RH20T_{cfg}").is_dir()
        if local[cfg]:
            conf = confs[int(cfg[3:])]
            c[f"{cfg}:{conf['robot']}+{conf['gripper']}"] += 1
    return dict(c)


def agibot() -> dict:
    from manyworlds.bench.sources_extra import agibot as A

    n_slice, n_cam = 0, 0
    tasks = [p for p in (A.SLICE / "proprio_stats").iterdir() if p.is_dir()]
    obs_tasks = {p.name for p in (A.BETA / "observations").iterdir()}
    for t in tasks:
        if t.name not in obs_tasks:
            continue
        eps = [p.name for p in t.iterdir() if p.name.isdigit()]
        n_slice += len(eps)
        pdir = A.SLICE / "parameters" / t.name
        if pdir.is_dir():
            n_cam += len([e for e in eps if (pdir / e).is_dir()])
    return {"slice_episodes_with_obs_tar": n_slice, "with_camera_params": n_cam, "tasks": len(tasks)}


def table30() -> dict:
    from manyworlds.bench.sources_extra import table30 as T

    c = Counter()
    for task in T.tasks():
        cache = BENCH_OUT / "_w4b" / "tar_index" / f"table30_{task}.json"
        if not cache.exists():
            c["unindexed_tasks"] += 1
            continue
        idx = json.loads(cache.read_text())
        ti = T._find(idx, "meta/task_info.json")
        kind = T.robot_kind(json.loads(T._read(task, idx[ti])).get("robot_id", "")) if ti else "?"
        c[kind] += len({m.group(1) for k in idx if (m := re.search(r"data/(episode_\d+)/", k))})
    return dict(c)


def oxe() -> dict:
    from manyworlds.bench.sources_extra import oxe as O

    out = {}
    for ds, cfg in O.RLDS.items():
        info = json.loads((O.OXE / cfg["dir"] / "0.1.0" / "dataset_info.json").read_text())
        out[ds] = {s["name"]: sum(int(x) for x in s.get("shardLengths", [])) for s in info["splits"]}
    try:
        out["oxe_bridge"] = {"lerobot_v3": int(len(O._bridge_episodes()))}
    except Exception as e:
        out["oxe_bridge"] = {"error": repr(e)[:100]}
    return out


def droid() -> dict:
    from manyworlds.bench.sources import droid as D

    return {"local_episodes": len(list((D.ROOT / "data" / "chunk-000").iterdir()))}


def robomind2() -> dict:
    from manyworlds.bench.sources import robomind2 as M

    eps = M.list_episodes()
    return {"tasks": len(eps), "success_episodes": sum(len(v) for v in eps.values())}


def robocasa() -> dict:
    from manyworlds.bench.sources import robocasa as RC

    tasks = sorted(p.name for p in RC.ATOMIC.iterdir() if p.is_dir())
    return {"atomic_tasks": len(tasks), "note": "about 100 human demos per task (README); counted at plan time"}


def run() -> dict:
    res = {}
    for name, fn in [("robotwin", robotwin), ("lerobot", lerobot_sets), ("rh20t", rh20t), ("agibot", agibot),
                     ("table30", table30), ("oxe", oxe), ("droid", droid), ("robomind2", robomind2),
                     ("robocasa", robocasa)]:
        try:
            res[name] = fn()
        except Exception as e:
            res[name] = {"error": repr(e)[:300]}
        print(name, json.dumps(res[name], ensure_ascii=False), flush=True)
    return res
