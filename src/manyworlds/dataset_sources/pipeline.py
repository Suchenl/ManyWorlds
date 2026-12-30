"""Plan / export / finalize for the embodiment-balanced dataset pool.

Every group plan is an ordered candidate list (round-robin over tasks / scenes / sites, stable-hash order
inside a stratum, bench episodes removed). ``export`` stages candidates with the bench builders
(``out_root`` = ``outputs/dataset/_staging/<group>``); ``finalize`` publishes the first ``target``
successfully staged candidates per group, so failed exports are replaced by the next candidate.
Clips are capped at ``MAX_S`` seconds around the first gripper close (bench builders: 20 s).
"""

from __future__ import annotations

import json
import math
import re
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from manyworlds.bench.sources.common import stable_hash
from manyworlds.dataset_sources.common import (
    GROUPS, LOGS, MANIFEST, PLANS, POOL_TAG, PSEUDO, SOURCES, STAGE, DATASET_OUT, bench_keys,
)

MAX_S = 10.0
TARGET = 300
SPARE = 1.25
RT_SPARE_SEEDS = 5
CACHE = DATASET_OUT / "_cache"

SIM_GROUPS = ("pandaomron", "rt-aloha-agilex", "rt-franka", "rt-ur5", "rt-piper", "rt-arx-x5")
RT_CONFIG = {"rt-aloha-agilex": ("aloha", "aloha-agilex"), "rt-franka": ("franka_franka", "franka"),
             "rt-ur5": ("ur5_ur5", "ur5"), "rt-piper": ("piper_piper", "piper"), "rt-arx-x5": ("arx_arx", "arx-x5")}
RH20T_CFGS = {"flexiv": ("cfg1", "cfg2"), "ur5-real": ("cfg3", "cfg4"), "kuka": ("cfg6", "cfg7")}
TABLE30_KIND = {"arx5": "arx5", "aloha-real": "aloha"}
LEROBOT_DS = {"galaxea-r1lite": "galaxea", "realman-rs02": "realsource", "dexora": "dexora"}
# RoboCOIN platform groups: one group per platform, candidates balanced over that platform's task dirs
COIN_GROUPS = {"coin-unitree-g1": "unitree-g1", "coin-leju-kuavo4": "leju-kuavo4", "coin-galbot-g1": "galbot-g1",
               "coin-airbot-mmk2": "airbot-mmk2", "coin-alphabot2": "ai2-alphabot2"}
LEROBOT_DS.update({g: "robocoin" for g in COIN_GROUPS})
OXE_DS = {"widowx250": "oxe_bridge", "google-robot": "oxe_fractal"}
# fractal shards for the dataset (bench: tail shards 1023..1001; W2 realism pool: head of the split)
OXE_DATASET_SHARDS = {"oxe_fractal": list(range(400, 480))}
PLANNED = ("pandaomron", *RT_CONFIG, "franka-robotiq", "tianyi", "widowx250", "google-robot", *RH20T_CFGS,
           "agibot-g1", "galaxea-r1lite", "realman-rs02", "dexora", *TABLE30_KIND)


def round_robin(groups: dict[str, list], n: int | None = None, salt: str = "") -> list:
    keys = sorted(groups, key=lambda k: stable_hash(salt + str(k)))
    q = {k: list(groups[k]) for k in keys}
    out = []
    while any(q.values()) and (n is None or len(out) < n):
        for k in keys:
            if q[k] and (n is None or len(out) < n):
                out.append(q[k].pop(0))
    return out


def n_cand(target: int = TARGET) -> int:
    return int(math.ceil(target * SPARE))


# --------------------------------------------------------------------------- planners (metadata only)

RC_SKIP = {"NavigateKitchen"}


def rc_type(task: str) -> tuple[str, str]:
    if task.startswith("PickPlace") or task.startswith("Coffee"):
        return "pick_place", re.sub(r"(?<!^)(?=[A-Z])", "_", task).lower()
    if task.startswith(("Open", "Close", "Slide")):
        return "articulated", "drawer" if "Drawer" in task or "Rack" in task else "hinge_door"
    return "fine_contact", "button" if any(k in task for k in ("Microwave", "CoffeeMachine", "Blender", "Kettle", "Toaster"))\
        and "Oven" not in task else "knob"


def plan_robocasa(bk: set[str]) -> list[dict]:
    from manyworlds.bench.sources import robocasa as rc

    tasks = sorted(p.name for p in rc.ATOMIC.iterdir() if p.is_dir() and p.name not in RC_SKIP)
    per = int(math.ceil(n_cand() / len(tasks))) + 1
    groups = {}
    for task in tasks:
        try:
            rows = rc.scan_task(task)
        except Exception as e:
            print("robocasa scan failed", task, repr(e)[:120])
            continue
        itype, sub = rc_type(task)
        rows = [r for r in rows if r["length"] and rc.MIN_LEN <= r["length"] <= rc.MAX_LEN
                and f"robocasa:{task}:{r['episode']}" not in bk]
        rows.sort(key=lambda r: stable_hash(f"ds-robocasa:{task}:{r['episode']}"))
        picked, layouts = [], set()
        for r in rows:                       # prefer unseen layouts first
            if r["layout_id"] not in layouts or len(picked) < per // 2:
                layouts.add(r["layout_id"])
                picked.append(r)
            if len(picked) >= per:
                break
        for r in picked:
            cam = "left" if stable_hash(f"ds-rccam:{task}:{r['episode']}") % 2 == 0 else "right"
            r.update(interaction_type=itype, subtype=sub, cameras={cam: rc.THIRD_PERSON[cam]}, tier="broad",
                     source_id=rc.source_id(task, r["episode"], cam), kind="robocasa",
                     raw_episode=f"{r['tar']}#episode_{r['episode']:06d}", sim=True, camera=rc.THIRD_PERSON[cam])
        groups[task] = picked
    return round_robin(groups, salt="ds-rc:")


def plan_robotwin(group: str, bk: set[str]) -> list[dict]:
    from manyworlds.bench.sources import robotwin as rt
    from manyworlds.bench.sources_extra.base import interaction_type

    config, data_name = RT_CONFIG[group]
    tasks = sorted(p.name for p in rt.UNPACKED.iterdir() if p.is_dir())
    groups = {}
    for task in tasks:
        cand = []
        for scene, sub, k_take in (("clean", "clean_50", 3), ("randomized", "randomized_500", 7)):
            d = rt.UNPACKED / task / f"{data_name}_{sub}"
            if not (d / "seed.txt").exists():
                continue
            seeds = [int(s) for s in (d / "seed.txt").read_text().split()]
            eps = []
            for k, s in enumerate(seeds):
                pub = f"{task}/{d.name}/episode{k}"
                if f"robotwin:{pub}" in bk or f"robotwin-seed:{config}:{task}:{s}:{scene}" in bk:
                    continue
                eps.append((k, s, pub))
            eps.sort(key=lambda e: stable_hash(f"ds-rt:{e[2]}"))
            # ~1/3 of published seeds do not replay; each candidate gets a disjoint slice of spare seeds
            for i, e in enumerate(eps[:k_take]):
                spare = eps[k_take + i * RT_SPARE_SEEDS: k_take + (i + 1) * RT_SPARE_SEEDS]
                cand.append((scene, *e, [e] + spare))
        rows = []
        for scene, k, s, pub, tries in cand:
            itype = rt.TASKS.get(task) or interaction_type(task.replace("_", " "), bimanual=config == "aloha")
            job = {"job_id": f"ds-{config}-{task}-{scene}-pub{k}", "config": config,
                   "embodiment": rt.embodiment_arg(config), "task": task, "interaction_type": itype, "scene": scene,
                   "camera": "head", "cameras": ["head"], "tier": "broad", "rank": k,
                   "seeds": [t[1] for t in tries], "seed_episodes": {str(t[1]): t[2] for t in tries},
                   "published_episode": pub, "published_dir": str(rt.UNPACKED / task / f"{data_name}_{scene == 'clean' and 'clean_50' or 'randomized_500'}"),
                   "heterogeneous": False, "pool_rule": f"{POOL_TAG}: published seed, not in bench"}
            rows.append({**job, "kind": "robotwin", "source_id": f"rt-{config}-{task}-{scene}-pub{k}-head",
                         "raw_episode": str(rt.UNPACKED / pub.split('/')[0] / pub.split('/')[1] / "data" / f"{pub.split('/')[2]}.hdf5"),
                         "sim": True, "camera_name": "head_camera"})
        if rows:
            # interleave clean / randomized inside a task
            groups[task] = round_robin({"c": [r for r in rows if r["scene"] == "clean"],
                                        "r": [r for r in rows if r["scene"] == "randomized"]}, salt=task)
    return round_robin(groups, salt=f"ds-rt:{group}:")


def plan_droid(bk: set[str]) -> list[dict]:
    from manyworlds.bench.sources import droid as D

    rows = D.scan(list(range(1000)))
    ok = [r for r in rows if r["success"] and r["lang"] and D.MIN_LEN <= r["length"] <= D.MAX_LEN
          and f"droid:{D.episode_key(r['episode'])}" not in bk]
    by_b = defaultdict(list)
    for r in sorted(ok, key=lambda r: stable_hash(f"ds-droid:{r['episode']}")):
        by_b[r["building"]].append(r)
    out = round_robin(by_b, salt="ds-droid:")
    for i, r in enumerate(out):
        r["camera"] = D.CAMERAS[stable_hash(f"ds-droidcam:{r['episode']}") % 2]
        r["interaction_type"] = D.VERB_TYPE.get(r["verb"], "other")
        r.update(rank=i, kind="droid", source_id=D.source_id(r["episode"], r["camera"]), sim=False,
                 raw_episode=str(D.ROOT / "data" / "chunk-000" / f"episode_{r['episode']:06d}.parquet"))
    return out


def plan_robomind2(bk: set[str]) -> list[dict]:
    from manyworlds.bench.sources import robomind2 as M

    groups = {}
    for task, eps in M.list_episodes().items():
        eps = [e for e in eps if f"robomind2:{task}/{e}" not in bk]
        eps.sort(key=lambda e: stable_hash(f"ds-rm2:{task}/{e}"))
        groups[task] = [{"task": task, "episode_dir": e, "interaction_type": M.task_type(task), "kind": "robomind2",
                         "source_id": M.source_id(task, e), "sim": False, "camera": M.CAMERA,
                         "raw_episode": str(M.ROOT / task / "success_episodes" / e / "data" / "trajectory.hdf5")}
                        for e in eps]
    out = round_robin(groups, n_cand(), salt="ds-rm2:")
    for i, r in enumerate(out):
        r["rank"] = i
    return out


def plan_bridge(bk: set[str]) -> list[dict]:
    from manyworlds.bench.sources_extra import oxe as O

    df = O._bridge_episodes()
    fps = 5.0
    df = df[(df["length"] >= int(2 * O.MIN_S * fps)) & (df["length"] <= int(O.MAX_S * 3 * fps))]
    df = df[df["tasks"].map(lambda t: len(t) > 0 and len(str(t[0]).strip()) > 3)]
    df = df[~df["episode_index"].map(lambda e: f"oxe_bridge:bridge_lerobot_v3/ep{int(e)}" in bk)]
    sub = df.sample(n=min(len(df), 6000), random_state=1)
    groups: dict[str, list] = defaultdict(list)
    seen_task = Counter()
    for r in sub.to_dict("records"):
        task = str(r["tasks"][0]).strip()
        if seen_task[task.lower()] >= 2:
            continue
        if not O._nonblank(r["stats/observation.images.image_0/max"]):
            continue
        seen_task[task.lower()] += 1
        groups[task.split()[0].lower()].append(r)
    out = []
    for i, r in enumerate(round_robin(groups, n_cand(), salt="ds-bridge:")):
        cam = "image_0"
        p = f"videos/observation.images.{cam}/"
        ep = int(r["episode_index"])
        cams = [f"image_{v}" for v in range(4) if O._nonblank(r[f"stats/observation.images.image_{v}/max"])]
        out.append({"episode_index": ep, "task": str(r["tasks"][0]).strip(), "length": int(r["length"]),
                    "domain": "oxe_bridge", "camera": cam, "cameras": cams, "rank": i,
                    "video": str(O.BRIDGE / f"videos/observation.images.{cam}/chunk-{int(r[p + 'chunk_index']):03d}/file-{int(r[p + 'file_index']):03d}.mp4"),
                    "from_ts": float(r[p + "from_timestamp"]), "to_ts": float(r[p + "to_timestamp"]),
                    "data_file": str(O.BRIDGE / f"data/chunk-{int(r['data/chunk_index']):03d}/file-{int(r['data/file_index']):03d}.parquet"),
                    "episode_key": f"bridge_lerobot_v3/ep{ep}", "source_id": f"oxe-bridge-ep{ep:05d}-{cam.replace('_', '')}",
                    "kind": "oxe", "sim": False, "raw_episode": f"{O.BRIDGE}#episode_index={ep}"})
    return out


def oxe_patch(ds: str) -> None:
    from manyworlds.bench.sources_extra import oxe as O

    O.CACHE = CACHE / "oxe"
    O.MAX_S = MAX_S
    if ds in OXE_DATASET_SHARDS:
        O.RLDS[ds] = dict(O.RLDS[ds], shards=OXE_DATASET_SHARDS[ds], n=int(math.ceil(n_cand() / 3)) + 5)


def plan_fractal(bk: set[str]) -> list[dict]:
    from manyworlds.bench.sources_extra import oxe as O

    ds = "oxe_fractal"
    oxe_patch(ds)
    idx_p = O.CACHE / ds / "index.json"
    if not idx_p.exists():
        raise FileNotFoundError(f"{idx_p} missing: run `scripts/dataset_sources.py dump --group google-robot` (openx env)")
    idx = json.loads(idx_p.read_text())
    groups = defaultdict(list)
    for r in sorted(idx, key=lambda r: stable_hash(f"ds-{ds}:{r['episode_key']}")):
        if not r["has_gripper"] or f"{ds}:{r['episode_key']}" in bk:
            continue
        groups[(r["instruction"] or "?").split()[0].lower()].append(r)
    out = round_robin(groups, salt=f"ds-{ds}:")
    for i, r in enumerate(out):
        r.update(domain=ds, rank=i, camera="image", kind="oxe", sim=False,
                 raw_episode=f"{O.OXE / O.RLDS[ds]['dir']}/0.1.0/{r['episode_key']}")
    return out


def plan_rh20t(group: str, bk: set[str]) -> list[dict]:
    from manyworlds.bench.sources_extra import rh20t as R

    confs = R.robot_configs()
    desc = R.task_descriptions()
    by_cfg = defaultdict(list)
    for line in R.TRIAL_INDEX.read_text().splitlines():
        r = json.loads(line)
        if not r["is_human"] and r["cfg"] in RH20T_CFGS[group]:
            by_cfg[r["cfg"]].append(r)
    calib_cache: dict = {}
    want_per_cfg = int(math.ceil(n_cand() / len(RH20T_CFGS[group]))) + 10
    per_cfg_rows = {}
    for cfg in RH20T_CFGS[group]:
        conf = confs[int(cfg[3:])]
        in_hand = set(conf.get("in_hand", []))
        cands = sorted(by_cfg[cfg], key=lambda r: stable_hash(f"ds-rh20t:{r['trial_name']}"))
        by_task: dict[str, list] = defaultdict(list)
        n = 0
        for r in cands:
            if n >= 2 * want_per_cfg:
                break
            task = r["trial_name"].split("_user_")[0]
            if len(by_task[task]) >= 6 or f"rh20t:{cfg}/{r['trial_name']}" in bk:
                continue
            trial = R.RGB_ROOT / f"RH20T_{cfg}" / r["trial_name"]
            try:
                meta = json.loads((trial / "metadata.json").read_text())
            except Exception:
                continue
            if meta.get("rating", 0) < R.MIN_RATING or meta.get("calib_quality", 0) == 0:
                continue
            ck = (cfg, meta["calib"])
            if ck not in calib_cache:
                cd = R.calib_dir(cfg, meta["calib"])
                calib_cache[ck] = (cd, R.calibrated_serials(cd) if cd else [])
            cd, calib = calib_cache[ck]
            if cd is None or not (trial / "transformed" / "tcp.npy").is_file() or not (trial / "transformed" / "gripper.npy").is_file():
                continue
            cams = [c.replace("cam_", "") for c in r["cam_serials"]]
            static = [s for s in cams if s in calib and s not in in_hand and (trial / f"cam_{s}" / "color.mp4").is_file()]
            if not static:
                continue
            serial = sorted(static, key=lambda s: stable_hash(f"ds-rh20tcam:{r['trial_name']}:{s}"))[0]
            row = {"domain": "rh20t", "cfg": cfg, "conf_num": int(cfg[3:]), "trial": r["trial_name"], "task": task,
                   "task_sentence": desc.get(task, ""), "serial": serial, "calib_dir": str(cd),
                   "calib_quality": meta.get("calib_quality"), "rating": meta.get("rating"), "robot": conf["robot"],
                   "gripper": conf["gripper"], "cameras": cams, "in_hand": sorted(in_hand & set(cams)),
                   "calibrated_views": [s for s in cams if s in calib and s not in in_hand],
                   "platform": f"{conf['robot']}+{conf['gripper'].lower().replace(' ', '-')}",
                   "episode_key": f"{cfg}/{r['trial_name']}", "kind": "rh20t", "sim": False,
                   "raw_episode": str(trial / f"cam_{serial}" / "color.mp4"), "camera": f"cam_{serial}"}
            row["source_id"] = R.source_id(row)
            by_task[task].append(row)
            n += 1
        per_cfg_rows[cfg] = round_robin(by_task, salt=f"ds-rh20t:{cfg}:")
    out = round_robin(per_cfg_rows, salt=f"ds-rh20t:{group}")
    for i, r in enumerate(out):
        r["rank"] = i
    return out


def plan_agibot(bk: set[str]) -> list[dict]:
    from manyworlds.bench.sources_extra import agibot as A
    from manyworlds.bench.sources_extra.base import closed_from_opening

    groups = defaultdict(list)
    for tdir in sorted((A.SLICE / "proprio_stats").iterdir(), key=lambda p: stable_hash(f"ds-agibot:{p.name}")):
        task = tdir.name
        info = A._task_info(task)
        if not info:
            continue
        eps = sorted((int(p.name) for p in tdir.iterdir() if p.name.isdigit()),
                     key=lambda e: stable_hash(f"ds-agibotep:{task}:{e}"))
        for ep in eps:
            if f"agibot:{task}/{ep}" in bk or ep not in info:
                continue
            cd = A._cam_dir(task, ep)
            if not ((cd / "head_intrinsic_params.json").is_file() and (cd / "head_extrinsic_params_aligned.json").is_file()):
                continue
            try:
                pr = A._proprio(task, ep)
            except Exception:
                continue
            eff = pr["effector"]
            if eff.ndim != 2 or eff.shape[1] != 2:
                continue
            if closed_from_opening(-eff, A.MIN_RANGE)[0] is None:
                continue
            tar = A._obs_tar(task, ep)
            if tar is None:
                continue
            groups[task].append({"task_id": task, "episode": ep, "tar": str(tar), "task_name": info[ep].get("task_name", ""),
                                 "domain": "agibot", "source_id": f"agibot-t{task}-ep{ep}-head",
                                 "episode_key": f"{task}/{ep}", "kind": "agibot", "sim": False,
                                 "raw_episode": f"{tar}#{ep}/videos/head_color.mp4", "camera": "head_color"})
    out = round_robin(groups, salt="ds-agibot:")
    for i, r in enumerate(out):
        r["rank"] = i
    return out


def plan_table30(group: str, bk: set[str]) -> list[dict]:
    from manyworlds.bench.paths import BENCH_OUT
    from manyworlds.bench.sources_extra import table30 as T
    from manyworlds.bench.sources_extra.base import MIN_S, slug

    kind = TABLE30_KIND[group]
    tasks = []
    for task in T.tasks():
        cache = BENCH_OUT / "_w4b" / "tar_index" / f"table30_{task}.json"
        idx = json.loads(cache.read_text())
        ti = T._find(idx, "meta/task_info.json")
        if ti is None:
            continue
        info = json.loads(T._read(task, idx[ti]))
        if T.robot_kind(info.get("robot_id", "")) == kind:
            tasks.append((task, idx, info))
    per = int(math.ceil(n_cand() / max(1, len(tasks)))) + 3
    groups = {}
    for task, idx, info in tasks:
        eps = sorted({m.group(1) for k in idx if (m := re.search(r"data/(episode_\d+)/", k))},
                     key=lambda e: stable_hash(f"ds-table30:{task}:{e}"))
        fps = float(info.get("video_info", {}).get("fps", 30))
        rows = []
        for ep in eps:
            if len(rows) >= per:
                break
            if f"table30:{task}/{ep}" in bk:
                continue
            meta_k = T._find(idx, f"{ep}/meta/episode_meta.json")
            if meta_k is None:
                continue
            meta = json.loads(T._read(task, idx[meta_k]))
            if not (2 * MIN_S * fps <= int(meta.get("frames", 0)) <= 180 * fps):
                continue
            vids = {k.split("/")[-1][:-4]: idx[k] for k in idx if f"/{ep}/videos/" in k and k.endswith(".mp4")}
            states = {k.split("/")[-1]: idx[k] for k in idx if f"/{ep}/states/" in k and k.endswith(".jsonl")}
            cam = T.GLOBAL[kind]
            if cam not in vids or not states:
                continue
            rows.append({"task": task, "episode": ep, "robot_id": info.get("robot_id"), "kind": kind,
                         "prompt": info.get("task_desc", {}).get("prompt", ""),
                         "task_tag": info.get("task_desc", {}).get("task_tag", []), "fps": fps,
                         "frames": int(meta["frames"]), "videos": vids, "states": states, "domain": "table30",
                         "camera": cam, "cameras": list(vids), "episode_key": f"{task}/{ep}",
                         "source_id": f"t30-{slug(task, 28)}-{ep.replace('episode_', 'ep')}-{slug(cam, 16)}",
                         "exporter": "table30", "sim": False, "raw_episode": f"{T.ROOT}/{task}.tar-*#{ep}"})
        groups[task] = rows
    out = round_robin(groups, salt=f"ds-t30:{kind}:")
    for i, r in enumerate(out):
        r["rank"] = i
    return out


def plan_lerobot(group: str, bk: set[str]) -> list[dict]:
    from manyworlds.bench.sources_extra import lerobot21 as L

    domain = LEROBOT_DS[group]
    spec = L.SPECS[domain]
    fam = spec.groups()
    main_keys = ("head_rgb", "high_rgb", "cam_high", "head_camera", "front_head", "camera_head", "top")
    if group in COIN_GROUPS:
        fam = {it["task"]: [it] for it in fam.get(COIN_GROUPS[group], [])}
        main_keys = ("third_view",) + main_keys
    per = int(math.ceil(n_cand() / max(1, len(fam)))) + 2
    groups = {}
    for gname, items in fam.items():
        rows = []
        for it in sorted(items, key=lambda it: stable_hash(f"ds-{domain}:task:{it['dir']}")):
            d = Path(it["dir"])
            info = L._info(d)
            if info is None:
                continue
            fps = float(info["fps"])
            cams = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
            third = [c for c in cams if not L.is_wrist(c)]
            if not third:
                continue
            main = [c for c in third if any(k in c for k in main_keys)]
            cam = sorted(main)[0] if main else sorted(third)[0]
            if group in COIN_GROUPS and main:   # key priority: a true third-person view first, then head / high
                cam = min(main, key=lambda c: (next(i for i, k in enumerate(main_keys) if k in c), c))
            eps = [e for e in L._episodes(d) if L.MIN_S * fps * 2 <= int(e.get("length", 0)) <= L.MAX_EPISODE_S * fps]
            eps.sort(key=lambda e: stable_hash(f"ds-{domain}:ep:{d.name}/{e['episode_index']}"))
            for e in eps:
                if len(rows) >= per:
                    break
                ep = int(e["episode_index"])
                key = f"{d.name}/episode_{ep:06d}"
                if f"{domain}:{key}" in bk:
                    continue
                chunk = ep // int(info.get("chunks_size", 1000))
                vp = d / info["video_path"].format(episode_chunk=chunk, video_key=cam, episode_index=ep)
                dp = d / info["data_path"].format(episode_chunk=chunk, episode_index=ep)
                if not (dp.exists() and vp.exists()):
                    continue
                lang = e.get("tasks") or [""]
                lang = next((t for t in lang if t and "@" not in t), lang[0] if lang else "")
                r = {**it, "episode": ep, "length": int(e["length"]), "fps": fps, "cameras": cams, "chunk": chunk,
                     "lang": str(lang), "episode_key": key, "camera": cam, "domain": domain, "kind": "lerobot",
                     "sim": False, "raw_episode": str(vp)}
                r["source_id"] = L.source_id(spec, r)
                rows.append(r)
            if len(rows) >= per:
                break
        if rows:
            groups[gname] = rows
    out = round_robin(groups, salt=f"ds-{domain}:grp:")
    for i, r in enumerate(out):
        r["rank"] = i
    return out


def plan_group(group: str, bk: set[str]) -> list[dict]:
    if group == "pandaomron":
        return plan_robocasa(bk)
    if group in RT_CONFIG:
        return plan_robotwin(group, bk)
    if group == "franka-robotiq":
        return plan_droid(bk)
    if group == "tianyi":
        return plan_robomind2(bk)
    if group == "widowx250":
        return plan_bridge(bk)
    if group == "google-robot":
        return plan_fractal(bk)
    if group in RH20T_CFGS:
        return plan_rh20t(group, bk)
    if group == "agibot-g1":
        return plan_agibot(bk)
    if group in TABLE30_KIND:
        return plan_table30(group, bk)
    if group in LEROBOT_DS:
        return plan_lerobot(group, bk)
    if group == "yam-bimanual":
        from manyworlds.bench.sources_extra import yam

        return yam.plan(n_cand(), bk, round_robin)
    raise KeyError(group)


def plan_path(group: str) -> Path:
    return PLANS / f"{group}.json"


def load_plan(group: str) -> dict:
    return json.loads(plan_path(group).read_text())


def _groups(args) -> list[str]:
    if args.all or not args.group:
        return [g for g in PLANNED]
    return args.group


def cmd_plan(args) -> None:
    bk = bench_keys()
    print(f"bench episode keys: {len(bk)}")
    PLANS.mkdir(parents=True, exist_ok=True)
    for g in _groups(args):
        t0 = time.time()
        try:
            rows = plan_group(g, bk)
        except Exception as e:
            print(f"[plan] {g} FAILED {e!r}\n{traceback.format_exc()[-1500:]}", flush=True)
            continue
        cap = n_cand() if g not in RT_CONFIG and g != "pandaomron" else len(rows)
        rows = rows[:max(cap, n_cand())]
        ids = [r["source_id"] for r in rows]
        assert len(ids) == len(set(ids)), f"{g}: duplicate source ids"
        doc = {"group": g, "description": GROUPS[g], "target": TARGET, "max_s": MAX_S, "pool": POOL_TAG,
               "n_candidates": len(rows), "plan_seconds": round(time.time() - t0, 1), "rows": rows}
        plan_path(g).write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=str))
        print(f"[plan] {g}: {len(rows)} candidates ({doc['plan_seconds']}s)", flush=True)


# --------------------------------------------------------------------------- export (remote node)

def stage_root(group: str) -> Path:
    return STAGE / group


def _patch_max_s() -> None:
    from manyworlds.bench.sources_extra import agibot, lerobot21, oxe, rh20t, table30

    for m in (agibot, lerobot21, oxe, rh20t, table30):
        m.MAX_S = MAX_S


def clip_staged(sd: Path, max_s: float = MAX_S) -> dict | None:
    """Trim a staged source to <= max_s around the first gripper close (video, gt.npz, side npz files)."""
    from manyworlds.bench.sources.common import write_video
    from manyworlds.bench.sources_extra.base import choose_window

    rec = json.loads((sd / "source.json").read_text())
    T, fps = int(rec["num_frames"]), float(rec["fps"])
    L = int(round(max_s * fps))
    if T <= L:
        return None
    with np.load(sd / "gt.npz", allow_pickle=False) as z:
        gt = {k: z[k] for k in z.files}
    closed = gt.get("gripper_closed")
    s, e = choose_window(T, fps, closed if closed is not None and len(closed) == T else None, max_s)
    import imageio.v2 as iio

    rd = iio.get_reader(str(sd / "source.mp4"))
    frames = [f for i, f in enumerate(rd.iter_data()) if s <= i < e]
    rd.close()
    write_video(frames, sd / "source.mp4", fps)
    for name in sorted(p.name for p in sd.glob("*.npz")):
        with np.load(sd / name, allow_pickle=False) as z:
            arr = {k: z[k] for k in z.files}
        out = {k: (v[s:e] if v.ndim >= 1 and len(v) == T and "names" not in k else v) for k, v in arr.items()}
        np.savez_compressed(sd / name, **out)
    rec["num_frames"] = len(frames)
    rec.setdefault("extra", {})["dataset_clip"] = {"start": int(s), "end": int(e), "frames_before": T, "max_s": max_s}
    (sd / "source.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False))
    return rec["extra"]["dataset_clip"]


def _agibot_tar_index(tar: Path) -> dict[str, list[int]]:
    """All episode videos of one AgiBot observations tar (one full header walk, cached and shared by rows)."""
    import os

    from manyworlds.bench.sources_extra.base import index_tar, open_archive

    cache = CACHE / "agibot" / "tar_full_index" / f"{tar.parent.name}_{tar.stem}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    with open_archive(tar) as f:
        idx = index_tar(f, want=lambda n: "/videos/" in n and n.endswith(".mp4"))
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(idx))
    tmp.replace(cache)
    return idx


def export_row(row: dict, group: str) -> str:
    out_root = stage_root(group)
    out_root.mkdir(parents=True, exist_ok=True)
    kind = row["kind"]
    if kind == "robocasa":
        from manyworlds.bench.sources import robocasa as rc

        rc.export_episode(row, CACHE / "robocasa365", out_root, size=480)
    elif kind == "robotwin":
        from manyworlds.bench.sources import robotwin as rt

        rt.source_id = lambda job, cam, _sid=row["source_id"]: _sid   # dataset id (bench ids never reused)
        if not rt.export_job(row, raw_root=STAGE / "robotwin_raw", out_root=out_root):
            raise RuntimeError("robotwin collection failed or infeasible")
    elif kind == "droid":
        from manyworlds.bench.sources import droid

        droid.export_episode(row, out_root)
    elif kind == "robomind2":
        from manyworlds.bench.sources import robomind2

        robomind2.export_episode(row, out_root)
    elif kind == "oxe":
        from manyworlds.bench.sources_extra import oxe

        oxe_patch(row["domain"])
        oxe.export_episode(row, out_root)
    elif kind == "rh20t":
        from manyworlds.bench.sources_extra import rh20t

        rh20t.export_episode(row, out_root)
    elif kind == "agibot":
        from manyworlds.bench.sources_extra import agibot

        agibot.WORK = CACHE / "agibot"
        if "members" not in row:
            # observation tar id ranges overlap, so the episode may sit in any tar whose range covers it
            ep, first = int(row["episode"]), Path(row["tar"])
            tars = [first] + [p for p in sorted(first.parent.glob("*.tar")) if p != first and
                              (m := re.fullmatch(r"(\d+)-(\d+)\.tar", p.name)) and int(m[1]) <= ep <= int(m[2])]
            for tar in tars:
                idx = agibot._locate(tar, ep) if tar == first else \
                    {k: v for k, v in _agibot_tar_index(tar).items() if k.startswith(f"{ep}/videos/")}
                if f"{ep}/videos/head_color.mp4" in idx:
                    break
            else:
                raise FileNotFoundError(f"episode videos absent from {len(tars)} candidate observation tars")
            row = {**row, "tar": str(tar), "members": idx, "cameras": sorted(k.split("/")[-1][:-4] for k in idx)}
        agibot.export_episode(row, out_root)
    elif kind in ("arx5", "aloha", "ur5", "franka") and row.get("exporter") == "table30":
        from manyworlds.bench.sources_extra import table30

        table30.export_episode(row, out_root)
    elif kind == "lerobot":
        from manyworlds.bench.sources_extra import lerobot21

        lerobot21.export_episode(row, out_root)
    elif kind == "yam":
        from manyworlds.bench.sources_extra import yam

        yam.export_episode(row, out_root)
    else:
        raise KeyError(kind)
    sd = out_root / row["source_id"]
    if not (sd / "source.json").exists():
        raise FileNotFoundError(f"exporter wrote no {sd}/source.json")
    clip_staged(sd)
    return row["source_id"]


def cmd_export(args) -> None:
    _patch_max_s()
    LOGS.mkdir(parents=True, exist_ok=True)
    for g in _groups(args):
        rows = load_plan(g)["rows"]
        rows = rows[args.shard::args.num_shards]
        if args.only:
            rows = [r for r in rows if r["source_id"] in set(args.only)]
        log = LOGS / f"export_{g}.shard{args.shard:03d}.jsonl"
        for r in rows:
            sd = stage_root(g) / r["source_id"]
            if args.retry_errors and not (sd / "export_error.json").exists():
                continue
            if not args.overwrite and ((sd / "source.json").exists() or
                                       (sd / "export_error.json").exists() and not args.retry_errors):
                continue
            if r["kind"] == "robotwin" and not (STAGE / "robotwin_raw" / r["job_id"] / "w4_frames.json").exists():
                continue
            t0 = time.time()
            try:
                out = {"source_id": export_row(r, g), "ok": True}
            except Exception as e:
                out = {"source_id": r["source_id"], "ok": False, "error": repr(e)[:300],
                       "trace": traceback.format_exc()[-1500:]}
                sd.mkdir(parents=True, exist_ok=True)
                (sd / "export_error.json").write_text(json.dumps(out, indent=1))
            out["seconds"] = round(time.time() - t0, 1)
            with log.open("a") as f:
                f.write(json.dumps(out) + "\n")
            print(json.dumps({k: v for k, v in out.items() if k != "trace"}), flush=True)


def cmd_collect(args) -> None:
    """RoboTwin re-simulation of the planned published seeds (robotwin-collection env, GPU)."""
    import os
    import sys

    from manyworlds.bench.sources import robotwin as rt

    os.chdir(rt.ROBOTWIN_ROOT)
    sys.path.insert(0, str(rt.ROBOTWIN_ROOT))
    LOGS.mkdir(parents=True, exist_ok=True)
    raw = STAGE / "robotwin_raw"
    jobs = []
    for g in _groups(args):
        if g in RT_CONFIG:
            jobs += [{**r, "_rank": i} for i, r in enumerate(load_plan(g)["rows"][:args.limit or None])]
    # rank interleaves groups so a partial run still covers every embodiment
    jobs = sorted(jobs, key=lambda j: (j["_rank"], stable_hash(j["job_id"])))
    claims = os.environ.get("DATASET_CLAIM_DIR")
    if not claims:
        jobs = jobs[args.shard::args.num_shards]
    log = LOGS / f"collect_robotwin.shard{args.shard:03d}.jsonl"
    for job in jobs:
        d = raw / job["job_id"]
        if (d / "w4_frames.json").exists():
            continue
        if (d / "w4_infeasible.json").exists():
            tried = {t["seed"] for t in json.loads((d / "w4_infeasible.json").read_text())["tried"]}
            if set(job["seeds"]) <= tried or None in tried:
                continue
        if claims:
            try:
                os.makedirs(os.path.join(claims, job["job_id"]))
            except FileExistsError:
                continue
        t0 = time.time()
        try:
            res = rt.run_job(job, raw_root=raw)
            row = {"job_id": job["job_id"], "ok": bool(res.get("ok")), "seed": res.get("seed"),
                   "n_frames": res.get("n_frames")}
        except (Exception, rt.JobTimeout) as e:
            row = {"job_id": job["job_id"], "ok": False, "error": repr(e)[:300], "trace": traceback.format_exc()[-1500:]}
        row["seconds"] = round(time.time() - t0, 1)
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: v for k, v in row.items() if k != "trace"}), flush=True)


def cmd_dump(args) -> None:
    """OXE RLDS -> clip cache (openx env, TensorFlow)."""
    from manyworlds.bench.sources_extra import oxe as O

    for g in _groups(args):
        if g in OXE_DS and OXE_DS[g] != "oxe_bridge":
            oxe_patch(OXE_DS[g])
            O.dump(OXE_DS[g])


# --------------------------------------------------------------------------- finalize + manifest

def manifest_row(rec: dict, row: dict, group: str) -> dict:
    e = rec.get("extra", {})
    return {"source_id": rec["source_id"], "group": group, "source": rec["domain"], "embodiment": rec["embodiment"],
            "camera": rec["camera"], "num_frames": rec["num_frames"], "fps": rec["fps"],
            "width": rec["width"], "height": rec["height"], "task": rec.get("task"),
            "task_sentence": rec.get("task_sentence"), "interaction_type": rec.get("interaction_type"),
            "sim_real": "sim" if row.get("sim") else "real", "gt_kind": rec["gt_kind"],
            "episode_key": e.get("episode_key") or row.get("published_episode") or f"{row.get('task')}/{row.get('episode')}",
            "raw_episode": row.get("raw_episode"), "license_non_commercial": bool(e.get("license_non_commercial")),
            "gt_pending": e.get("gt_pending", []), "video_path": rec["video_path"], "gt_path": rec["gt_path"]}


def _rt_actual_episode(row: dict) -> dict:
    """Point a RoboTwin row at the published episode whose seed actually replayed."""
    seed = json.loads((STAGE / "robotwin_raw" / row["job_id"] / "w4_frames.json").read_text()).get("seed")
    pub = row.get("seed_episodes", {}).get(str(seed), row["published_episode"])
    task, sub, ep = pub.split("/")
    from manyworlds.bench.sources import robotwin as rt

    return {**row, "published_episode": pub, "replayed_seed": seed,
            "raw_episode": str(rt.UNPACKED / task / sub / "data" / f"{ep}.hdf5")}


def cmd_finalize(args) -> None:
    from manyworlds.bench.sources.common import materialize

    SOURCES.mkdir(parents=True, exist_ok=True)
    groups = _groups(args)
    old = []
    if MANIFEST.exists():
        old = [json.loads(l) for l in MANIFEST.read_text().splitlines() if l.strip()]
    keep = [m for m in old if m["group"] not in groups]
    new, summary = [], {}
    for g in groups:
        if not plan_path(g).exists():
            continue
        doc = load_plan(g)
        n_ok, n_err, n_todo, used = 0, 0, 0, set()
        for r in doc["rows"]:
            sd = stage_root(g) / r["source_id"]
            if r["kind"] == "robotwin" and (sd / "source.json").exists():
                r = _rt_actual_episode(r)
                if r["published_episode"] in used:
                    continue
                used.add(r["published_episode"])
            if (sd / "source.json").exists() and n_ok < doc["target"]:
                dst = materialize(sd, "broad", extra={"source_set": POOL_TAG, "dataset_group": g,
                                                      "dataset_raw_episode": r.get("raw_episode")}, root=SOURCES)
                rec = json.loads((dst / "source.json").read_text())
                new.append(manifest_row(rec, r, g))
                n_ok += 1
            elif (sd / "export_error.json").exists():
                n_err += 1
            elif not (sd / "source.json").exists():
                n_todo += 1
        summary[g] = {"published": n_ok, "target": doc["target"], "export_errors": n_err, "not_exported": n_todo,
                      "candidates": len(doc["rows"])}
        print(g, summary[g], flush=True)
    MANIFEST.write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in keep + new))
    (DATASET_OUT / "finalize_summary.json").write_text(json.dumps(summary, indent=1))


def cmd_pseudo_prep(args) -> None:
    """Real-robot manifest rows with pending GT -> pseudo_gt_ids.txt + pseudo_gt_phrases.json (target object)."""
    from manyworlds.dataset_sources import phrases

    rows = [json.loads(l) for l in MANIFEST.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r["sim_real"] == "real" and r["gt_pending"]]
    if args.group:
        rows = [r for r in rows if r["group"] in set(args.group)]
    ph = phrases.build(rows)
    (DATASET_OUT / "pseudo_gt_phrase_audit.json").write_text(json.dumps(ph, indent=1, ensure_ascii=False))
    (DATASET_OUT / "pseudo_gt_phrases.json").write_text(
        json.dumps({k: v["phrase"] for k, v in ph.items() if v["phrase"]}, indent=1, ensure_ascii=False))
    (DATASET_OUT / "pseudo_gt_ids.txt").write_text("".join(r["source_id"] + "\n" for r in rows))
    print(f"{len(rows)} ids; phrase sources", dict(Counter(v["from"] for v in ph.values())))


PRODUCTION_QUALITY = {"good", "partial"}


def cmd_report(args) -> None:
    """Per-source pseudo-GT verdict into the manifest (pseudo_gt_quality, production) + per-group summary.
    robot_fail / build error / not built -> production False; sim sources keep their exact GT."""
    rows = [json.loads(l) for l in MANIFEST.read_text().splitlines() if l.strip()]
    summary: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        d = PSEUDO / r["source_id"]
        if r["sim_real"] == "sim" or not r["gt_pending"]:
            q = "sim_exact" if r["sim_real"] == "sim" else "no_pending"
        elif (d / "pseudo_gt.json").exists():
            q = json.loads((d / "pseudo_gt.json").read_text())["quality"]
        elif (d / "build_error.json").exists():
            q = "build_error"
        else:
            q = "not_built"
        r["pseudo_gt_quality"] = q
        r["production"] = q in PRODUCTION_QUALITY | {"sim_exact", "no_pending"}
        r["pseudo_gt_dir"] = str(d) if r["sim_real"] == "real" else None
        live = json.loads((SOURCES / r["source_id"] / "source.json").read_text())   # after `bench_pseudo_gt.py apply`
        r["gt_path"], r["gt_pending_live"] = live["gt_path"], live["extra"].get("gt_pending", [])
        summary[r["group"]][q] += 1
        summary[r["group"]]["production"] += r["production"]
    MANIFEST.write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in rows))
    (DATASET_OUT / "pseudo_gt_summary.json").write_text(json.dumps(summary, indent=1))
    for g, c in summary.items():
        print(f"{g:16s}", dict(c))


def cmd_status(args) -> None:
    for g in _groups(args):
        if not plan_path(g).exists():
            print(g, "no plan")
            continue
        doc = load_plan(g)
        ok = sum((stage_root(g) / r["source_id"] / "source.json").exists() for r in doc["rows"])
        err = sum((stage_root(g) / r["source_id"] / "export_error.json").exists() for r in doc["rows"])
        print(f"{g:16s} cand {len(doc['rows']):4d}  staged {ok:4d}  errors {err:4d}  target {doc['target']}")
