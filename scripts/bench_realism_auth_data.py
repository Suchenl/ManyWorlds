#!/usr/bin/env python
"""Video lists for training / evaluating the p_auth head. Run remotely (zip extraction is IO-heavy).

general (primary detector; general-domain only, no model from our comparison, no Wan family):
  * AIGVDBench open-source generators (downloaded subset, Wan2.1 excluded) vs their paired real OpenVid-HD clips.
    Official Split/{train,test}.jsonl ids decide train vs test; fakes are extracted per id from the zips.
  * VideoFeedback (VideoScore): 11 older T2V/I2V generators vs Panda-70M / DiDeMo real clips (train/test given).
robot (optional variant; reported separately):
  * real: realism-pool real entries, split=train (never eval-reserved);
  * fake: scripts/bench_realism_gen_contrast.py --split train (CogVideoX1.5-I2V, LTX-2-I2V, first frames from
    the same split).
Evaluation on robots always uses split=holdout reals vs outputs/bench/realism_contrast (Wan2.2, never trained on).
Rows: {id, path | locator, native_fps, label (1 = generated), generator, domain, split}.
"""

from __future__ import annotations
import os

import argparse
import glob
import json
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.realism.pool import load_pool, unit_hash  # noqa: E402

DS = Path(os.path.expandvars("${MANYWORLDS_DATA}"))
AIGVD = DS / "AIGVDBench"
OPENVID = DS / "OpenVid-1M/OpenVidHD_data"
VF = DS / "VideoFeedback"
OUT = REPO / "outputs/bench/realism_auth"
EXTRACT = REPO / "outputs/bench/realism_cache/aigvd_extract"
EXCLUDE = ("wan",)  # Wan-family generators never enter training (VACE / Animate are Wan-based)


def _pick(ids, n, salt):
    return sorted(ids, key=lambda i: unit_hash("auth", i, salt=salt))[:n]


def aigvd_rows(n_train: int, n_test: int) -> list[dict]:
    split_ids = {s: [json.loads(x)["Video_id"] for x in open(AIGVD / f"Split/{s}.jsonl")] for s in ("train", "test")}
    rows = []
    zips = sorted(glob.glob(str(AIGVD / "AIGVDBench/OpenSource/*/*.zip")))
    for z in zips:
        task, name = Path(z).parent.name, Path(z).stem
        gen = f"aigvd_{name.lower().replace('.', '_')}_{task.lower()}"
        if any(x in gen for x in EXCLUDE):
            continue
        with zipfile.ZipFile(z) as zf:
            members = {Path(m).name: m for m in zf.namelist() if m.endswith(".mp4")}
            for split, n in (("train", n_train), ("test", n_test)):
                ids = [i for i in split_ids[split] if i in members]
                for vid in _pick(ids, n, gen + split):
                    dst = EXTRACT / gen / vid
                    if not dst.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(zf.read(members[vid]))
                    rows.append({"id": f"{gen}/{vid}", "path": str(dst), "label": 1, "generator": gen,
                                 "domain": "general", "split": split})
        print(gen, sum(r["generator"] == gen for r in rows), flush=True)
    return rows


def openvid_rows(n_train: int, n_test: int) -> list[dict]:
    rows = []
    for split, n in (("train", n_train), ("test", n_test)):
        ids = [json.loads(x)["Video_id"] for x in open(AIGVD / f"Split/{split}.jsonl")]
        for vid in _pick([i for i in ids if (OPENVID / i).exists()], n, "openvid" + split):
            rows.append({"id": f"openvid/{vid}", "path": str(OPENVID / vid), "label": 0, "generator": "real_openvid",
                         "domain": "general", "split": split})
    return rows


def videofeedback_rows(n_per_gen: int, n_real: int) -> list[dict]:
    rows = []
    for split in ("train", "test"):
        for kind, sub, lab in (("annotated", "videos_annotated", 1), ("real", "videos_real", 0)):
            data = json.load(open(VF / split / f"data_{kind}.json"))
            by_gen: dict[str, list] = {}
            for x in data:
                g = x["video link"].split("/")[-2]
                p = VF / kind / f"{sub}_{split}" / f"{x['id']}.mp4"
                if p.exists():
                    by_gen.setdefault(g, []).append(str(p))
            for g, paths in sorted(by_gen.items()):
                n = (n_per_gen if lab else n_real) if split == "train" else 10**9
                for p in _pick(paths, n, g + split):
                    rows.append({"id": f"vf_{g}/{Path(p).stem}", "path": p, "label": lab,
                                 "generator": (f"vf_{g}" if lab else f"real_vf_{g.replace('real_', '')}"),
                                 "domain": "general", "split": split})
    return rows


def robot_rows(pool: str) -> list[dict]:
    entries, _ = load_pool(pool)
    rows = [{"id": e.id, "locator": e.locator, "native_fps": e.native_fps, "label": 0, "generator": f"real_{e.source}",
             "domain": "robot", "split": e.split} for e in entries if e.label == 1]
    for split, root in (("train", "realism_contrast_train"), ("holdout", "realism_contrast")):
        for m in sorted(glob.glob(str(REPO / f"outputs/bench/{root}/*/manifest.shard*.jsonl"))):
            for x in map(json.loads, open(m)):
                if Path(x["path"]).exists():
                    rows.append({"id": x["id"], "path": x["path"], "label": 1, "generator": x["generator"],
                                 "domain": "robot", "split": split, "source": x["source"]})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(REPO / "configs/bench/realism_pool.json"))
    ap.add_argument("--aigvd-train", type=int, default=600)
    ap.add_argument("--aigvd-test", type=int, default=150)
    ap.add_argument("--openvid-train", type=int, default=4000)
    ap.add_argument("--openvid-test", type=int, default=1000)
    ap.add_argument("--vf-per-gen", type=int, default=250)
    ap.add_argument("--vf-real", type=int, default=1200)
    ap.add_argument("--only", choices=["general", "robot"], default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.only != "robot":
        rows = (aigvd_rows(args.aigvd_train, args.aigvd_test) + openvid_rows(args.openvid_train, args.openvid_test)
                + videofeedback_rows(args.vf_per_gen, args.vf_real))
        (OUT / "general.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print("general", len(rows))
    if args.only != "general":
        rows = robot_rows(args.pool)
        (OUT / "robot.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print("robot", len(rows))


if __name__ == "__main__":
    main()
