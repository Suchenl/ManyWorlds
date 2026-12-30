#!/usr/bin/env python
"""Run every RoboCasa reference-video shard (scripts/bench_render_reference.py) on THIS node
with a bounded worker pool. Resumable: shards whose manifest part exists are skipped.

Run on a render node only, detached, e.g.:
  tgpu --ip <ip from ssh_tunnel/nodes.tsv> bash -lc 'cd <repo> && setsid nohup <anchordream-robocasa python> \
      scripts/bench_render_reference_launch.py --workers 48 > outputs/bench/reference/logs/launch.log 2>&1 &'
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.reference.spec import (  # noqa: E402
    SOURCES_CONFIG, camera_short, enumerate_specs, load_variants_config)

OUT = REPO / "outputs" / "bench" / "reference"
MESA = os.path.expandvars("${MANYWORLDS_TOOLS}/osmesa")


def shards(neg_per_chunk: int, source_set: str) -> list[dict]:
    cfg = load_variants_config()
    srcs = json.loads(SOURCES_CONFIG.read_text())[source_set]
    jobs = []
    for i, s in enumerate(srcs["sources"]):
        sid = s.get("source_id") or f"robocasa_{s['task']}_{s['demo']}"
        for cam in (srcs["cameras"]["third_person"], srcs["cameras"]["wrist"]):
            fixed = cam != srcs["cameras"]["wrist"]
            edited = cfg["edited_negatives"]["enabled"] and cam in cfg["edited_negatives"]["cameras"]
            specs = enumerate_specs(sid, cam, cfg, fixed_camera=fixed, articulated=s["interaction_type"] != "pick_place",
                                    edited_negatives=edited)
            by_edit: dict[str, int] = {}
            for sp in specs:
                by_edit[sp.edit_id] = by_edit.get(sp.edit_id, 0) + (sp.perturbation is not None)
            for edit, n_neg in by_edit.items():
                n = max(1, -(-n_neg // neg_per_chunk))
                for c in range(n):
                    name = f"{sid}__{camera_short(cam)}__{edit}__c{c}of{n}"
                    jobs.append({"name": name, "cost": s["steps"] * (2 + n_neg / n),
                                 "args": ["--source-set", source_set, "--source-index", str(i), "--camera", cam, "--edit", edit,
                                          "--chunk", str(c), "--num-chunks", str(n)]})
    return sorted(jobs, key=lambda j: -j["cost"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--threads", type=int, default=2, help="llvmpipe threads per worker")
    ap.add_argument("--neg-per-chunk", type=int, default=5)
    ap.add_argument("--source-set", default="robocasa", help="top-level key of configs/bench/reference_sources.json")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force-regex", default="", help="re-render (overwrite) shards whose name matches, even if done")
    ap.add_argument("--only-regex", default="", help="restrict to shards whose name matches")
    args = ap.parse_args()
    jobs = shards(args.neg_per_chunk, args.source_set)
    if args.only_regex:
        jobs = [j for j in jobs if re.search(args.only_regex, j["name"])]
    todo = [j for j in jobs if not (OUT / "manifest_parts" / f"{j['name']}.jsonl").exists()
            or (args.force_regex and re.search(args.force_regex, j["name"]))]
    print(json.dumps({"shards": len(jobs), "todo": len(todo)}), flush=True)
    if args.dry_run:
        for j in todo:
            print(j["name"])
        return 0
    python = json.loads(SOURCES_CONFIG.read_text())[args.source_set].get("python", sys.executable)
    env = dict(os.environ, LD_LIBRARY_PATH=f"{MESA}/lib", __EGL_VENDOR_LIBRARY_DIRS=f"{MESA}/share/glvnd/egl_vendor.d",
               EGL_PLATFORM="surfaceless", MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", LP_NUM_THREADS=str(args.threads),
               OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1", PYTHONPATH=str(REPO / "src"))
    subprocess.check_call([python, "-c", "import sys; sys.path.insert(0, 'scripts'); import bench_render_reference as B; "
                           "B.R.texture_stats(B.texture_stats_path())"], env=env, cwd=str(REPO))
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def run(j: dict) -> tuple[str, int]:
        with open(logs / f"{j['name']}.log", "w") as fh:
            rc = subprocess.call([python, str(REPO / "scripts" / "bench_render_reference.py"), *j["args"]],
                                 stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(REPO))
        print(json.dumps({"done": j["name"], "rc": rc, "elapsed_s": round(time.time() - t0)}), flush=True)
        return j["name"], rc

    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(run, todo))
    bad = [n for n, rc in results if rc != 0]
    print(json.dumps({"finished": len(results), "failed": bad, "elapsed_s": round(time.time() - t0)}), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
