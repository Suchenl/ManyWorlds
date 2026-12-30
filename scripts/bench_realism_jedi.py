#!/usr/bin/env python
"""JEDi anchors and per-model set distances (V-JEPA 2.1 features, reference = real pool).

Anchors (written to outputs/bench/realism_sets/_anchors.json):
  real_half_vs_half  JEDi between random halves of the real reference pool (noise floor)
  sim_pool           real reference vs simulator renders of the pool (per simulator and pooled)
  source_sim         real reference vs the benchmark's source simulator videos (if --source-features given)
Per model: --model NAME --features gen.npz -> outputs/bench/realism_sets/NAME.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.realism import jedi as J  # noqa: E402
from manyworlds.bench.realism.pool import load_pool  # noqa: E402
from manyworlds.bench.realism.scoring import realism_set_path, write_set  # noqa: E402


def load_ref(pool_path: str, feat_path: str):
    entries, _ = load_pool(pool_path)
    by_id = {e.id: e for e in entries}
    f = np.load(feat_path)
    ids = [str(i) for i in f["ids"]]
    v = f["vjepa"]
    ents = [by_id.get(i) for i in ids]
    return ents, v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(REPO / "configs/bench/realism_pool.json"))
    ap.add_argument("--pool-features", default=str(REPO / "outputs/bench/realism_cache/features/pool.npz"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--features", default=None, help="npz with vjepa features of the model's generated videos")
    ap.add_argument("--source-features", default=None, help="npz with vjepa features of the benchmark source sim videos")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    ents, v = load_ref(args.pool, args.pool_features)
    real = np.array([e is not None and e.label == 1 for e in ents])
    sim = np.array([e is not None and e.label == 0 for e in ents])
    ref = v[real]
    if args.model:
        g = np.load(args.features)
        payload = {"model": args.model, "reference": "realism pool, all real entries", "feature": "vjepa2_1_vitl mean tokens",
                   **J.jedi_bootstrap(ref, g["vjepa"], n_boot=args.n_boot)}
        print(json.dumps(payload, indent=1))
        write_set(args.model, payload)
        return
    anchors = {"real_half_vs_half": J.split_half(ref),
               "sim_pool_all": J.jedi_bootstrap(ref, v[sim], n_boot=args.n_boot)}
    for s in sorted({e.simulator for e in ents if e is not None and e.label == 0}):
        m = np.array([e is not None and e.simulator == s for e in ents])
        anchors[f"sim_pool/{s}"] = J.jedi_bootstrap(ref, v[m], n_boot=args.n_boot)
    for s in sorted({e.source for e in ents if e is not None and e.label == 1}):
        m = np.array([e is not None and e.source == s for e in ents])
        rest = real & ~m
        anchors[f"real_leave_source/{s}"] = J.jedi_bootstrap(v[rest], v[m], n_boot=args.n_boot)
    if args.source_features:
        anchors["source_sim"] = J.jedi_bootstrap(ref, np.load(args.source_features)["vjepa"], n_boot=args.n_boot)
    anchors["note"] = "Biased MMD^2 x100 depends on set size; compare models at equal n. real_half_vs_half is the noise floor."
    out = realism_set_path("_anchors")
    write_set("_anchors", anchors)
    print(json.dumps(anchors, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
