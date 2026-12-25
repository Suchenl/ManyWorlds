#!/usr/bin/env python
"""Pick and freeze the p_auth detector: AUROC of each candidate on held-out real robot videos (pool split=holdout,
label 1) vs out-of-comparison generated robot videos (scripts/bench_realism_gen_contrast.py), all canonicalised.
Remote GPU only. Writes outputs/bench/realism_models/p_auth_detector.json (choice) + p_auth_selection.json (table).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.realism import detectors as D  # noqa: E402
from manyworlds.bench.realism.pool import load_pool  # noqa: E402
from manyworlds.bench.realism.preprocess import CACHE  # noqa: E402
from manyworlds.bench.realism.probe import auroc  # noqa: E402

MODELS = REPO / "outputs/bench/realism_models"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(REPO / "configs/bench/realism_pool.json"))
    ap.add_argument("--pool-canon", default=str(CACHE.parent / "pool_canon.jsonl"))
    ap.add_argument("--fake-canon", nargs="+", required=True, help="canon manifests of generated contrast videos")
    ap.add_argument("--fake-meta", nargs="*", default=[], help="generation manifests (for per-generator breakdown)")
    ap.add_argument("--detectors", nargs="+", default=["effort", "univfd", "npr"])
    ap.add_argument("--no-freeze", action="store_true")
    ap.add_argument("--spec", choices=["canon", "forensic"], default="canon",
                    help="forensic: decode the 256px detector-side canonical videos at native size")
    ap.add_argument("--out-tag", default="", help="suffix for p_auth_selection<tag>.json")
    args = ap.parse_args()

    entries, _ = load_pool(args.pool)
    real_ids = {e.id: e for e in entries if e.label == 1 and e.split == "holdout"}
    canon = {r["id"]: r["canon"] for r in map(json.loads, Path(args.pool_canon).read_text().splitlines()) if r.get("ok")}
    real = [(i, canon[i], real_ids[i].source) for i in sorted(real_ids) if i in canon]
    gen_of = {}
    for m in args.fake_meta:
        for line in Path(m).read_text().splitlines():
            r = json.loads(line)
            gen_of[r["id"]] = r["generator"]
    fake = []
    for m in args.fake_canon:
        for line in Path(m).read_text().splitlines():
            r = json.loads(line)
            if r.get("ok"):
                fake.append((r["id"], r["canon"], gen_of.get(r["id"], r["id"].split("/")[0])))
    items = [(i, p, 0, g) for i, p, g in real] + [(i, p, 1, g) for i, p, g in fake]
    y = np.array([t[2] for t in items])
    table, per_video = {}, {}
    for name in args.detectors:
        try:
            det = D.build(name)
            if args.spec == "forensic":
                det.decode_size = 0
        except Exception as e:  # noqa: BLE001
            table[name] = {"status": "unavailable", "error": f"{type(e).__name__}: {e}"}
            print(name, "unavailable:", e, flush=True)
            continue
        t0 = time.time()
        s = np.array([det.video(p)["p_fake"] for _, p, _, _ in items])
        res = {"status": "ok", "auroc": auroc(y, s), "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
               "mean_p_fake_real": float(s[y == 0].mean()), "mean_p_fake_gen": float(s[y == 1].mean()),
               "seconds": time.time() - t0, "per_generator": {}, "per_real_source": {}}
        if hasattr(det, "ckpt"):
            res["ckpt"] = det.ckpt
        for g in sorted({t[3] for t in items if t[2] == 1}):
            m = np.array([(t[2] == 0) or (t[3] == g) for t in items])
            res["per_generator"][g] = auroc(y[m], s[m])
        for src in sorted({t[3] for t in items if t[2] == 0}):
            m = np.array([(t[2] == 1) or (t[3] == src) for t in items])
            res["per_real_source"][src] = auroc(y[m], s[m])
        table[name] = res
        per_video[name] = {t[0]: float(v) for t, v in zip(items, s)}
        print(name, json.dumps({k: res[k] for k in ("auroc", "mean_p_fake_real", "mean_p_fake_gen")}), flush=True)
        del det
    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / f"p_auth_selection{args.out_tag}.json").write_text(json.dumps({"table": table, "per_video_p_fake": per_video}, indent=1))
    ok = {k: v for k, v in table.items() if v.get("status") == "ok" and v.get("auroc") is not None}
    if ok and not args.no_freeze:
        best = max(ok, key=lambda k: ok[k]["auroc"])
        choice = {"detector": best, "auroc": ok[best]["auroc"], "ckpt": ok[best].get("ckpt"),
                  "candidates": {k: v.get("auroc") for k, v in table.items()},
                  "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "note": "p_auth = 1 - mean fake prob over 16 uniform frames of the canonical video"}
        (MODELS / "p_auth_detector.json").write_text(json.dumps(choice, indent=1))
        print("frozen:", choice)


if __name__ == "__main__":
    main()
