#!/usr/bin/env python
"""Train + validate + freeze the p_real probe (DINOv3 CLS, l2 logistic regression).

Writes outputs/bench/realism_models/p_real_probe.json (frozen probe, fit on split=train only) and
outputs/bench/realism_models/p_real_report.json (holdout AUROC, leave-one-embodiment/simulator/real-source-out).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.realism import probe as PR  # noqa: E402
from manyworlds.bench.realism.pool import load_pool  # noqa: E402

MODELS = REPO / "outputs/bench/realism_models"


def cv_group(e) -> str:
    k = e.episode_key.split("/")
    if e.source == "robocasa365":
        return f"{e.source}/{k[2] if len(k) > 2 else k[0]}"
    if e.source in ("robotwin2", "robomind2", "libero", "agibot_world"):
        return f"{e.source}/{k[0] if e.source != 'libero' else k[1]}"
    if e.source == "bridge_v2":
        return f"{e.source}/{k[0]}"
    return f"{e.source}/{e.episode_key}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(REPO / "configs/bench/realism_pool.json"))
    ap.add_argument("--features", default=str(REPO / "outputs/bench/realism_cache/features/pool.npz"))
    ap.add_argument("--out-dir", default=str(MODELS))
    args = ap.parse_args()

    entries, _ = load_pool(args.pool)
    by_id = {e.id: e for e in entries}
    f = np.load(args.features, allow_pickle=False)
    keep = [i for i, eid in enumerate(f["ids"]) if str(eid) in by_id]
    ents = [by_id[str(f["ids"][i])] for i in keep]
    x = PR.pool_features(f["dino"][keep].astype(np.float32))
    y = np.array([e.label for e in ents])
    split = np.array([e.split for e in ents])
    bal = [(e.label, e.embodiment_family, e.scene_type) for e in ents]
    w = PR.group_weights(y, bal)
    tr = split == "train"

    C, cv = PR.select_C(x[tr], y[tr], PR.group_weights(y[tr], [bal[i] for i in np.where(tr)[0]]),
                        [cv_group(ents[i]) for i in np.where(tr)[0]])
    probe = PR.fit(x[tr], y[tr], PR.group_weights(y[tr], [bal[i] for i in np.where(tr)[0]]), C,
                   meta={"feature": "dinov3_vitl16 pooler_output, mean of 16 uniform frames, canonical video",
                         "label": "1=real", "n_train": int(tr.sum()), "pool": str(args.pool)})
    ho = ~tr
    s_ho = probe.decision(x[ho])
    per_source_ho = {}
    tag = [e.source + (f"/{e.extra['condition']}" if e.extra.get("condition") else "") for e in ents]
    for src in sorted(set(tag)):
        m = np.array([t == src for t in tag]) & ho
        if m.any():
            per_source_ho[src] = {"n": int(m.sum()), "mean_p_real": float(probe.p_real(x[m]).mean()),
                                  "acc_at_0.5": float(((probe.decision(x[m]) > 0).astype(int) == y[m]).mean())}
    report = {
        "C": C, "cv_auroc_by_C": cv,
        "n": {"train": int(tr.sum()), "holdout": int(ho.sum()), "real": int(y.sum()), "sim": int((1 - y).sum())},
        "holdout_auroc": PR.auroc(y[ho], s_ho),
        "holdout_per_source": per_source_ho,
        "leave_one_embodiment_out": PR.leave_one_out(x, y, [e.embodiment for e in ents], split, w, C, groups=bal),
        "leave_one_simulator_out": PR.leave_one_out(x, y, [e.simulator for e in ents], split, w, C, groups=bal),
        "leave_one_real_source_out": PR.leave_one_out(x, y, [e.source if e.label == 1 else None for e in ents], split, w, C, groups=bal),
    }
    out = Path(args.out_dir)
    probe.save(out / "p_real_probe.json")
    (out / "p_real_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("C", "n", "holdout_auroc")}, indent=1))
    for k in ("leave_one_embodiment_out", "leave_one_simulator_out", "leave_one_real_source_out"):
        print(k)
        for v, r in report[k].items():
            print(f"  {v:24s} n={r['n_heldout']:4d} cls={r['class']} auroc={r['auroc']} acc={r['acc_heldout_at_0.5']:.3f} p_real={r['mean_p_real_heldout']:.3f}")


if __name__ == "__main__":
    main()
