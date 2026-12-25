#!/usr/bin/env python3
"""Source-level release predictor (production profile gen_v2, docs/new_sources_plan.md).

Logistic regression of the v11 release outcome of every picked unit on 5 cheap source features read from the
pseudo-GT summary (no video decode): robot mask median area (log), robot mask temporal IoU, clip duration (s),
pseudo-GT quality partial (vs good), bimanual. Fitted on the v1 pool (main + v3 units, gate_v11_all_v3.jsonl),
evaluated leave-one-group-out (AUC), then applied to a new pool: sources whose predicted release rate is below
--min-rate are skipped, but never more than --max-drop of any one group (no embodiment is removed).

    python scripts/dataset/source_predictor.py fit   [--out <W>/newsrc/predictor.json]
    python scripts/dataset/source_predictor.py apply --pool <W>/newsrc/dataset [--min-rate 0.4 --max-drop 0.15]
"""

from __future__ import annotations
import os

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
V1 = REPO / "outputs" / "dataset"
GATE = Path(os.path.expandvars("${MANYWORLDS_OUTPUT}/prod/tmp/gate_v11_all_v3.jsonl"))
OUT = Path(os.path.expandvars("${MANYWORLDS_OUTPUT}/newsrc/predictor.json"))
FEATS = ("log_robot_area", "robot_tiou", "duration_s", "quality_partial", "bimanual")


def features(pool: Path, row: dict) -> list[float] | None:
    p = pool / "pseudo_gt" / row["source_id"] / "pseudo_gt.json"
    if not p.exists():
        return None
    g = json.loads(p.read_text())
    st = (g.get("robot") or {}).get("stats") or {}
    area, tiou = st.get("area_median"), st.get("temporal_iou_median")
    if not (isinstance(area, (int, float)) and isinstance(tiou, (int, float))):
        return None
    return [math.log(max(area, 1e-3)), float(tiou), row["num_frames"] / max(1e-6, float(row["fps"])),
            float(g.get("quality") == "partial"), float(bool(g.get("bimanual")))]


def fit_lr(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float = 1.0, iters: int = 50) -> np.ndarray:
    Xb = np.c_[np.ones(len(X)), X]
    b = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xb @ b))
        g = Xb.T @ (w * (p - y)) + l2 * np.r_[0, b[1:]]
        H = (Xb * (w * p * (1 - p))[:, None]).T @ Xb + l2 * np.diag(np.r_[0, np.ones(len(b) - 1)])
        b -= np.linalg.solve(H, g)
    return b


def auc(s: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(s)
    s, y, w = s[o], y[o], w[o]
    pos, neg = (w * y).sum(), (w * (1 - y)).sum()
    cum_neg = np.cumsum(w * (1 - y))
    return float(((w * y) * (cum_neg - w * (1 - y) / 2)).sum() / max(1e-9, pos * neg))


def cmd_fit(a) -> None:
    rows = {json.loads(l)["source_id"]: json.loads(l) for l in (V1 / "sources_manifest.jsonl").read_text().splitlines()}
    acc = defaultdict(lambda: [0, 0])
    for l in GATE.read_text().splitlines():
        d = json.loads(l)
        sid = d["unit"].split("__")[0]
        acc[sid][0] += d["status"] == "accepted"
        acc[sid][1] += 1
    X, Y, Wt, G = [], [], [], []
    for sid, (k, n) in acc.items():
        r = rows.get(sid)
        if not r or r["sim_real"] != "real":
            continue
        f = features(V1, r)
        if f is None:
            continue
        # binomial outcome as two weighted rows (released / rejected)
        X += [f, f]
        Y += [1, 0]
        Wt += [k, n - k]
        G += [r["group"], r["group"]]
    X, Y, Wt, G = np.array(X), np.array(Y, float), np.array(Wt, float), np.array(G)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    lo = {}
    s_all = np.zeros(len(Y))
    for g in sorted(set(G)):
        m = G == g
        b = fit_lr(Z[~m], Y[~m], Wt[~m])
        s_all[m] = np.c_[np.ones(m.sum()), Z[m]] @ b
        lo[g] = auc(s_all[m], Y[m], Wt[m])
    b = fit_lr(Z, Y, Wt)
    pred = 1 / (1 + np.exp(-(np.c_[np.ones(len(Z)), Z] @ b)))
    src_rate = pred[::2]
    tru = Wt[::2] / (Wt[::2] + Wt[1::2])
    n_u = Wt[::2] + Wt[1::2]
    sim = {}
    for thr in (0.4, 0.45, 0.5, 0.55):
        keep = src_rate >= thr
        sim[str(thr)] = {"sources_dropped": int((~keep).sum()), "of": int(len(keep)),
                         "release_rate_kept": round(float((tru * n_u)[keep].sum() / n_u[keep].sum()), 4),
                         "release_rate_all": round(float((tru * n_u).sum() / n_u.sum()), 4),
                         "release_rate_dropped": round(float((tru * n_u)[~keep].sum() / max(1, n_u[~keep].sum())), 4)}
    doc = {"features": FEATS, "mean": mu.tolist(), "sd": sd.tolist(), "coef": b.tolist(),
           "sources": int(len(src_rate)), "pooled_auc_in_sample": auc(s_all, Y, Wt),
           "leave_one_group_out_auc": lo, "threshold_sim": sim, "gate": str(GATE)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: doc[k] for k in ("coef", "pooled_auc_in_sample", "threshold_sim")}, indent=1))
    print("LOGO AUC", {k: round(v, 3) for k, v in lo.items()})


def cmd_apply(a) -> None:
    doc = json.loads(Path(a.model).read_text())
    mu, sd, b = map(np.array, (doc["mean"], doc["sd"], doc["coef"]))
    pool = Path(a.pool)
    man = [json.loads(l) for l in (pool / "sources_manifest.jsonl").read_text().splitlines() if l.strip()]
    by = defaultdict(list)
    for r in man:
        f = features(pool, r)
        p = None if f is None else float(1 / (1 + np.exp(-(b[0] + ((np.array(f) - mu) / sd) @ b[1:]))))
        by[r["group"]].append((r["source_id"], p))
    out, summ = {}, {}
    for g, items in by.items():
        scored = sorted([x for x in items if x[1] is not None], key=lambda x: x[1])
        cap = int(a.max_drop * len(items))
        drop = {s for s, p in scored if p < a.min_rate}
        drop = set([s for s, _ in scored if s in drop][:cap])
        for s, p in items:
            out[s] = {"pred_release": p, "skip": s in drop}
        summ[g] = {"sources": len(items), "scored": len(scored), "dropped": len(drop),
                   "mean_pred": round(float(np.mean([p for _, p in scored])), 3) if scored else None}
    (pool / "source_predictor.json").write_text(json.dumps({"summary": summ, "sources": out}, indent=1))
    print(json.dumps(summ, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fit", "apply"])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--model", default=str(OUT))
    ap.add_argument("--pool", default=None)
    ap.add_argument("--min-rate", type=float, default=0.4)
    ap.add_argument("--max-drop", type=float, default=0.15)
    a = ap.parse_args()
    (cmd_fit if a.cmd == "fit" else cmd_apply)(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
