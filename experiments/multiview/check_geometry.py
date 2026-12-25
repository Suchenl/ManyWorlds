#!/usr/bin/env python
"""Sanity-check GT cross-view correspondences: valid fraction and source photometric L1 per view pair."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.multiview import geometry as G  # noqa: E402
from manyworlds.multiview.data import DATA, list_episodes, load_meta, load_view  # noqa: E402

for ep in list_episodes(DATA):
    if len(sys.argv) > 1 and not any(s in ep.name for s in sys.argv[1:]):
        continue
    meta = load_meta(ep)
    V = {v: load_view(ep, v) for v in meta["views"]}
    t = meta["num_frames"] // 2
    row = []
    for a in meta["views"]:
        for b in meta["views"]:
            if a == b:
                continue
            mx, my, ok = G.correspond(V[a], V[b], t)
            w = G.warp(V[b]["rgb"][t], mx, my, ok)
            l1 = float(np.abs(w[ok].astype(float) - V[a]["rgb"][t][ok].astype(float)).mean()) if ok.any() else float("nan")
            row.append(f"{a}<-{b} valid={ok.mean():.2f} L1={l1:.1f}")
    print(ep.name, meta["height"], meta["width"], "|", "; ".join(row), flush=True)
