#!/usr/bin/env python
"""Main-paper (UniRobo-Bench) multi-view consistency analysis: cross-view reprojection error with 95% CIs.

Evaluated view sets are the main paper's multi-camera sources: RoboCasa left/right third-person (a wrist view, if
the episode has one, is ignored even when a method generated it), RoboTwin head + both wrists, and RH20T (estimated
MapAnything geometry, i.e. geometry-circular). Metrics per case, all minus the same-view-set source floor:
  dE_x  : LAB reprojection error over static co-visible pixels of every ordered view pair;
  dEf_x : same, only non-anchor target views and excluding pixels in tokens the warp baseline copies from the anchor;
  bg_dE : edit strength on non-anchor views (LAB distance to the source on static pixels); ncc: robot-edge NCC.

  python experiments/multiview/eval_main.py score [--workers 16]     # remote CPU; caches per-run json
  python experiments/multiview/eval_main.py report                   # bootstrap CIs -> summary_main.{md,json}
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from manyworlds.multiview.data import DATA, MV_OUT, load_meta, load_view  # noqa: E402

RUNS = MV_OUT / "runs_turbo"
OUT = MV_OUT / "main_eval"
METHODS = ["indep", "joint", "warp_fillindep_robotsrc", "robotransfer_mv", "robotransfer_mv_ref_warp_fillindep_robotsrc",
           "warp_fillindep"]
EDITS = {"robocasa": ["scene", "wood", "lighting"], "robotwin": ["scene", "material", "lighting"],
         "rh20t": ["scene", "material", "lighting"]}
METRICS = ["dE_x", "dEf_x", "bg_dE", "ncc"]


def eval_views(meta: dict) -> list[str]:
    return ["left", "right"] if meta["domain"] == "robocasa" else list(meta["views"])


def score_episode(ep_name: str) -> list[str]:
    from score import read_json, read_video, write_json
    from manyworlds.multiview import metrics as M

    ep = DATA / ep_name
    meta = load_meta(ep)
    vs = eval_views(meta)
    anchor, T, H, W = meta["anchor_view"], meta["num_frames"], meta["height"], meta["width"]
    views = {v: load_view(ep, v) for v in vs}
    free = {v: M.known_pixels(views[v], views[anchor], T) for v in vs if v != anchor}
    fpath = OUT / "floor" / f"{ep_name}.json"
    fl = read_json(fpath)
    if not fl:
        src = {v: views[v]["rgb"] for v in vs}
        fl = {"dE": M.pair_stats(views, src)["dE"], "dEf": M.pair_stats(views, src, free=free)["dE"], "views": vs}
        write_json(fpath, fl)
    done = []
    for m in METHODS:
        for edit in EDITS[meta["domain"]]:
            rd = RUNS / m / f"{ep_name}__{edit}__seed42"
            op = OUT / m / f"{rd.name}.json"
            if op.exists() or not (rd / "done.json").exists() or not all((rd / f"{v}.mp4").exists() for v in vs):
                continue
            clips = {}
            for v in vs:
                c = read_video(rd / f"{v}.mp4")[:T]
                if c.shape[1:3] != (H, W):
                    import cv2
                    c = np.stack([cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) for f in c])
                clips[v] = c
            if min(len(c) for c in clips.values()) < T:
                continue
            pv = {v: M.per_view(views[v], clips[v]) for v in vs if v != anchor}
            full = M.pair_stats(views, clips)["dE"]
            fr = M.pair_stats(views, clips, free=free)["dE"]
            bg = [x["bg_dE"] for x in pv.values() if x["bg_dE"] is not None]
            nc = [x["robot_ncc"] for x in pv.values() if x["robot_ncc"] is not None]
            info = json.loads((rd / "done.json").read_text())
            write_json(op, {"episode": ep_name, "edit": edit, "method": m, "domain": meta["domain"], "views": vs,
                            "dE": full, "dEf": fr, "floor_dE": fl["dE"], "floor_dEf": fl["dEf"],
                            "dE_x": None if full is None else full - fl["dE"],
                            "dEf_x": None if fr is None else fr - fl["dEf"],
                            "bg_dE": float(np.mean(bg)) if bg else None, "ncc": float(np.mean(nc)) if nc else None,
                            "gpu_seconds": info.get("gpu_seconds")})
            done.append(f"{m}/{rd.name}")
    return done


def score(workers: int) -> None:
    from concurrent.futures import ProcessPoolExecutor

    eps = sorted(e.name for e in DATA.iterdir() if (e / "meta.json").exists()
                 and load_meta(e)["domain"] in EDITS)
    with ProcessPoolExecutor(workers) as ex:
        for ep, res in zip(eps, ex.map(score_episode, eps)):
            print("EVAL", ep, len(res), flush=True)


def boot(x: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def report() -> None:
    rows = defaultdict(dict)
    for f in OUT.glob("*/*.json"):
        if f.parent.name == "floor":
            continue
        r = json.loads(f.read_text())
        rows[r["method"]][(r["domain"], r["episode"], r["edit"])] = r
    groups = {"sim": ("robocasa", "robotwin"), "robocasa": ("robocasa",), "robotwin": ("robotwin",),
              "rh20t": ("rh20t",)}
    out, lines = {}, ["# Main-paper multi-view consistency (seed 42, turbo H3; 95% case-bootstrap CIs)", ""]
    for g, doms in groups.items():
        base = {k: v for k, v in rows.get("indep", {}).items() if k[0] in doms}
        lines += [f"## {g}", "", "| method | n | " + " | ".join(METRICS) + " | ΔdE_x vs indep | ΔdEf_x vs indep |",
                  "|" + "---|" * (len(METRICS) + 4)]
        for m in METHODS:
            cases = {k: v for k, v in rows.get(m, {}).items() if k[0] in doms}
            if not cases:
                continue
            cases = {k: v for k, v in cases.items() if v["dE_x"] is not None}      # views with no co-visible pixels
            rec = {"n": len(cases)}
            cells = []
            for c in METRICS:
                x = np.array([v[c] for v in cases.values() if v[c] is not None], float)
                if len(x) == 0:
                    cells.append("–")
                    continue
                lo, hi = boot(x)
                rec[c] = {"mean": float(x.mean()), "ci": [lo, hi], "n": len(x)}
                cells.append(f"{x.mean():.2f} [{lo:.2f}, {hi:.2f}]" if c != "ncc" else f"{x.mean():.3f}")
            for c in ("dE_x", "dEf_x"):
                d = np.array([cases[k][c] - base[k][c] for k in cases if k in base
                              and cases[k][c] is not None and base[k][c] is not None], float)
                if m == "indep" or len(d) == 0:
                    cells.append("–")
                    continue
                lo, hi = boot(d)
                rec[f"d_{c}"] = {"mean": float(d.mean()), "ci": [lo, hi], "n": len(d)}
                cells.append(f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] (n={len(d)})")
            out.setdefault(g, {})[m] = rec
            lines.append(f"| {m} | {len(cases)} | " + " | ".join(cells) + " |")
        lines.append("")
    # head-to-head on the exact same cases (all methods present)
    for g in ("sim", "robocasa", "robotwin"):
        doms = groups[g]
        ms = [m for m in METHODS[:5] if rows.get(m)]
        common = set.intersection(*[{k for k in rows[m] if k[0] in doms and rows[m][k]["dE_x"] is not None}
                                    for m in ms]) if ms else set()
        if not common:
            continue
        lines += [f"## {g}: common cases of {', '.join(ms)} (n={len(common)})", "", "| method | dE_x | dEf_x | bg_dE |",
                  "|---|---|---|---|"]
        for m in ms:
            cells = []
            for c in ("dE_x", "dEf_x", "bg_dE"):
                x = np.array([rows[m][k][c] for k in common if rows[m][k][c] is not None], float)
                lo, hi = boot(x)
                cells.append(f"{x.mean():.2f} [{lo:.2f}, {hi:.2f}]")
                out.setdefault(f"{g}_common", {}).setdefault(m, {})[c] = {"mean": float(x.mean()), "ci": [lo, hi],
                                                                         "n": len(x)}
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")
    (MV_OUT / "summary_main.md").write_text("\n".join(lines))
    (MV_OUT / "summary_main.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["score", "report"])
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    score(a.workers) if a.cmd == "score" else report()
