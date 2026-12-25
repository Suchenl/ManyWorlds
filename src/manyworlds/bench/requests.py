"""Frozen edit requests (5 families x 3 strengths) and their assignment to sources.

Every request text ends with the same realism/preservation clause, names targets that exist in
both kitchen and tabletop scenes ("work surface (countertop or table)"), and never asks for an
edit that would invalidate the recorded actions (no change to the manipulated object, the
target receptacle, the robot geometry or the camera). Each fidelity question is answered on a
single video (Q_fid = p_yes(generated) - p_yes(source)), so targets are chosen to be absent from
all source domains: e.g. no robot colour already used by Panda / UR5 / Piper / ARX / ALOHA /
Tianyi (white, black, silver, light blue).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict

from manyworlds.bench.schema import EditRequest

FAMILIES = ("scene", "lighting", "material", "clutter", "robot_appearance")
STRENGTHS = ("mild", "moderate", "strong")

REALISM_CLAUSE = (
    " The result must look like real-world footage from a physical camera: photorealistic materials, "
    "lighting and sensor noise, not a simulator or CGI render. Keep the robot's shape, every movement of "
    "the robot and the manipulated object, and every contact exactly as in the input video; the camera "
    "viewpoint does not change."
)

_SPEC: dict[tuple[str, str], tuple[str, str]] = {
    ("scene", "mild"): (
        "Repaint the walls and any vertical backdrop behind the work area in a deep forest-green matte paint. "
        "Everything else, including the work surface and the room layout, stays as it is.",
        "Are the walls or the backdrop behind the work area painted dark green?"),
    ("scene", "moderate"): (
        "Turn the surroundings into a rustic farmhouse room: exposed red-brick walls and warm wooden shelving "
        "in the background. The work surface (countertop or table) keeps its position, shape and layout.",
        "Is there an exposed red-brick wall visible in the background?"),
    ("scene", "strong"): (
        "Move the whole setup into an industrial workshop: bare concrete walls, steel shelving with tools and "
        "a factory hall in the background. The work surface (countertop or table) keeps its position and shape.",
        "Does the background look like an industrial workshop with concrete walls and metal shelving?"),
    ("lighting", "mild"): (
        "Make the lighting slightly warmer and softer, like late-afternoon indoor light, with a gentle "
        "orange tint and overall brightness almost unchanged.",
        "Is the scene lit by a noticeably warm, orange-tinted light?"),
    ("lighting", "moderate"): (
        "Light the scene with strong low-angle golden sunlight coming through a window from one side, "
        "casting long, sharp shadows across the work surface.",
        "Are there long, sharp shadows from low-angle sunlight across the work surface?"),
    ("lighting", "strong"): (
        "Make it a dim night-time scene lit only by a single cool-blue lamp from above; the robot and the "
        "objects it handles remain clearly visible.",
        "Is the scene dark and lit mainly by a cool bluish light?"),
    ("material", "mild"): (
        "Change the finish of the work surface (countertop or table top) to light oak wood grain; "
        "nothing else changes.",
        "Is the work surface (countertop or table) made of light-colored oak wood?"),
    ("material", "moderate"): (
        "Make the work surface (countertop or table top) polished black granite and the fronts of the "
        "cabinets or table sides brushed stainless steel.",
        "Is the work surface polished black stone?"),
    ("material", "strong"): (
        "Re-texture every static surface: black-and-white checkered tiles on the work surface and floor, "
        "glossy red lacquer on cabinets, walls and table sides. Objects the robot handles keep their look.",
        "Is the work surface covered in a black-and-white checkered pattern?"),
    ("clutter", "mild"): (
        "Add one small potted succulent in a terracotta pot standing on the work surface, far from the robot "
        "and away from the object being manipulated and its path.",
        "Is there a small potted plant standing on the work surface?"),
    ("clutter", "moderate"): (
        "Add three everyday items standing still at the far edges of the work surface: a potted plant, a "
        "paper-towel roll and a glass bottle. None of them touches the robot, the manipulated object or "
        "their path.",
        "Are there at least three extra household items, such as a plant, a paper-towel roll and a bottle, "
        "at the edges of the work surface?"),
    ("clutter", "strong"): (
        "Make the area around the task busy: fill the free parts of the work surface and the background "
        "with many everyday items (a fruit bowl, books, jars, utensils, a kettle) that stay still, never "
        "touch the robot, the manipulated object or their path, and leave the task area itself clear.",
        "Is the area around the task crowded with many extra everyday objects?"),
    ("robot_appearance", "mild"): (
        "Change the color of the robot arm's outer shells to matte olive green; its shape, joints, "
        "gripper and motion stay exactly the same.",
        "Is the robot arm olive green?"),
    ("robot_appearance", "moderate"): (
        "Give the robot arm a glossy cherry-red car-paint finish on every link, with the gripper in dark "
        "rubber; its shape, size and motion stay exactly the same.",
        "Is the robot arm painted glossy red?"),
    ("robot_appearance", "strong"): (
        "Make the robot arm look hand-carved from warm-brown polished wood with brass joint rings and "
        "brass gripper fingers, keeping its exact shape, size, joints and motion.",
        "Does the robot arm look like it is made of wood?"),
}


def request_id(family: str, strength: str) -> str:
    return f"{family}_{strength}"


def build_requests() -> list[EditRequest]:
    return [EditRequest(request_id=request_id(f, s), family=f, strength=s, text=_SPEC[(f, s)][0] + REALISM_CLAUSE,
                        fidelity_question=_SPEC[(f, s)][1])
            for f in FAMILIES for s in STRENGTHS]


def requests_digest(reqs: list[EditRequest]) -> str:
    return hashlib.sha256(json.dumps([asdict(r) for r in reqs], sort_keys=True).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- assignment

def _h(text: str) -> int:
    return int(hashlib.sha1(text.encode()).hexdigest()[:12], 16)


def stratum_keys(src: dict) -> list[tuple[str, str]]:
    """Dimensions along which each strength must appear equally often (per family)."""
    extra = src.get("extra", {})
    config = extra.get("config") or f"{src['domain']}:{src['embodiment']}"
    return [("domain", src["domain"]), ("config", config), ("interaction_type", src["interaction_type"]),
            ("camera", f"{src['domain']}:{src['camera']}"), ("task", f"{src['domain']}:{src['task']}")]


# required balance dimensions (config / interaction type / camera) dominate; task is best-effort
STRATUM_WEIGHT = {"domain": 4.0, "config": 4.0, "interaction_type": 4.0, "camera": 4.0, "task": 1.0}


def latin_square_broad(sources: list[dict], fixed: list[tuple[dict, dict[str, str]]] | None = None
                       ) -> dict[str, dict[str, str]]:
    """One request per family per broad source. Each source row uses every strength at least once
    (rows of a 3-symbol Latin-square design over 5 families); rows are chosen greedily and then refined
    by coordinate descent so that, for every stratum and family, strength counts are as equal as
    possible (weighted squared-count objective). ``fixed`` = (source, {family: strength}) pairs that
    count toward the balance but are never re-chosen (extending a frozen assignment)."""
    import itertools

    rows = [r for r in itertools.product(range(3), repeat=len(FAMILIES)) if len(set(r)) == 3]
    order = sorted(sources, key=lambda s: _h("latin:" + s["source_id"]))
    keys = {s["source_id"]: stratum_keys(s) for s in order}
    counts: dict[tuple, list[int]] = defaultdict(lambda: [0, 0, 0])
    choice: dict[str, tuple] = {}
    for src, row in fixed or []:
        for fi, fam in enumerate(FAMILIES):
            for k in stratum_keys(src):
                counts[(k, fi)][STRENGTHS.index(row[fam])] += 1

    def delta(sid: str, row: tuple, sign: int) -> float:
        d = 0.0
        for fi, st in enumerate(row):
            for k in keys[sid]:
                c = counts[(k, fi)][st]
                d += STRATUM_WEIGHT[k[0]] * ((c + sign) ** 2 - c ** 2)
        return d

    def apply(sid: str, row: tuple, sign: int) -> None:
        for fi, st in enumerate(row):
            for k in keys[sid]:
                counts[(k, fi)][st] += sign

    def best_row(sid: str) -> tuple:
        return min(rows, key=lambda r: (delta(sid, r, +1), _h(f"tie:{sid}:{r}")))

    for s in order:
        choice[s["source_id"]] = best_row(s["source_id"])
        apply(s["source_id"], choice[s["source_id"]], +1)
    for _ in range(6):
        changed = 0
        for s in order:
            sid = s["source_id"]
            apply(sid, choice[sid], -1)
            r = best_row(sid)
            changed += r != choice[sid]
            choice[sid] = r
            apply(sid, r, +1)
        if not changed:
            break
    return {sid: {fam: STRENGTHS[r[fi]] for fi, fam in enumerate(FAMILIES)} for sid, r in choice.items()}


def extend_assignments(fixed_sources: list[dict], fixed_rows: list[dict], new_sources: list[dict]) -> list[dict]:
    """Broad rows for ``new_sources`` only, balanced jointly with the unchanged ``fixed_rows``."""
    by = {s["source_id"]: s for s in fixed_sources}
    cur: dict[str, dict[str, str]] = defaultdict(dict)
    for r in fixed_rows:
        if r["tier"] == "broad" and r["source_id"] in by:
            fam, st = r["request_id"].rsplit("_", 1)
            cur[r["source_id"]][fam] = st
    fixed = [(by[sid], row) for sid, row in cur.items() if len(row) == len(FAMILIES)]
    broad = [s for s in new_sources if s["tier"] == "broad"]
    rows = []
    for sid, row in sorted(latin_square_broad(broad, fixed).items()):
        dom = next(s["domain"] for s in broad if s["source_id"] == sid)
        rows += [{"source_id": sid, "request_id": request_id(f, row[f]), "tier": "broad", "domain": dom}
                 for f in FAMILIES]
    return rows


def build_assignments(sources: list[dict]) -> list[dict]:
    rows = []
    broad = [s for s in sources if s["tier"] == "broad"]
    for s in sorted((s for s in sources if s["tier"] == "dense"), key=lambda s: s["source_id"]):
        rows += [{"source_id": s["source_id"], "request_id": request_id(f, st), "tier": "dense",
                  "domain": s["domain"]} for f in FAMILIES for st in STRENGTHS]
    for sid, row in sorted(latin_square_broad(broad).items()):
        dom = next(s["domain"] for s in broad if s["source_id"] == sid)
        rows += [{"source_id": sid, "request_id": request_id(f, row[f]), "tier": "broad", "domain": dom}
                 for f in FAMILIES]
    return rows


def balance_report(sources: list[dict], assignments: list[dict]) -> dict:
    """For broad sources: per stratum dimension, max/min strength count per family (1.0 = perfect)."""
    by = {s["source_id"]: s for s in sources}
    agg: dict[str, dict[tuple, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for a in assignments:
        if a["tier"] != "broad":
            continue
        fam, st = a["request_id"].rsplit("_", 1)
        for dim, val in stratum_keys(by[a["source_id"]]):
            agg[dim][(val, fam)][st] += 1
    rep = {}
    for dim, cells in agg.items():
        spreads = [max(c[s] for s in STRENGTHS) - min(c[s] for s in STRENGTHS) for c in cells.values()]
        rep[dim] = {"cells": len(cells), "max_spread": max(spreads), "mean_spread": round(sum(spreads) / len(spreads), 3),
                    "cells_perfect": sum(1 for x in spreads if x <= 1)}
    return rep


# --------------------------------------------------------------------------- Kling manual spot-check

KLING_MAX_S = 10.0


def clip_window(contact, fps: float, n_frames: int, max_s: float = KLING_MAX_S) -> tuple[int, int]:
    """<= max_s window that keeps the grasp/contact segment (centred on it; start if longer)."""
    import numpy as np

    L = min(n_frames, int(np.floor(max_s * fps)))
    idx = np.nonzero(np.asarray(contact, bool))[0]
    if len(idx) == 0:
        c = n_frames // 2
    else:
        first, last = int(idx[0]), int(idx[-1])
        c = (first + last) // 2 if last - first + 1 <= L else first + L // 2 - int(0.2 * L)
    s = int(min(max(0, c - L // 2), n_frames - L))
    return s, s + L


def pick_kling(sources: list[dict], assignments: list[dict], n_robocasa: int = 30, n_robotwin: int = 20) -> list[dict]:
    """RoboCasa: third-person dense sources, every request twice, tasks spread round-robin.
    RoboTwin: broad cells, heterogeneous configs first, families balanced, distinct configs/tasks."""
    by = {s["source_id"]: s for s in sources}
    picks = []
    rc = sorted((s for s in sources if s["domain"] == "robocasa" and s["tier"] == "dense"
                 and "wrist" not in s["camera"] and "eye_in_hand" not in s["camera"]),
                key=lambda s: _h("kling:" + s["source_id"]))
    by_task = defaultdict(list)
    for s in rc:
        by_task[s["task"]].append(s)
    tasks = sorted(by_task, key=lambda t: _h("klingtask:" + t))
    reqs = [request_id(f, st) for f in FAMILIES for st in STRENGTHS]
    used_eps = set()
    k = 0
    while len(picks) < n_robocasa and any(by_task.values()):
        t = tasks[k % len(tasks)]
        k += 1
        while by_task[t]:
            s = by_task[t].pop(0)
            ep = s["source_id"].rsplit("-", 1)[0]
            if ep not in used_eps:
                used_eps.add(ep)
                picks.append((s, reqs[len(picks) % len(reqs)]))
                break
    rt_cells = [a for a in assignments if a["domain"] == "robotwin" and a["tier"] == "broad"]
    rt_cells.sort(key=lambda a: (not by[a["source_id"]]["extra"].get("heterogeneous", False),
                                 _h("klingrt:" + a["source_id"] + a["request_id"])))
    fam_n, cfg_n, used_src = Counter(), Counter(), set()
    per_fam = n_robotwin // len(FAMILIES)
    for a in rt_cells:
        s = by[a["source_id"]]
        fam = a["request_id"].rsplit("_", 1)[0]
        cfg = s["extra"].get("config")
        if fam_n[fam] >= per_fam or s["source_id"] in used_src or cfg_n[cfg] >= 3:
            continue
        picks.append((s, a["request_id"]))
        fam_n[fam] += 1
        cfg_n[cfg] += 1
        used_src.add(s["source_id"])
        if sum(fam_n.values()) >= n_robotwin:
            break
    return picks
