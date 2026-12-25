#!/usr/bin/env python
"""Assign edit requests to sources -> requests manifest jsonl (docs/request_planning.md).

  python scripts/dataset/assign_requests.py --sources outputs/dataset/sources_manifest.jsonl \
      --out outputs/dataset/requests_manifest.jsonl [--per-source 6] [--vlm-ratio 0.3] \
      [--planner http://127.0.0.1:18732] [--object-color-from-gt]
  python scripts/dataset/assign_requests.py --bench-sample 20 --out ...   # test: 20 bench sources, domain round-robin

Sources manifest rows: full SourceRecord dicts, or {"source_id", "source_json"} / {"source_id"} (then
outputs/bench/sources/<id>/source.json is read). Without --planner the VLM-selected units stay library rows
(vlm.status=not_run) and object/strong units are skipped. Run on a remote node next to the planner server.
Each row feeds the generators via manyworlds.dataset.requests.edit_request(row) / generation_extra(row).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from manyworlds.bench import object_family as OF
from manyworlds.bench.paths import REPO
from manyworlds.bench.schema import SourceRecord
from manyworlds.dataset import requests as RQ

BENCH = REPO / "outputs" / "bench"
FRAMES = REPO / "outputs" / "dataset" / "cache" / "request_frames"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # cluster-internal: never via proxy


def post(url: str, body: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read())


def load_sources(path: str | None, bench_sample: int) -> list[dict]:
    if path:
        out = []
        for l in Path(path).read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if "video_path" not in r:
                p = r.get("source_json") or BENCH / "sources" / r["source_id"] / "source.json"
                r = {**json.loads(Path(p).read_text()), **{k: v for k, v in r.items() if k != "source_json"}}
            out.append(r)
        return out
    names = sorted(p.name for p in (BENCH / "sources").iterdir())
    by: dict[str, list[str]] = {}
    for n in names:
        by.setdefault(n.split("-")[0], []).append(n)
    for k in by:
        by[k].sort(key=lambda x: RQ._h("sample:" + x))
    picked, i = [], 0
    while len(picked) < bench_sample and any(i < len(v) for v in by.values()):
        for k in sorted(by):
            if i < len(by[k]) and len(picked) < bench_sample:
                picked.append(by[k][i])
        i += 1
    return [json.loads((BENCH / "sources" / n / "source.json").read_text()) for n in picked]


def frame(src: dict, idx: int, tag: str) -> str:
    import cv2

    FRAMES.mkdir(parents=True, exist_ok=True)
    p = FRAMES / f"{src['source_id']}__{tag}.png"
    if p.exists():
        return str(p)
    cap = cv2.VideoCapture(str(src["video_path"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, idx))
    ok, f = cap.read()
    if not ok and idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, f = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot decode frame {idx} of {src['video_path']}")
    cv2.imwrite(str(p), f)
    return str(p)


def _gt(src: dict) -> dict:
    try:
        d = np.load(src["gt_path"], allow_pickle=True)
    except Exception:  # noqa: BLE001
        return {}
    gt = {k: d[k] for k in ("contact", "object_mask") if k in d.files}
    m = gt.get("object_mask")
    if m is not None and m.dtype == np.uint8 and m.shape[-1] != src["width"]:
        gt["object_mask"] = np.unpackbits(m, axis=-1, count=src["width"]).astype(bool)
    elif m is not None:
        gt["object_mask"] = m.astype(bool)
    return gt


def contact_frames(src: dict) -> tuple[int, int]:
    """(pre-contact, mid-contact) frame indices from GT contact; (0, n//2) without it."""
    n = int(src.get("num_frames") or 1)
    c = _gt(src).get("contact")
    if c is None:
        return 0, n // 2
    idx = np.nonzero(np.asarray(c, bool).reshape(len(c), -1).any(1)[:n])[0]
    if not len(idx):
        return 0, n // 2
    return int(max(0, idx[0] - max(5, n // 20))), int(idx[len(idx) // 2])


def object_color(src: dict) -> tuple[str, str]:
    gt = _gt(src)
    if "object_mask" not in gt:
        return OF.pick_color(None), "default_no_mask"
    import cv2

    cap, frames = cv2.VideoCapture(str(src["video_path"])), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f[..., ::-1])
    cap.release()
    om = gt["object_mask"][: len(frames)]
    hsv = OF.object_color_hsv(np.stack(frames[: len(om)]), om)
    return OF.pick_color(hsv), "gt_mask_median_hue"


def make_object_fn(planner: str | None, color_from_gt: bool):
    templates = OF.load_templates(RQ.OBJECT_TEMPLATES_PATH)

    def fn(src: dict, row: dict, _conflict_name: str | None) -> dict:
        var = row["variant"]
        try:
            old = OF.old_object_name(SourceRecord(**src))
        except Exception:  # noqa: BLE001
            old = None
        t = templates[f"object_{var}"]
        if not old:
            return {"skip_reason": "no_object_name"}
        plan: dict = {"old_object": old}
        if var == "mild":
            color, how = object_color(src) if color_from_gt else (OF.pick_color(None), "default")
            plan.update(object_color=color, color_from=how)
            r = OF.fill_request(t, old, color=color)
        elif var == "moderate":
            plan["object_material"] = OF.pick_material(old)
            r = OF.fill_request(t, old, material=plan["object_material"])
        else:
            if not planner:
                return {"skip_reason": "planner_not_run", "plan": plan, "request_source": "vlm"}
            pre, mid = contact_frames(src)
            paths = [frame(src, pre, f"f{pre}"), frame(src, mid, f"f{mid}")]
            body = OF.swap_plan_body(SourceRecord(**src), old, paths)
            try:
                swap = post(planner.rstrip("/") + "/v1/plan", body)
            except Exception as exc:  # noqa: BLE001
                return {"skip_reason": f"planner_error:{type(exc).__name__}", "plan": plan, "request_source": "vlm"}
            part = src.get("interaction_type") in ("articulated", "fine_contact")
            new, why = OF.recheck_swap(swap, old, part=part)
            plan.update(new_object=new, swap_plan={k: swap.get(k) for k in (
                "old_object", "new_object", "rationale", "size_ratio_est", "grasp_type", "old_grasp_type")},
                swap_reject_reasons=why)
            if not new:
                return {"skip_reason": "swap_rejected", "plan": plan, "request_source": "vlm"}
            r = OF.fill_request(t, old, new_object=new)
            return {"text": r.text, "fidelity_question": r.fidelity_question, "plan": plan, "request_source": "vlm",
                    "library_id": t.request_id}
        return {"text": r.text, "fidelity_question": r.fidelity_question, "plan": plan, "request_source": "library",
                "library_id": t.request_id}

    return fn


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=None)
    ap.add_argument("--bench-sample", type=int, default=20)
    ap.add_argument("--library", default=str(RQ.LIBRARY_PATH))
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-source", type=int, default=6)
    ap.add_argument("--vlm-ratio", type=float, default=0.3)
    ap.add_argument("--seed", default="v1")
    ap.add_argument("--families", default=",".join(RQ.FAMILIES))
    ap.add_argument("--planner", default=None, help="semantic planner server base URL (scene_adapt / object_swap)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--profile", default="gen_v1", choices=RQ.PROFILES,
                    help="production profile recorded per unit (gen_v2: generation clauses, RQ.apply_profile)")
    ap.add_argument("--object-color-from-gt", action="store_true",
                    help="object/mild color from the median hue of the GT object mask (decodes the video)")
    ap.add_argument("--combos", action="store_true",
                    help="compositional units (RQ.COMBOS, library only); --per-source counts combos per source")
    ap.add_argument("--part-rows", nargs="*", default=[],
                    help="--combos: requests manifests whose single-family rows a part reuses for the same source")
    a = ap.parse_args()

    sources = load_sources(a.sources, a.bench_sample)
    library = RQ.load_library(a.library)
    bad = RQ.validate_library(library)
    if bad:
        print(f"library invalid: {bad}", file=sys.stderr)
        return 1
    fams = tuple(f for f in a.families.split(",") if f)

    def old_object(src: dict) -> str | None:
        """Name for the manipulated-object conflict check: the object-family name, else the simulator entity."""
        try:
            name = OF.old_object_name(SourceRecord(**src))
        except Exception:  # noqa: BLE001
            name = None
        ex = src.get("extra") or {}
        raw = name or ex.get("object_name") or ex.get("object_entity") or ex.get("object_body")
        return " ".join(re.sub(r"[_\d]+", " ", raw).split()) if raw else None

    if a.combos:
        part_rows: dict[tuple[str, str], list[dict]] = {}
        for p in a.part_rows:
            for l in Path(p).read_text().splitlines():
                if l.strip() and (r := json.loads(l))["family"] in RQ.LIBRARY_FAMILIES:
                    part_rows.setdefault((r["source_id"], r["family"]), []).append(r)
        rows = RQ.assign_combos(sources, library, per_source=min(a.per_source, len(RQ.COMBOS)), seed=a.seed,
                                part_rows=part_rows, old_object_fn=old_object)
        rows = [RQ.apply_profile(r, a.profile) for r in rows]
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        stats = {"units": len(rows), "sources": len({r["source_id"] for r in rows}),
                 "skipped": sum(r["skip"] for r in rows),
                 "families": dict(sorted(Counter(r["family"] for r in rows).items())),
                 "parts_reused": sum(p["from_unit"] is not None for r in rows for p in r["parts"]),
                 "parts": sum(len(r["parts"]) for r in rows),
                 "skip_reasons": dict(Counter(w.split(":")[1] for r in rows for w in r.get("combo_reasons", [])))}
        out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=1) + "\n")
        print(json.dumps(stats, indent=1))
        return 0

    kw = dict(per_source=a.per_source, vlm_ratio=a.vlm_ratio, seed=a.seed, families=fams, old_object_fn=old_object)
    plans: dict[str, object] = {}
    if a.planner:
        # pass 1 fixes which units / library entries go to scene_adapt; the calls run concurrently
        draft = RQ.assign(sources, library, **kw)
        by = {s["source_id"]: s for s in sources}
        lib = {r["library_id"]: r for r in library}
        todo = [r for r in draft if r.get("vlm")]

        def call(r: dict):
            src = by[r["source_id"]]
            try:
                old = old_object(src)
            except Exception:  # noqa: BLE001
                old = None
            try:
                body = RQ.scene_adapt_body(src, r, lib[r["library_id"]], frame(src, 0, "f0"), old)
                return r["unit_id"], post(a.planner.rstrip("/") + "/v1/plan", body)
            except Exception as exc:  # noqa: BLE001
                return r["unit_id"], exc

        with ThreadPoolExecutor(a.workers) as ex:
            for uid, res in ex.map(call, todo):
                plans[uid] = res
                print(f"[scene_adapt] {uid} {'ERR ' + str(res)[:120] if isinstance(res, Exception) else 'ok'}",
                      flush=True)

    def adapt(src: dict, row: dict, entry: dict, old: str | None) -> dict:
        res = plans[row["unit_id"]]
        if isinstance(res, Exception):
            raise res
        return res

    object_fn = make_object_fn(a.planner, a.object_color_from_gt)
    if a.planner:
        # object/strong asks the planner (plus contact-frame decoding) per unit: run those concurrently up front
        swaps = [r for r in draft if r["family"] == "object" and r["variant"] == "strong"]
        with ThreadPoolExecutor(a.workers) as ex:
            done = dict(zip([r["unit_id"] for r in swaps],
                            ex.map(lambda r: object_fn(by[r["source_id"]], r, None), swaps)))
        print(f"[object_swap] {len(done)} planned", flush=True)
        plain_object_fn = object_fn

        def object_fn(src: dict, row: dict, conflict: str | None) -> dict:  # noqa: F811
            return done.get(row["unit_id"]) or plain_object_fn(src, row, conflict)

    rows = RQ.assign(sources, library, **kw, adapt_fn=adapt if a.planner else None, object_fn=object_fn)
    rows = [RQ.apply_profile(r, a.profile) for r in rows]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    stats = RQ.assignment_stats(rows)
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(stats, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
