#!/usr/bin/env python3
"""Release manifest of the new collections (docs/new_sources_plan.md) in the row schema of
release/v11/manifest_incl_v3.jsonl (scripts/dataset/build_release_manifest.py ``row``), from the newsrc gate
(newsrc_pipeline.sh gate: pick_attempts --rule v11 over h3_sv_turbo / _s1 / _s2). Rows add ``gen_profile`` (and
``subset`` = "newsrc"); ``decisions_by_gate`` holds v11 only; the evidence tier is never ``strict`` (no v8r pick).

Re-runnable while production runs: videos are hashed once (cached in <out>/work/sha256.jsonl), and every run
rewrites manifest_newsrc.jsonl / rejected_newsrc.jsonl / RELEASE.json (a rolling manifest; freeze a copy for the paper).
CPU / IO job: run it on a remote node.

    W=<ws> PYTHONPATH=src <F3GS python> scripts/dataset/newsrc_release.py [--out <dir>] [--workers 16]
    Same for the policy-experiment demos (W=policy_rt --subset policy_demos) and the compositional workspaces
    (W=combo_ds / policy_rt_combo --subset combo): each is one more part of the merged release.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts/audit"))
sys.path.insert(0, str(REPO / "scripts/dataset"))
W = Path(os.environ.get("W", os.path.expandvars("${MANYWORLDS_OUTPUT}/newsrc")))
OUT = Path(os.path.expandvars("${MANYWORLDS_OUTPUT}/release/newsrc_v11"))
COLLECTION = {"robocoin": "RoboCOIN", "yam": "MolmoAct2-BimanualYAM"}
DECISION = {"accepted": "released", "rejected": "rejected", "unscored": "unscored"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate", default=str(W / "gate_v11.jsonl"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--subset", default="newsrc", help="row subset and file suffix (e.g. policy_demos, combo)")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "work").mkdir(parents=True, exist_ok=True)

    import build_release_manifest as B
    from manyworlds.release import export as E
    from manyworlds.release.gate import evaluate

    import scan_checks as S

    S.SRC_DIRS = (W / "sources",)
    gate = B.jl(Path(a.gate))
    requests = E.load_requests(W / "manifest.jsonl")

    def scan(r: dict) -> dict:
        unit, run = r["unit"], r["run"]
        sid, rid = unit.split("__", 1)
        gdir = W / "generations" / run / unit
        o = {"src": S.source_meta(sid)}
        try:
            gen = json.loads((gdir / "generation.json").read_text())
            o.update(request=E.request_meta(gen, rid, requests, unit), generator=E.generator_meta(gen),
                     gen_profile=(gen.get("extra") or {}).get("gen_profile")
                     or (requests.get(unit) or {}).get("gen_profile"))
        except (OSError, ValueError) as err:
            o["gen_error"] = f"{type(err).__name__}: {err}"
        vid, vfrom = B.released_video(gdir)
        o["video"] = {"path": str(vid), "generated_from": vfrom}
        try:
            res = evaluate(run, unit, r["family"], extra_score_dirs=(W / "scores_v10", W / "scores"),
                           require_view=True, require_edit=True, motion_dirs=(W / "motion_v8",),
                           motion_vlm_dirs=(W / "motion_vlm",), rule="v11", leak_dir=W / "leak")
            o.update(scores=res.scores, thresholds=res.thresholds, motion=res.sources.get("motion"),
                     view_mode=S.view_mode(res.scores),
                     gate_sources={k: v for k, v in res.sources.items()
                                   if not isinstance(v, (dict, list)) or k == "scorer_errors"},
                     pending=B.pending_reasons(res) if res.status == "unscored" else None,
                     rescan_status=res.status)
        except Exception as err:  # noqa: BLE001
            o["error"] = f"{type(err).__name__}: {err}"
        return o

    with ThreadPoolExecutor(a.workers) as ex:
        scans = list(ex.map(scan, gate))

    shaf = out / "work/sha256.jsonl"
    sha = {x["path"]: x for x in B.jl(shaf) if "sha256" in x} if shaf.exists() else {}
    todo = sorted({o["video"]["path"] for o in scans} - set(sha))
    with ThreadPoolExecutor(a.workers) as ex, open(shaf, "a") as fh:
        for x in ex.map(B._hash_one, todo):
            fh.write(json.dumps(x) + "\n")
            if "sha256" in x:
                sha[x["path"]] = x

    labf = out / "work/labels.jsonl"
    labels = {x["source_id"]: x for x in B.jl(labf)} if labf.exists() else {}
    need = {o["src"]["source_id"]: o["src"].get("source_json") for o in scans}
    need = {k: v for k, v in need.items() if k not in labels and v}
    with ThreadPoolExecutor(min(a.workers, 16)) as ex:
        for x in ex.map(lambda kv: B.label_record(*kv), need.items()):
            labels[x["source_id"]] = x
    B.write_jl(labf, labels.values())

    def fileinfo(p: str) -> dict:
        x = sha.get(p) or {"path": p, "error": "not hashed"}
        return {k: x.get(k) for k in ("path", "bytes", "sha256", "error") if x.get(k) is not None}

    def tier(o: dict) -> dict:
        from coverage_matrix import unit_cov

        u = unit_cov({**o, "scores": o.get("scores") or {}, "skipped": o.get("skipped"), "boundary": None})
        return {"tier": "all_checks" if u["all"] else "partial", "all_checks": bool(u["all"]), "strict": False,
                "camera": u["cam"], "motion": u["mot"], "object_scored": u["obj"], "edit_scored": u["edit"],
                "exposure_scored": u["expo"], "ghost_scored": u["ghost"], "temporal_scored": u["temporal"],
                "inside_motion_domain": None}

    rows = []
    for r, o in zip(gate, scans):
        s, lab, req = o["src"], labels.get(o["src"]["source_id"], {}), o.get("request") or {}
        sm = E.source_meta(json.loads(Path(s["source_json"]).read_text())) if s.get("source_json") else {}
        o["skipped"] = r["skipped"]
        rows.append({
            "unit_id": r["unit"], "subset": a.subset, "decision": DECISION[r["status"]],
            "picked_attempt": r["attempt"], "picked_run": r["run"], "seed": (o.get("generator") or {}).get("seed"),
            "edit_family": r["family"], "variant": r["variant"], "request_id": r["unit"].split("__", 1)[1],
            "request_source": r.get("request_source"), "library_id": (requests.get(r["unit"]) or {}).get("library_id"),
            "edit_text": req.get("edit_text"), "fidelity_question": req.get("fidelity_question"),
            "planner": req.get("planner"), "gen_profile": o.get("gen_profile"),
            **({"parts": p} if (p := (requests.get(r["unit"]) or {}).get("parts")) else {}),
            "collection": COLLECTION.get(s.get("domain"), s.get("domain")), "source_domain": s.get("domain"),
            "source_id": s.get("source_id"), "source_dataset": sm.get("source_dataset"),
            "episode_key": sm.get("episode_key"), "source_clip": sm.get("source_clip"),
            "embodiment": s.get("embodiment"), "camera": s.get("camera"),
            "sim_or_real": sm.get("sim_or_real") or ("real" if s.get("real") else "sim"),
            "scene_condition": sm.get("scene_condition"), "task_sentence": s.get("task_sentence"),
            "license": sm.get("license"), "evidence": tier(o),
            "gate": {"rule": "v11", "version": r["version"], "status": r["status"], "failed": r["failed"],
                     "skipped": r["skipped"], "pending": o.get("pending"), "scores": o.get("scores"),
                     "thresholds": o.get("thresholds"), "motion": o.get("motion"), "view_mode": o.get("view_mode"),
                     "sources": o.get("gate_sources")},
            "decisions_by_gate": {"v11": {"decision": DECISION[r["status"]], "run": r["run"], "attempt": r["attempt"],
                                          "failed": r["failed"]}},
            "generator": o.get("generator"),
            "video": {**fileinfo(o["video"]["path"]), "generated_from": o["video"]["generated_from"]},
            "source_json": s.get("source_json"),
            "labels": {"action_kind": lab.get("action_kind"), "format": (lab.get("provenance") or {}).get("format"),
                       "rows": (lab.get("provenance") or {}).get("rows"),
                       "files": [fileinfo(f) for f in lab.get("label_files", [])],
                       "members": lab.get("label_members") or [], "signals_sha256": lab.get("signals_sha256"),
                       "state_dim": lab.get("state_dim"), "action_dim": lab.get("action_dim"),
                       **({"error": lab["error"]} if "error" in lab else {})},
        })
    B.write_jl(out / f"manifest_{a.subset}.jsonl", rows)
    B.write_jl(out / f"rejected_{a.subset}.jsonl", [x for x in rows if x["decision"] != "released"])
    c = collections.Counter(x["decision"] for x in rows)
    by = collections.defaultdict(collections.Counter)
    for x in rows:
        by[(x["collection"], x["embodiment"], x["gen_profile"])][x["decision"]] += 1
    rel = {"release": "ManyWorlds new collections (rolling)", "rule": "v11", "gate": str(a.gate),
           "units": len(rows), **{k: c[k] for k in ("released", "rejected", "unscored")},
           "release_pct_of_scored": round(100 * c["released"] / max(1, c["released"] + c["rejected"]), 2),
           "by_collection": [{"collection": k[0], "embodiment": k[1], "gen_profile": k[2], **v} for k, v in sorted(by.items())],
           "label_errors": sum(1 for x in rows if x["labels"].get("error")),
           "scan_errors": sum(1 for o in scans if "error" in o or "gen_error" in o)}
    (out / "RELEASE.json").write_text(json.dumps(rel, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rel.items() if k != "by_collection"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
