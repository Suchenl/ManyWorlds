#!/usr/bin/env python3
"""Release gate over the attempts of each unit: the first accepted attempt is released, else the last one is kept
as rejected (or unscored). Attempts are run directories under <root>/generations, in order (h3_sv_turbo,
h3_sv_turbo_s1, ...; see scripts/dataset/retry_manifest.py).

    python scripts/dataset/pick_attempts.py --root <W> --manifest <W>/pilot.jsonl \
        --runs h3_sv_turbo h3_sv_turbo_s1 --out <W>/gate_final.jsonl
    # then: dataset_export_lerobot.py --generations <W>/generations --units-file <W>/gate_final.units ...

Writes <out> (one gate record per unit, with ``attempt`` / ``run``) and <out stem>.units (chosen unit dirs).
Gate v8 by default: motion keys from <W>/motion_v8 (scripts/dataset/motion_v8_track.py); --motion v7 for the GT pck.
v8 rescues motion rejects outside the applicability boundary with the VLM scores in <W>/motion_vlm
(scripts/dataset/motion_vlm_rescue.py); --no-motion-rescue for pure v8. --rule v9: v8r + ghost p_arm (hidden-arm
sources) + temporal warp checks + robot-visibility rule for dark renders (release/gate.DEFAULT_V9); attempts without
those keys are unscored.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.release.gate import DEFAULT_V9, RULES, evaluate  # noqa: E402

V9_KEYS = (DEFAULT_V9["ghost"]["key"], *DEFAULT_V9["temporal"]["keys"], DEFAULT_V9["exposure"]["vis_key"])


def pending_reasons(res) -> list[str]:
    """Why an unscored unit has no verdict (the missing inputs evaluate() checks), for the gate record."""
    s = res.sources
    out = [] if "score_file" in s else ["no_score_file"]
    out += [f"scorer_error:{k}" for k in s.get("scorer_errors") or []]
    out += [f"missing:{k}" for k in res.skipped if k in ("p_edit", "luma", "view")]
    out += [v for k in ("motion", "motion_rescue", "exposure", "leak") for v in [s.get(k)] if str(v).startswith("pending")]
    out += [p for p in str(s.get("v9", "")).split(",") if p.startswith("pending")]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="workspace with generations/<run>/ and scores/<run>/")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-require-view", action="store_true")
    ap.add_argument("--no-require-edit", action="store_true", help="gate v6 (no non-object p_edit / luma floor)")
    ap.add_argument("--motion", default="v8", choices=["v7", "v8"],
                    help="v8 (default): symmetric motion check instead of pck where the motion keys exist; v7: GT pck")
    ap.add_argument("--motion-dir", action="append", default=None,
                    help="v8 motion results <dir>/<run>/<unit>.json (default <root>/motion_v8)")
    ap.add_argument("--no-motion-rescue", action="store_true",
                    help="pure v8 (paper ablation): no VLM rescue of motion rejects outside the applicability boundary")
    ap.add_argument("--motion-vlm-dir", action="append", default=None,
                    help="rescue VLM scores <dir>/<run>/<unit>.json (default <root>/motion_vlm)")
    ap.add_argument("--extra-score-dir", action="append", default=[],
                    help="score dirs searched before <root>/scores (e.g. score files carrying the v8 motion keys)")
    ap.add_argument("--rule", choices=sorted(RULES), default=None,
                    help="named release rule (release/gate.RULES); overrides --motion / --no-motion-rescue. v9 adds the "
                         "hidden-arm ghost p_arm, temporal warp checks and the dark-render robot-visibility rule "
                         "(keys from gate.DEFAULT_V9 files)")
    ap.add_argument("--leak-dir", default=None,
                    help="rule v11: directory of leak_*.jsonl p_leak records (default gate.DEFAULT_V11 dir, prod)")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    motion_dirs = tuple(map(Path, args.motion_dir)) if args.motion_dir is not None else (root / "motion_v8",)
    vlm_dirs = tuple(map(Path, args.motion_vlm_dir)) if args.motion_vlm_dir is not None else (root / "motion_vlm",)

    recs, chosen = [], []
    stats = collections.Counter()
    for line in Path(args.manifest).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("skip"):
            continue
        unit = f"{r['source_id']}__{r['request_id']}"
        pick = None
        for k, run in enumerate(args.runs):
            if not (root / "generations" / run / unit / "generation.json").exists():
                continue
            res = evaluate(run, unit, r["family"], extra_score_dirs=(*map(Path, args.extra_score_dir), root / "scores"),
                           require_view=not args.no_require_view, require_edit=not args.no_require_edit,
                           motion=args.motion, motion_dirs=motion_dirs, motion_rescue=not args.no_motion_rescue,
                           motion_vlm_dirs=vlm_dirs, rule=args.rule,
                           leak_dir=Path(args.leak_dir) if args.leak_dir else None)
            pick = (k, run, res)
            if res.status == "accepted":
                break
        if pick is None:
            stats["missing"] += 1
            continue
        k, run, res = pick
        stats[f"{res.status}@{k}"] += 1
        recs.append({"unit": unit, "family": r["family"], "variant": r["variant"], "request_source": r.get("request_source"),
                     "attempt": k, "run": run, "status": res.status, "failed": res.failed, "skipped": res.skipped,
                     "version": res.version, "motion": res.sources.get("motion"),
                     "motion_rescue": res.sources.get("motion_rescue"), "p_same_motion": res.scores.get("p_same_motion"),
                     **({"v9": res.sources["v9"], "ghost_scope": res.sources.get("ghost_scope"),
                         "exposure": res.sources.get("exposure"), **{k: res.scores.get(k) for k in V9_KEYS}}
                        if "v9" in res.sources else {}),
                     **({"leak": res.sources["leak"], "p_leak": res.scores.get("p_leak")} if "leak" in res.sources else {}),
                     **({"pending": pending_reasons(res)} if res.status == "unscored" else {})})
        chosen.append(str(root / "generations" / run / unit))
    out.write_text("".join(json.dumps(x) + "\n" for x in recs))
    out.with_suffix(".units").write_text("\n".join(chosen) + "\n")
    acc = sum(v for k, v in stats.items() if k.startswith("accepted"))
    print(f"{acc}/{len(recs)} accepted; {dict(sorted(stats.items()))} -> {out}")
    why = collections.Counter(p for x in recs for p in x.get("pending", []))
    if why:
        print(f"unscored because of: {dict(why.most_common())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
