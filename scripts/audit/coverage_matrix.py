#!/usr/bin/env python3
"""Check-coverage matrix over the released pairs (review weakness 3): for every released pair, which gate checks were
applicable AND scored, which fell back, which were disabled, and whether the VLM motion rescue was used.

    python scripts/audit/coverage_matrix.py                                   # v8r: outputs/tmp/coverage/scan_v8r.jsonl
    python scripts/audit/coverage_matrix.py --scan outputs/tmp/coverage/scan_v9.jsonl --tag v9   # after scan_checks.py --rule v9

Per released pair (decision == accepted):
  camera    sift = SIFT view error scored (match_frac >= 0.5); struct = structural fallback; none = no view check
  motion    v8 = symmetric motion check scored; v7 = GT/pseudo-GT pck fallback scored; off = pck skipped (tracker
            ceiling too low) -> no motion evidence
  object    obj_traj_err scored / skipped (object pseudo-GT failed self-consistency or absent)
  edit      p_edit scored;  exposure: luma scored
  rescue    accepted only because the VLM overturned a motion reject outside the applicability domain
  domain    inside / outside the motion applicability domain
  all checks applicable = camera, motion, object, edit and exposure all scored (any motion source); otherwise
  partial evidence. "strict" = all applicable AND motion by v8 AND inside the domain AND no rescue.
  v9 keys (ghost p_arm, temporal warp) are counted when present (rule v9 scans, or the v9 preview of a v8r scan).
Writes <out>/coverage[_tag].json, REPORT[_tag].md, tab_coverage[_tag].tex.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
COLL = {"rt": "RoboTwin", "robotwin": "RoboTwin", "robocasa": "RoboCasa", "rh20t": "RH20T", "table30": "Table30",
        "oxe_bridge": "OXE-Bridge", "oxe_fractal": "OXE-Fractal", "robomind2": "RoboMIND 2.0", "dexora": "Dexora",
        "droid": "DROID", "realsource": "RealSource", "agibot": "AgiBot", "galaxea": "Galaxea"}


def fin(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def unit_cov(r: dict) -> dict:
    sc, sk = r.get("scores") or {}, set(r.get("skipped") or [])
    cam = r.get("view_mode") or "none"
    if r.get("motion") == "v8":
        mot = "v8"
    elif r.get("motion") == "v7_pck_fallback" and "pck_0.05" not in sk and fin(sc.get("pck_0.05")):
        mot = "v7"
    else:
        mot = "off"
    obj = "obj_traj_err" not in sk and fin(sc.get("obj_traj_err"))
    edit = "p_edit" not in sk and fin(sc.get("p_edit"))
    expo = "luma" not in sk and fin(sc.get("luma"))
    v9 = r.get("v9_preview") or {}
    ghost = fin(sc.get("p_arm")) or fin(v9.get("p_arm"))
    temporal = any(fin(sc.get(k)) or fin(v9.get(k)) for k in ("v9_warp_robot", "v9_warp_bg_rel"))
    allapp = cam != "none" and mot != "off" and obj and edit and expo
    inside = r.get("boundary") == []
    rescued = r.get("motion_rescue") == "rescued"
    return {"cam": cam, "mot": mot, "obj": obj, "edit": edit, "expo": expo, "ghost": ghost, "temporal": temporal,
            "all": allapp, "inside": inside, "rescued": rescued, "strict": allapp and mot == "v8" and inside and not rescued,
            "pseudo": r["src"].get("gt_source") == "pseudo", "real": bool(r["src"].get("real")),
            "robot_ok": r["src"].get("robot_ok"), "object_ok": r["src"].get("object_ok")}


def agg(rows: list) -> dict:
    n = len(rows)
    c = collections.Counter()
    for u in rows:
        c[f"cam_{u['cam']}"] += 1
        c[f"mot_{u['mot']}"] += 1
        for k in ("obj", "edit", "expo", "ghost", "temporal", "all", "inside", "rescued", "strict", "pseudo", "real"):
            c[k] += bool(u[k])
        c["object_pgt_failed"] += u["pseudo"] and u["object_ok"] is False
        c["robot_pgt_failed"] += u["pseudo"] and u["robot_ok"] is False
    return {"released": n, **{k: c[k] for k in sorted(c)}, "partial": n - c["all"],
            "pct_all": round(100 * c["all"] / n, 1) if n else None, "pct_strict": round(100 * c["strict"] / n, 1) if n else None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", default=str(REPO / "outputs/tmp/coverage/scan_v8r.jsonl"))
    ap.add_argument("--out", default=str(REPO / "outputs/tmp/coverage"))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = Path(a.out)
    sfx = f"_{a.tag}" if a.tag else ""
    scan = [json.loads(x) for x in open(a.scan)]
    rel = [r for r in scan if r["decision"] == "accepted"]
    U = [(r, unit_cov(r)) for r in rel]
    keys = {"collection": lambda r: COLL.get(r["src"].get("domain"), r["src"].get("domain")),
            "embodiment": lambda r: r["src"].get("embodiment") or "?",
            "family": lambda r: r["family"], "source type": lambda r: "real" if r["src"].get("real") else "sim"}
    res = {"scan": a.scan, "released": len(rel), "units_scanned": len(scan),
           "decisions": dict(collections.Counter(r["decision"] for r in scan)), "total": agg([u for _, u in U])}
    for name, key in keys.items():
        groups = collections.defaultdict(list)
        for r, u in U:
            groups[str(key(r))].append(u)
        res[name] = {k: agg(v) for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))}
    # collection -> sim/real for the table
    coll_real = {}
    for r, u in U:
        coll_real.setdefault(keys["collection"](r), u["real"])
    res["collection_is_real"] = coll_real
    (out / f"coverage{sfx}.json").write_text(json.dumps(res, indent=1))

    T = res["total"]
    def pc(x, n):
        return f"{100 * x / n:.1f}%" if n else "–"
    md = [f"# Check coverage over released pairs{(' (' + a.tag + ')') if a.tag else ''}", "",
          f"Scan: `{a.scan}`; {len(scan)} units, {len(rel)} released.", "",
          "## Headline", "",
          f"- All five checks applicable and scored (camera, motion, object, edit, exposure): {T['all']} ({pc(T['all'], T['released'])}); "
          f"partial evidence: {T['partial']} ({pc(T['partial'], T['released'])}).",
          f"- Strict tier (all applicable + v8 motion + inside the motion domain + no VLM rescue): {T['strict']} ({pc(T['strict'], T['released'])}).",
          f"- Camera: SIFT {T.get('cam_sift', 0)}, structural fallback {T.get('cam_struct', 0)}, none {T.get('cam_none', 0)}.",
          f"- Motion: v8 {T.get('mot_v8', 0)}, v7 pck fallback {T.get('mot_v7', 0)}, no motion evidence {T.get('mot_off', 0)}; "
          f"inside domain {T['inside']}; accepted via VLM rescue {T['rescued']}.",
          f"- Object trajectory scored {T['obj']} ({pc(T['obj'], T['released'])}); edit judge {T['edit']}; exposure {T['expo']}.",
          f"- Pseudo-GT (real, non-DROID) sources {T['pseudo']}; with object pseudo-GT failed {T['object_pgt_failed']}, robot pseudo-GT failed {T['robot_pgt_failed']}.",
          f"- v9 keys present: ghost {T['ghost']}, temporal {T['temporal']} (preview, not part of the v8r decision)." if not a.tag else "", ""]
    cols = ["released", "cam_sift", "cam_struct", "cam_none", "mot_v8", "mot_v7", "mot_off", "inside", "rescued", "obj",
            "edit", "expo", "ghost", "temporal", "all", "partial", "pct_all", "strict", "pct_strict"]
    for name in keys:
        md += [f"## By {name}", "", "| " + name + " | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for k, v in res[name].items():
            md.append(f"| {k} | " + " | ".join(str(v.get(c, 0)) for c in cols) + " |")
        md.append("")
    (out / f"REPORT{sfx}.md").write_text("\n".join(md))

    def row(name, v):
        n = v["released"]
        p = lambda x: f"{100 * x / n:.0f}" if n else "--"  # noqa: E731
        return (f"{name} & {n:,} & {p(v.get('cam_sift', 0))} / {p(v.get('cam_struct', 0))} & "
                f"{p(v.get('mot_v8', 0))} / {p(v.get('mot_v7', 0))} / {p(v.get('mot_off', 0))} & {p(v['rescued'])} & "
                f"{p(v['obj'])} & {p(v['edit'])} & {p(v['expo'])} & {p(v['all'])} & {p(v['strict'])} \\\\").replace(",", "{,}")
    tex = [r"% generated by scripts/audit/coverage_matrix.py from " + Path(a.scan).name + "; do not edit by hand",
           r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
           r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{@{}lrcccccccc@{}}", r"\toprule",
           r"Collection & Released & Camera & Motion & Rescue & Object & Edit & Expo. & All & Strict \\",
           r" & & SIFT/struct & v8/v7/none & & & & & checks & tier \\", r"\midrule"]
    for real in (False, True):
        for k, v in res["collection"].items():
            if bool(coll_real.get(k)) == real:
                tex.append(row(k, v))
        tex.append(r"\midrule")
    tex += [row("All", T), r"\bottomrule", r"\end{tabular}}",
            r"\caption{Check coverage over the " + f"{T['released']:,}".replace(",", "{,}") + r" released pairs (percent of each "
            r"collection's released pairs; simulated collections above, real below). Camera: SIFT view error or the structural "
            r"fallback. Motion: symmetric v8 check, pseudo-GT PCK fallback, or no motion evidence. Rescue: accepted after the "
            r"VLM overturned a motion reject outside the applicability domain. All checks: camera, motion, object, edit and exposure "
            r"all scored. Strict tier: all checks with v8 motion inside the applicability domain and no rescue.}",
           r"\label{tab:coverage}", r"\end{table}"]
    (out / f"tab_coverage{sfx}.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md[4:12]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
