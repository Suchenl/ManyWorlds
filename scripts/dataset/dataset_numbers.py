#!/usr/bin/env python3
"""Every dataset number of the paper and the project page, from one merged release (scripts/dataset/merge_release.py).

    PY=python
    nice -n 15 $PY scripts/dataset/dataset_numbers.py [--release <W>/release/v11_all]

Reads <release>/{RELEASE.json, manifest.jsonl, attempt_costs.jsonl} (and, for the gate-snapshot rows that the manifest
does not carry, the pick files named in the release spec). Writes
  assets/paper/gen_numbers.tex           \\newcommand macros (\\input by preamble.tex) incl. table bodies
  project_page/data/numbers.json         the same numbers for the page ({{key}} placeholders, tables)
  outputs/tmp/merge/dataset_numbers.json everything, unrounded
The audit frame (the requests the held-out audits sample from) is the part filter recorded in RELEASE.json.
"""

from __future__ import annotations
import os

import argparse
import collections
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REL = Path(os.path.expandvars("${MANYWORLDS_OUTPUT}/release/v11_all"))
TEX = REPO / "assets/paper/gen_numbers.tex"
PAGE = REPO / "project_page/data/numbers.json"
DUMP = REPO / "outputs/tmp/merge/dataset_numbers.json"

FAMS = [("scene", "Scene"), ("lighting", "Lighting"), ("material", "Material"), ("clutter", "Distract"),
        ("robot_appearance", "Robot"), ("object", "Object")]
FAM_LABEL = {"scene": "Scene", "lighting": "Lighting", "material": "Material", "clutter": "Distract.",
             "robot_appearance": "Robot app.", "object": "Object"}
VARS = [("mild", "Mild"), ("moderate", "Moderate"), ("strong", "Strong")]
# rejection causes, in table order (Start = start-state / goal-leak check, Vis. = robot visibility / brightness)
CHECKS = [("Start", "Start", {"p_leak"}), ("Cam", "Cam.", {"struct_err", "view_err"}),
          ("Mot", "Mot.", {"motion_sym_pck03", "pck_0.05"}), ("Obj", "Obj.", {"obj_traj_err"}),
          ("Edit", "Edit", {"p_edit"}), ("Ghost", "Ghost", {"p_arm"}),
          ("Temp", "Temp.", {"v9_warp_bg_rel", "v9_warp_robot"}), ("Vis", "Vis.", {"luma", "robot_dr"})]
SNAP_LABEL = {"v8": r"v8: symmetric motion, no rescue", "v8r": r"v8r, final", "v9": r"v9: $+$ghost, temporal, visibility",
              "v10": r"v10: v9 $-$rescue", "v11": r"v11: v10 $+$start state (released)",
              "v7": r"v7: PCK$_{0.05}$ vs.\ source keypoints"}
SNAP_USE = {"v7": "first production pass", "v8": r"Table~\ref{tab:motion-rules}", "v8r": "audit baseline",
            "v9": "chosen on model labels", "v10": r"dev.\ 400, fresh test 1", "v11": r"dev.\ 400 (bar), fresh test 2"}
SNAP_MACRO = {"v7": "Seven", "v8": "Eight", "v8r": "EightR", "v9": "Nine", "v10": "Ten", "v11": "Eleven"}


# Combined and policy-pool subsets tag collections by their lowercase domain key; report one row per dataset.
COLL_CANON = {"robotwin": "RoboTwin", "robocasa": "RoboCasa", "table30": "Table30", "rh20t": "RH20T", "droid": "DROID",
              "agibot": "AgiBot", "oxe_fractal": "OXE-Fractal", "realsource": "RealSource", "dexora": "Dexora",
              "oxe_bridge": "OXE-Bridge", "galaxea": "Galaxea", "robomind2": "RoboMIND 2.0", "MolmoAct2-BimanualYAM": "YAM (MolmoAct2)"}


def tnum(x: int) -> str:
    return f"{x:,}".replace(",", "{,}")


def pct(a: float, b: float, nd: int = 1) -> float:
    return round(100 * a / b, nd) if b else 0.0


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line in open(path):
        d = json.loads(line)
        g = d.get("generator") or {}
        rows.append({
            "unit": d["unit_id"], "subset": d.get("subset"), "decision": d["decision"],
            "run": d["picked_run"], "fam": d["edit_family"], "var": d["variant"], "coll": COLL_CANON.get(d["collection"], d["collection"]),
            "emb": d["embodiment"], "real": d["sim_or_real"] == "real", "src": d["source_id"],
            "source_json": d.get("source_json"), "ev": d["evidence"], "failed": set(d["gate"]["failed"] or []),
            "view_mode": d["gate"].get("view_mode"), "frames": g.get("frames") or 0, "fps": g.get("fps") or 24,
            "by_gate": {k: v["decision"] for k, v in (d.get("decisions_by_gate") or {}).items()}})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", default=str(REL))
    ap.add_argument("--tex", default=str(TEX))
    ap.add_argument("--page", default=str(PAGE))
    a = ap.parse_args()
    rel_dir = Path(a.release)
    release = json.loads((rel_dir / "RELEASE.json").read_text())
    spec = json.loads(Path(release["builder"]["spec"]).read_text())
    rows = load_rows(rel_dir / "manifest.jsonl")
    costs = [json.loads(x) for x in open(rel_dir / "attempt_costs.jsonl")]
    frame_of = {}
    for p in spec["parts"]:
        f = p.get("audit_frame")
        frame_of[p["name"]] = f
    frame_filter = [f for f in frame_of.values() if f]
    in_frame = (lambda r: any(r.get(f["field"]) == f["value"] for f in frame_filter))
    N, M = {}, {}           # N: tex/page display strings; M: raw values

    def put(key: str, raw, tex: str | None = None, page: str | None = None) -> None:
        M[key] = raw
        N[key] = (tex if tex is not None else str(raw), page if page is not None else (tex or str(raw)).replace("{,}", ","))

    def put_int(key: str, x: int) -> None:
        put(key, x, tnum(x), f"{x:,}")

    def put_pct(key: str, x: float, nd: int = 1) -> None:
        put(key, x, f"{x:.{nd}f}")

    n = len(rows)
    dec = collections.Counter(r["decision"] for r in rows)
    rel = [r for r in rows if r["decision"] == "released"]
    rej = [r for r in rows if r["decision"] == "rejected"]
    put_int("nGen", n)
    put_int("nRel", dec["released"])
    put("nRelK", round(dec["released"] / 1000))
    put_int("nRej", dec["rejected"])
    put_int("nUnsc", dec["unscored"])
    put_pct("pRel", pct(dec["released"], n))
    put_pct("pRelExact", pct(dec["released"], n, 2), 2)
    srcs = {r["src"] for r in rows}
    put_int("nSrc", len(srcs))
    put_int("nSrcRel", len({r["src"] for r in rel}))
    put("nEmb", len({r["emb"] for r in rows}))
    put("nColl", len({r["coll"] for r in rows}))
    put("nEmbRel", len({r["emb"] for r in rel}))
    put("nCollRel", len({r["coll"] for r in rel}))
    put("nFam", len({p for r in rows for p in r["fam"].split("+")}))
    put_int("nCombo", sum("+" in r["fam"] for r in rows))
    put_int("nRelCombo", sum("+" in r["fam"] for r in rel))
    src_coll = {r["src"]: (r["coll"], r["real"]) for r in rows}
    put_int("nSrcRoboTwin", sum(c == "RoboTwin" for c, _ in src_coll.values()))
    put_int("nSrcRoboCasa", sum(c == "RoboCasa" for c, _ in src_coll.values()))
    put_int("nSrcRealColl", sum(real for _, real in src_coll.values()))
    put("nCollReal", len({r["coll"] for r in rows if r["real"]}))
    put("nCollSim", len({r["coll"] for r in rows if not r["real"]}))
    put("pRelPerTraj", round(dec["released"] / len({r["src"] for r in rel}), 1),
        f"{dec['released'] / len({r['src'] for r in rel}):.1f}")
    put_int("nSim", sum(not r["real"] for r in rows))
    put_int("nReal", sum(r["real"] for r in rows))
    put_int("nRelSim", sum(not r["real"] for r in rel))
    put_int("nRelReal", sum(r["real"] for r in rel))
    # request scheme: six families x up to three strengths per source
    req_per_src = collections.Counter(r["src"] for r in rows)
    put("nReqPerSrcMax", max(req_per_src.values()))
    obj_src = {r["src"] for r in rows if r["fam"] == "object"}
    put_int("nSrcNoObj", len(srcs - obj_src))
    put_int("nSrcObj", len(obj_src))
    fv_units = collections.Counter((r["fam"], r["var"]) for r in rows)

    # attempts, retries and first-attempt pass, from the attempt cost table (billing tags, run order of the spec)
    order = {}
    for p in spec["parts"]:
        for i, run in enumerate(p["costs"]["run_order"]):
            order.setdefault(run, i)
    retry_runs = {"h3_sv_turbo_s1": 1, "h3_sv_turbo_s2": 2}
    first = {}
    by_unit = collections.defaultdict(list)
    for c in costs:
        by_unit[c["unit_id"]].append(c)
        if c["billing"] != "superseded":
            if c["unit_id"] not in first or order[c["run"]] < order[first[c["unit_id"]]]:
                first[c["unit_id"]] = c["run"]
    rel_first = sum(r["run"] == first.get(r["unit"]) for r in rel)
    put_pct("pFirst", pct(rel_first, n))
    rel_by_retry = collections.Counter(retry_runs.get(r["run"], 0) for r in rel)
    put_pct("pRetryOne", pct(rel_by_retry[1], n))
    put_int("nRetryTwo", rel_by_retry[2])
    seed_retry_units = {c["unit_id"] for c in costs if c["run"] in retry_runs}
    put_int("nSeedRetryUnits", len(seed_retry_units))
    frame_units = {r["unit"] for r in rows if in_frame(r)}
    put_int("nSeedRetryOutsideFrame", len(seed_retry_units - frame_units))
    put_pct("pRetryOneFrame", pct(rel_by_retry[1], len(frame_units)))
    rel_first_frame = sum(r["run"] == first.get(r["unit"]) for r in rel if r["unit"] in frame_units)
    put_pct("pFirstFrame", pct(rel_first_frame, len(frame_units)))
    put_int("nGhostFixAttempts", sum(c["run"] == "h3_sv_turbo_gf" for c in costs))

    # video: generated frames of released pairs (hours at the generator fps) and the source clips they come from
    put("nRelFramesM", round(sum(r["frames"] for r in rel) / 1e6, 2))
    put("nRelFrames", f"{sum(r['frames'] for r in rel) / 1e6:.1f}M")
    hours = sum(r["frames"] / r["fps"] for r in rel) / 3600
    put("nRelHours", round(hours), f"{hours:.0f}")
    put("nRelHoursExact", round(hours, 1))
    src_len = {}
    for r in rel:
        s = r["source_json"]
        if s and s not in src_len:
            j = json.loads(Path(s).read_text())
            src_len[s] = (j["num_frames"], j["fps"])
    shours = sum(src_len[r["source_json"]][0] / src_len[r["source_json"]][1] for r in rel if r["source_json"]) / 3600
    put("nSrcHours", round(shours), f"{shours:.0f}")
    put("nSrcHoursExact", round(shours, 1))
    put("nSrcFramesM", round(sum(src_len[r["source_json"]][0] for r in rel if r["source_json"]) / 1e6, 2))

    # GPU time: every render attempt (incl. seed retries, ghost-fix re-renders and renders superseded by a re-render)
    comp = {k: sum(c.get(k) or 0.0 for c in costs) / 3600 for k in
            ("render_s", "verify_s", "motion_s", "metrics_s", "ghost_s", "leak_s")}
    gpu_h = sum(comp.values())
    verify_h = gpu_h - comp["render_s"]
    natt = len(costs)
    put_int("nAttempts", natt)
    put_int("nAttemptsExtra", natt - n)
    put("pAttPerUnit", round(natt / n, 2), f"{natt / n:.2f}")
    put_int("nSuperseded", sum(c["billing"] == "superseded" for c in costs))
    put_int("nRenderLogged", sum(c["render_s"] is not None for c in costs))
    put_int("nMotionLogged", sum(c["motion_s"] is not None for c in costs))
    put("nGPUh", round(gpu_h, 1), tnum(round(gpu_h)) if gpu_h >= 1000 else f"{gpu_h:.0f}")
    put("nGPUhExact", round(gpu_h, 1), f"{gpu_h:,.1f}".replace(",", "{,}"))
    put("nGPUhRender", round(comp["render_s"], 1), f"{comp['render_s']:,.1f}".replace(",", "{,}"))
    put("nGPUhVerify", round(verify_h, 1), f"{verify_h:,.1f}".replace(",", "{,}"))
    for k, name in (("verify_s", "Score"), ("motion_s", "Motion"), ("metrics_s", "Temporal"), ("ghost_s", "Ghost"),
                    ("leak_s", "Start")):
        put(f"nGPUh{name}", round(comp[k], 1), f"{comp[k]:,.1f}".replace(",", "{,}"))
    put("nRenderSPerAtt", round(3600 * comp["render_s"] / natt), f"{3600 * comp['render_s'] / natt:.0f}")
    put("nVerifySPerAtt", round(3600 * verify_h / natt), f"{3600 * verify_h / natt:.0f}")
    put("nSPerAtt", round(3600 * gpu_h / natt), f"{3600 * gpu_h / natt:.0f}")
    put("nPerGPUh", round(dec["released"] / gpu_h, 1), f"{dec['released'] / gpu_h:.1f}")
    put("nPerGPUhExact", round(dec["released"] / gpu_h, 2), f"{dec['released'] / gpu_h:.2f}")
    put("nAttPerGPUh", round(natt / gpu_h), f"{natt / gpu_h:.0f}")
    put("nUnitsPerGPUh", round(n / gpu_h, 1), f"{n / gpu_h:.1f}")
    # the accounting used before the merge (attempts up to the picked one), kept for the record
    pre = [c for c in costs if c["billing"] == "prefix"]
    pre_h = sum(sum(c.get(k) or 0.0 for k in ("render_s", "verify_s", "motion_s", "metrics_s", "ghost_s", "leak_s"))
                for c in pre) / 3600
    M["gpu_prefix_accounting"] = {"attempts": len(pre), "gpu_h": round(pre_h, 1),
                                  "released_per_gpu_h": round(dec["released"] / pre_h, 2)}

    # rejection causes and domains
    for key, _, ks in CHECKS:
        put(f"pRej{key}", round(pct(sum(bool(r["failed"] & ks) for r in rej), len(rej))),
            f"{pct(sum(bool(r['failed'] & ks) for r in rej), len(rej)):.0f}")
    dom = collections.defaultdict(collections.Counter)
    for r in rows:
        for k in ("Real" if r["real"] else "Sim", *(["RoboTwin"] if r["coll"] == "RoboTwin" else [])):
            dom[k][r["decision"]] += 1
    for k, c in dom.items():
        put(f"pRel{k}", round(pct(c["released"], sum(c.values()))), f"{pct(c['released'], sum(c.values())):.0f}")
    rt = [r for r in rej if r["coll"] == "RoboTwin"]
    put("pRTRejMot", round(pct(sum(bool(r["failed"] & CHECKS[2][2]) for r in rt), len(rt))),
        f"{pct(sum(bool(r['failed'] & CHECKS[2][2]) for r in rt), len(rt)):.0f}")

    # family x strength
    fam_rows, fam_json = [], []
    fv = collections.defaultdict(collections.Counter)
    for r in rows:
        fv[(r["fam"], r["var"])][r["decision"]] += 1
        fv[(r["fam"], "all")][r["decision"]] += 1
        fv[("all", r["var"])][r["decision"]] += 1
    for v, V in VARS:
        c = fv[("all", v)]
        put(f"pRel{V}", round(pct(c["released"], sum(c.values()))), f"{pct(c['released'], sum(c.values())):.0f}")
    uns = []
    for f, F in FAMS:
        c = fv[(f, "all")]
        nf = sum(c.values())
        uns.append(c["unscored"])
        put(f"pRel{F}", round(pct(c["released"], nf)), f"{pct(c['released'], nf):.0f}")
        put_int(f"nUnits{F}", nf)
        rates = {}
        for v, V in VARS:
            cv = fv[(f, v)]
            rates[v] = pct(cv["released"], sum(cv.values()))
            put(f"pRel{F}{V}", round(rates[v]), f"{rates[v]:.0f}")
            put_int(f"nUnits{F}{V}", sum(cv.values()))
        fr = [r for r in rej if r["fam"] == f]
        share = {k: pct(sum(bool(r["failed"] & ks) for r in fr), len(fr)) for k, _, ks in CHECKS}
        top = max(share, key=share.get)
        cells = [(r"\textbf{%d}" if k == top else "%d") % round(share[k]) for k, _, _ in CHECKS]
        fam_rows.append(f"{FAM_LABEL[f]} & {tnum(nf)} & {tnum(c['released'])} & {pct(c['released'], nf):.1f} & "
                        + " & ".join(f"{rates[v]:.0f}" for v, _ in VARS) + " & " + " & ".join(cells) + r" \\")
        fam_json.append({"family": f, "units": nf, "released": c["released"], "rejected": c["rejected"],
                         "unscored": c["unscored"], "rate": pct(c["released"], nf),
                         "rate_by_strength": {v: round(rates[v], 1) for v, _ in VARS},
                         "units_by_strength": {v: sum(fv[(f, v)].values()) for v, _ in VARS},
                         "rejected_share": {k: round(share[k], 1) for k, _, _ in CHECKS}})
    combo_rows = [r for r in rows if "+" in r["fam"]]
    if combo_rows:
        cc = collections.Counter(r["decision"] for r in combo_rows)
        cr = [r for r in combo_rows if r["decision"] == "rejected"]
        share = {k: pct(sum(bool(r["failed"] & ks) for r in cr), len(cr)) for k, _, ks in CHECKS} if cr else {}
        top = max(share, key=share.get) if share else ""
        cells = [(r"\textbf{%d}" if k == top else "%d") % round(share.get(k, 0)) for k, _, _ in CHECKS]
        nf = len(combo_rows)
        fam_rows.append(f"Compositional & {tnum(nf)} & {tnum(cc['released'])} & {pct(cc['released'], nf):.1f} & "
                        + " & ".join("--" for _ in VARS) + " & " + " & ".join(cells) + r" \\")
        fam_json.append({"family": "compositional", "units": nf, "released": cc["released"],
                         "rejected": cc["rejected"], "unscored": cc["unscored"], "rate": pct(cc["released"], nf),
                         "rejected_share": {k: round(share.get(k, 0), 1) for k, _, _ in CHECKS}})
    allrates = " & ".join(f"{pct(fv[('all', v)]['released'], sum(fv[('all', v)].values())):.0f}" for v, _ in VARS)
    fam_rows.append(r"\midrule")
    fam_rows.append(f"All & {tnum(n)} & {tnum(dec['released'])} & {pct(dec['released'], n):.1f} & {allrates} & "
                    + " & ".join(f"{pct(sum(bool(r['failed'] & ks) for r in rej), len(rej)):.0f}"
                                 for _, _, ks in CHECKS) + r" \\")
    four = [round(pct(fv[(f, "all")]["released"], sum(fv[(f, "all")].values())))
            for f in ("material", "clutter", "robot_appearance", "object")]
    put("pRelFourMin", min(four))
    put("pRelFourMax", max(four))
    put("nUnscFamMin", min(uns))
    put("nUnscFamMax", max(uns))
    sc = [r for r in rows if r["fam"] == "scene"]
    put("pSceneECC", round(pct(sum(r["view_mode"] == "struct" for r in sc), len(sc))),
        f"{pct(sum(r['view_mode'] == 'struct' for r in sc), len(sc)):.0f}")
    lm = [r for r in rej if r["fam"] == "lighting" and r["var"] == "mild"]
    put("pLightMildRejEdit", round(pct(sum("p_edit" in r["failed"] for r in lm), len(lm))),
        f"{pct(sum('p_edit' in r['failed'] for r in lm), len(lm)):.0f}")

    # evidence tiers and check coverage
    cov = collections.defaultdict(collections.Counter)
    for r in rel:
        e = r["ev"]
        for k in (r["coll"], "Real" if r["real"] else "Simulated", "All"):
            cov[k]["n"] += 1
            cov[k]["all"] += bool(e.get("all_checks"))
            cov[k]["strict"] += bool(e.get("strict"))
            cov[k]["obj_missing"] += not e.get("object_scored")
            cov[k]["mot_v7"] += e.get("motion") == "v7"
            cov[k]["mot_off"] += e.get("motion") not in ("v8", "v7")
            cov[k]["cam_struct"] += e.get("camera") == "struct"
    real_coll = {r["coll"]: r["real"] for r in rows}
    sim_c = sorted((k for k in real_coll if not real_coll[k]), key=lambda k: -cov[k]["n"])
    real_c = sorted((k for k in real_coll if real_coll[k]), key=lambda k: -cov[k]["n"])
    cov_rows, cov_json = [], []
    for k in sim_c + real_c + ["Simulated", "Real", "All"]:
        c = cov[k]
        if k in (real_c[:1] + ["Simulated"]):
            cov_rows.append(r"\midrule")
        cov_rows.append(f"{k} & {tnum(c['n'])} & {pct(c['all'], c['n']):.1f} & {pct(c['strict'], c['n']):.1f} \\\\")
        cov_json.append({"collection": k, "released": c["n"], "all_checks_pct": pct(c["all"], c["n"]),
                         "strict_pct": pct(c["strict"], c["n"]), "real": real_coll.get(k)})
    a_ = cov["All"]
    put_pct("pAllChecks", pct(a_["all"], a_["n"]))
    put_pct("pPartial", round(100 - pct(a_["all"], a_["n"]), 1))
    put_pct("pStrict", pct(a_["strict"], a_["n"]))
    for k, name in (("obj_missing", "ObjMissing"), ("mot_v7", "MotVseven"), ("mot_off", "MotNone"),
                    ("cam_struct", "CamStruct")):
        put(f"pEv{name}", round(pct(a_[k], a_["n"])), f"{pct(a_[k], a_['n']):.0f}")
    tiers = collections.Counter(r["ev"].get("tier") for r in rel)
    M["released_tiers"] = dict(tiers)

    # collections and embodiments
    ce = collections.defaultdict(collections.Counter)
    for r in rows:
        ce[("coll", r["coll"])][r["decision"]] += 1
        ce[("emb", r["emb"])][r["decision"]] += 1
    coll_json = [{"collection": k[1], "units": sum(c.values()), "released": c["released"],
                  "rate": pct(c["released"], sum(c.values())), "real": real_coll[k[1]]}
                 for k, c in sorted(ce.items(), key=lambda kv: -sum(kv[1].values())) if k[0] == "coll"]
    emb_json = [{"embodiment": k[1], "units": sum(c.values()), "released": c["released"],
                 "rate": pct(c["released"], sum(c.values()))}
                for k, c in sorted(ce.items(), key=lambda kv: -sum(kv[1].values())) if k[0] == "emb"]

    # gate snapshots on the same requests: manifest decisions_by_gate + pick files named in the spec
    snaps = {}
    for g in ("v8r", "v9", "v10", "v11"):
        c = collections.Counter(r["by_gate"].get(g) for r in rows)
        if sum(c.values()) == n and None not in c:
            snaps[g] = (c["released"], c["unscored"], n)
    for g, files in (spec.get("snapshot_picks") or {}).items():
        c, units = collections.Counter(), set()
        for f in files:
            for line in open(f):
                d = json.loads(line)
                units.add(d["unit"])
                c[d["status"]] += 1
        snaps[g] = (c["accepted"], c["unscored"], len(units))
    snap_rows, snap_json = [], []
    for g in ("v7", "v8", "v8r", "v9", "v10", "v11"):
        if g not in snaps:
            continue
        r_, u_, nn = snaps[g]
        lab, rate = SNAP_LABEL[g], f"{pct(r_, nn):.1f}\\%"
        mark = "" if nn == n else "$^{\\ddagger}$"
        cells = [lab + mark, tnum(r_), rate, tnum(u_), SNAP_USE[g]]
        if g == "v11":
            cells = [r"\textbf{%s}" % x for x in cells[:3]] + cells[3:]
        snap_rows.append(" & ".join(cells) + r" \\")
        snap_json.append({"gate": g, "released": r_, "rate": pct(r_, nn), "unscored": u_, "units": nn})
        if nn == n:
            put_int("nRelGate" + SNAP_MACRO[g], r_)
            put_pct("pRelGate" + SNAP_MACRO[g], pct(r_, nn))

    # audit frame (where the held-out audits sample from)
    fr = [r for r in rows if in_frame(r)]
    fc = collections.Counter(r["decision"] for r in fr)
    put_int("nFrame", len(fr))
    put_int("nFrameRel", fc["released"])
    put_pct("pFrameRel", pct(fc["released"], len(fr)))
    put_int("nFrameScored", len(fr) - fc["unscored"])

    # ---------------------------------------------------------------- write
    tex = ["% GENERATED by scripts/dataset/dataset_numbers.py from " + str(rel_dir) + " -- do not edit by hand.",
           f"% release: {release['release']}; RELEASE.json parts: "
           + ", ".join(f"{p['name']} ({p['units']} units)" for p in release["parts"])]
    for k, (t, _) in N.items():
        tex.append(f"\\newcommand{{\\{k}}}{{{t}\\xspace}}")
    tex.append("% Table bodies")
    tex.append("\\newcommand{\\genFamilyRows}{%\n" + "\n".join(fam_rows) + "}")
    tex.append("\\newcommand{\\genCoverageRows}{%\n" + "\n".join(cov_rows) + "}")
    tex.append("\\newcommand{\\genSnapshotRows}{%\n" + "\n".join(snap_rows) + "}")
    Path(a.tex).write_text("\n".join(tex) + "\n")
    page = {"_generated_by": "scripts/dataset/dataset_numbers.py", "_release": str(rel_dir),
            "values": {k: p for k, (_, p) in N.items()},
            "families": fam_json, "coverage": cov_json, "collections": coll_json, "embodiments": emb_json,
            "snapshots": snap_json}
    Path(a.page).write_text(json.dumps(page, indent=1, ensure_ascii=False) + "\n")
    DUMP.parent.mkdir(parents=True, exist_ok=True)
    DUMP.write_text(json.dumps({"raw": M, **{k: v for k, v in page.items() if not k.startswith("_")}}, indent=1,
                               default=str) + "\n")
    for k, (t, _) in N.items():
        print(f"{k:24s} {t}")
    print(json.dumps(M["gpu_prefix_accounting"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
