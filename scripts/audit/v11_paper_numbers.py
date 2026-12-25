import os
#!/usr/bin/env python3
"""Paper / page numbers for release rule v11 on the main set (30,914 units), from the v11 pick
(<W>/tmp/gate_v11_all.jsonl, picked attempt fixed to v10's) and the v10 coverage scan (same attempts).

    nice -n 15 python3 outputs/tmp/precision/v11_paper_numbers.py      # from projects/ManyWorlds

Each v10 number is recomputed from gate_v10pre_all.jsonl the same way as a check against the paper's v10 text.
Writes outputs/tmp/precision/v11_paper_numbers.json, v11_coverage_rows.tex and
<paper>/fig/assets/frames/{dataset_stats_v11.json, fail_modes_v11.json} when --paper is given.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(os.path.expandvars("${MANYWORLDS_REPO}"))
W = Path(os.path.expandvars("${MANYWORLDS_OUTPUT}/prod"))
OUT = REPO / "outputs/tmp/precision"
COV = REPO / "outputs/tmp/coverage"
sys.path.insert(0, str(REPO / "scripts/audit"))
from coverage_matrix import COLL, unit_cov  # noqa: E402

GROUP = {"motion": {"motion_sym_pck03", "pck_0.05"}, "view": {"struct_err", "view_err"},
         "temporal": {"v9_warp_bg_rel", "v9_warp_robot"}, "edit": {"p_edit"}, "leak": {"p_leak"}, "ghost": {"p_arm"},
         "obj_traj": {"obj_traj_err"}, "brightness": {"luma"}}


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def stats(rows, src_real):
    n = len(rows)
    st = collections.Counter(r["status"] for r in rows)
    acc = [r for r in rows if r["status"] == "accepted"]
    rej = [r for r in rows if r["status"] == "rejected"]
    share = {g: round(100 * sum(bool(set(r["failed"]) & ks) for r in rej) / len(rej), 1) for g, ks in GROUP.items()}
    fam = collections.defaultdict(collections.Counter)
    for r in rows:
        fam[r["family"]][r["status"] == "accepted"] += 1
    dom = collections.defaultdict(collections.Counter)
    for r in rows:
        s = r["unit"].split("__")[0]
        d = "rt" if s.startswith("rt-") else ("real" if src_real.get(s, True) else "sim")
        dom["real" if src_real.get(s, True) else "sim"][r["status"] == "accepted"] += 1
        if d == "rt":
            dom["robotwin"][r["status"] == "accepted"] += 1
    rt_rej = [r for r in rej if r["unit"].startswith("rt-")]
    by_att = collections.Counter(r["attempt"] for r in acc)
    return {"units": n, "status": dict(st), "release_pct": round(100 * len(acc) / n, 2),
            "first_attempt_pct": round(100 * by_att[0] / n, 2), "accepted_by_attempt": dict(by_att),
            "retry1_points": round(100 * by_att[1] / n, 2), "rejected_share_pct": share,
            "family_pct": {f: round(100 * c[True] / sum(c.values()), 1) for f, c in fam.items()},
            "domain_pct": {d: round(100 * c[True] / sum(c.values()), 1) for d, c in dom.items()},
            "robotwin_rej_motion_pct": round(100 * sum(bool(set(r["failed"]) & GROUP["motion"]) for r in rt_rej)
                                             / len(rt_rej), 1)}


def coverage(acc_units):
    v8 = {}
    for o in jl(COV / "scan_v8r.jsonl"):
        v8[o["unit"]] = (o["run"], o["attempt"], o.get("boundary") == [])
    rows, real = collections.defaultdict(collections.Counter), {}
    for r in jl(COV / "scan_v10.jsonl"):
        if r["decision"] != "accepted" or (r["unit"], r["run"]) not in acc_units:
            continue
        u = unit_cov(r)
        b = v8.get(r["unit"])
        strict = u["all"] and u["mot"] == "v8" and bool(b and b[0] == r["run"] and b[1] == r["attempt"] and b[2])
        c = COLL.get(r["src"].get("domain"), r["src"].get("domain"))
        real[c] = u["real"]
        for key in (c, "Real" if u["real"] else "Simulated", "All"):
            rows[key]["n"] += 1
            rows[key]["all"] += u["all"]
            rows[key]["strict"] += strict
            rows[key]["obj_missing"] += not u["obj"]
            rows[key]["mot_v7"] += u["mot"] == "v7"
            rows[key]["mot_off"] += u["mot"] == "off"
            rows[key]["cam_struct"] += u["cam"] == "struct"
    res = {k: {**v, "pct_all": round(100 * v["all"] / v["n"], 1), "pct_strict": round(100 * v["strict"] / v["n"], 1)}
           for k, v in rows.items()}
    order = sorted((k for k in real if not real[k]), key=lambda k: -res[k]["n"]) + \
        sorted((k for k in real if real[k]), key=lambda k: -res[k]["n"]) + ["Simulated", "Real", "All"]
    tex = [f"{k} & {res[k]['n']:,} & {res[k]['pct_all']} & {res[k]['pct_strict']} \\\\".replace(",", "{,}")
           for k in order]
    a = res["All"]
    miss = {k: round(100 * a[k] / a["n"], 1) for k in ("obj_missing", "mot_v7", "mot_off", "cam_struct")}
    return res, tex, miss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default=None, help="paper dir (staged copy) for the figure inputs")
    a = ap.parse_args()
    src_real = {}
    for r in jl(COV / "scan_v10.jsonl"):
        src_real[r["unit"].split("__")[0]] = bool(r["src"].get("real"))
    out = {}
    for rule, f in (("v10", "gate_v10pre_all.jsonl"), ("v11", "gate_v11_all.jsonl")):
        rows = jl(W / "tmp" / f)
        out[rule] = stats(rows, src_real)
        acc = {(r["unit"], r["run"]) for r in rows if r["status"] == "accepted"}
        res, tex, miss = coverage(acc)
        out[rule]["coverage"] = {"All": res["All"], "Real": res["Real"], "Simulated": res["Simulated"],
                                 "missing_pct": miss}
        (OUT / f"{rule}_coverage_rows.tex").write_text("\n".join(tex) + "\n")
        if rule == "v11" and a.paper:
            build = Path(a.paper) / "fig/assets/frames"
            old = json.load(open(build / "dataset_stats.json"))["units"]
            by = {r["unit"]: r for r in rows}
            units = []
            for u in old:
                r = by[f"{u['source']}__{u['family']}_{u['variant']}"]
                units.append({**u, "attempt": r["attempt"], "status": r["status"], "failed": r["failed"]})
            (build / "dataset_stats_v11.json").write_text(json.dumps({"rule": "v11", "units": units}))
            fm = {}
            for fam in sorted({r["family"] for r in rows}):
                rej = [r for r in rows if r["family"] == fam and r["status"] == "rejected"]
                fm[fam] = {"n_rejected": len(rej), "share_any": {
                    g: round(sum(bool(set(r["failed"]) & ks) for r in rej) / len(rej), 4) for g, ks in GROUP.items()}}
            (build / "fail_modes_v11.json").write_text(json.dumps(fm, indent=1))
    (OUT / "v11_paper_numbers.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
