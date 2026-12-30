#!/usr/bin/env python3
"""Split gate false accepts by what the failure does to the sample (post-hoc diagnostic).

  (A) action-label invalidating: robot different, camera different, ghost / extra / missing robot part, or the
      manipulated object behaves differently (missing, misplaced, not moving, other path / contact time);
  (B) appearance-only spec violation: unrequested appearance change of the object (recolour, identity swap with the
      same motion) or of the scene, or the requested edit missing;
  (C) neither flagged (e.g. action not visible, an unsure answer behind the "no").

Frozen prompt v3 asks one object question that mixes behaviour and appearance, so the false-accept units are re-asked
a two-part object question (scripts/audit/model_audit_prompt_v3_objsplit.md) on the same sheets:

    python scripts/audit/fa_split.py batches [--sets fresh dev]   # FA units of any rule under either judge
    (judge subagents write <out>/reask/raw/<auditor>/bNNN.jsonl)
    python scripts/audit/fa_split.py report

Without a re-ask answer the object question falls back to "unresolved". Rules: v10 (pre-registered), v10k (+ keep),
v9, v8r. Fresh = outputs/tmp/v10/fresh300 (held-out), dev = model_audit400 via outputs/tmp/v10/dev_table.jsonl.
Weighted FA_X = sum w [accept, usable=no, class X] / sum w [accept] over yes/no rows, as analyze_fresh.py.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
V10 = REPO / "outputs/tmp/v10"
FRESH = V10 / "fresh300"
DEV = REPO / "outputs/tmp/model_audit400"
OUT = V10 / "fa_split"
PROMPT = HERE / "model_audit_prompt_v3_objsplit.md"
RULES = ("v10", "v10k", "v9", "v8r")
KEEP = "v9_keep_lpips_black"
AUD = {"opus55": "claude-opus-5-5-medium", "gpt56": "gpt-5.6-sol-high"}


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


AA = _mod("analyze_audit", HERE / "analyze_audit.py")


def jl(p: Path) -> list:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def fresh_set() -> dict:
    S = jl(FRESH / "sample.jsonl")
    j2 = {s["item"]: s["weight_j2"] for s in jl(FRESH / "j2" / "sample.jsonl")}
    op = {d["item"]: d for d in jl(FRESH / "labels_opus55.jsonl")}
    gp = {d["item"]: d for d in jl(FRESH / "j2" / "labels_gpt56.jsonl")}
    dec = {r: {d["item"]: d["decision"] for d in jl(FRESH / f"decisions_{r}.jsonl")} for r in ("v9", "v8r")}
    pub = {d["item"]: d for d in json.loads((FRESH / "items_public.json").read_text())}
    units = []
    for s in S:
        k = s["decision_v10"]
        v = "accepted" if k == "rejected" and s["failed_v10"] == [KEEP] else k
        units.append({"item": s["item"], "family": s["family"], "w": s["weight"], "w_j2": j2.get(s["item"]),
                      "dec": {"v10": v, "v10k": k, "v9": dec["v9"][s["item"]], "v8r": dec["v8r"][s["item"]]},
                      "opus": op.get(s["item"]), "gpt": gp.get(s["item"]), "sheet": str(FRESH / "sheets" / f"{s['item']}.jpg"),
                      "task": pub[s["item"]]["task"], "edit": pub[s["item"]]["edit"]})
    return {"name": "fresh", "units": units}


def dev_set() -> dict:
    C = _mod("gate_v10_candidates", HERE / "gate_v10_candidates.py")
    D = C.dev_units(V10 / "dev_table.jsonl", C.ghost_index())
    e10 = next(v for k, v in C.CANDS.items() if k.startswith("E10"))
    f1 = next(v for k, v in C.CANDS.items() if k.startswith("F1"))
    pub = {d["item"]: d for d in json.loads((DEV / "items_public.json").read_text())}
    units = [{"item": u["item"], "family": u["family"], "w": u["w"], "w_j2": u["w_j2"],
              "dec": {"v10": C.apply(u, e10), "v10k": C.apply(u, f1), "v9": u["dec_v9"], "v8r": u["dec_v8r"]},
              "opus": u["opus"], "gpt": u["gpt"], "sheet": str(DEV / "sheets" / f"{u['item']}.jpg"),
              "task": pub[u["item"]]["task"], "edit": pub[u["item"]]["edit"]} for u in D]
    return {"name": "dev", "units": units}


def fa_units(ds) -> list:
    """False accepts (any rule, either judge) whose "no" carries object=different — the only answers the re-ask can
    reclassify."""
    return [u for u in ds["units"] if any(d == "accepted" for d in u["dec"].values())
            and any((u[j] or {}).get("usable") == "no" and u[j].get("object") == "different" for j in ("opus", "gpt"))]


INSTR = """You are a model auditor for a post-hoc diagnostic of a robot-video dataset audit. Work alone; do not edit any
repository file other than the single output file named below, and do not run shell commands that modify anything.

1. Read the auditor instructions in {prompt} and follow them exactly.
2. Go through the {n} items below in groups of 5: open the 5 contact-sheet JPEGs of a group in ONE turn (parallel
   file reads), look at each (all 8 S/G pairs and the robot-crop strip), and produce the JSON line the instructions
   ask for. Judge each item independently; do not open any other file about these items. Keep your reasoning short.
3. After each group, rewrite {out} with your file-writing tool so it holds all JSON lines so far (one per item, in
   the order below); you may do that write in the same turn as the next group's reads.
4. Reply with only: the number of lines written.

Items:
"""


def cmd_batches(a) -> int:
    sets = {"fresh": fresh_set, "dev": dev_set}
    items = []
    for s in a.sets:
        ds = sets[s]()
        fa = fa_units(ds)
        print(s, "FA units with object=different (any rule, either judge):", len(fa))
        items += [{"set": s, **{k: u[k] for k in ("item", "sheet", "task", "edit")}} for u in fa]
    bd = OUT / "reask" / "batches"
    bd.mkdir(parents=True, exist_ok=True)
    (OUT / "reask" / "items.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
    for b in range(0, len(items), a.size):
        chunk, name = items[b:b + a.size], f"b{b // a.size:03d}"
        (bd / f"{name}.json").write_text(json.dumps(chunk, indent=0))
        for aud in AUD:
            out = OUT / "reask" / "raw" / aud / f"{name}.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
            txt = INSTR.format(prompt=PROMPT, n=len(chunk), out=out) + "".join(
                f"- item {x['item']} | sheet: {x['sheet']} | task: {x['task']} | requested edit: {x['edit']}\n"
                for x in chunk)
            (bd / f"{name}.{aud}.instr.txt").write_text(txt)
    print(len(items), "items ->", bd, f"({(len(items) + a.size - 1) // a.size} batches per auditor)")
    return 0


def reask_labels(aud: str) -> dict:
    out = {}
    for p in sorted((OUT / "reask" / "raw" / aud).glob("b*.jsonl")):
        for d in jl(p):
            out[d["item"]] = d
    return out


def klass(lab: dict, rk: dict | None) -> str:
    """A / B / C for a usable=no answer; rk = the judge's re-ask answer (None -> object unresolved)."""
    a = lab.get("robot") == "different" or lab.get("camera") == "different" or lab.get("ghost") == "yes"
    obj_bad = lab.get("object") == "different"
    if rk is not None:
        a = a or rk.get("obj_behaviour") == "different"
        b = rk.get("obj_appearance") == "changed" or rk.get("scene_other") == "yes" or lab.get("edit") == "no"
    else:
        if not a and obj_bad:
            return "obj?"
        b = lab.get("edit") == "no"
    return "A" if a else "B" if b else "C"


def rows(ds, judge, rk) -> list:
    out = []
    for u in ds["units"]:
        if judge == "consensus":
            o, g = u["opus"], u["gpt"]
            if not (o and g) or o["usable"] != g["usable"] or o["usable"] not in ("yes", "no"):
                continue
            if o["usable"] == "no":
                ko, kg = klass(o, rk["opus55"].get(u["item"])), klass(g, rk["gpt56"].get(u["item"]))
                k = ko if ko == kg else ("A" if "A" in (ko, kg) else "mixed")
                out.append({"w": u["w_j2"], "u": u, "usable": "no", "k": k, "k_both": ko == kg == "A"})
            else:
                out.append({"w": u["w_j2"], "u": u, "usable": "yes"})
            continue
        lab = u["opus"] if judge in ("opus", "opus_sub") else u["gpt"]
        if lab is None or lab["usable"] not in ("yes", "no") or (judge == "opus_sub" and not u["gpt"]):
            continue
        w = u["w"] if judge == "opus" else u["w_j2"]
        r = {"w": w, "u": u, "usable": lab["usable"]}
        if lab["usable"] == "no":
            r["k"] = klass(lab, rk["opus55" if judge != "gpt" else "gpt56"].get(u["item"]))
        out.append(r)
    return out


def split(rs, rule) -> dict:
    acc = [r for r in rs if r["u"]["dec"][rule] == "accepted"]
    sw = sum(r["w"] for r in acc)
    out = {"n_acc": len(acc), "FA": AA.rate([{**r, "decision": r["u"]["dec"][rule]} for r in rs],
                                            lambda r: r["decision"] == "accepted", lambda r: r["usable"] == "no")}
    cls = sorted({r["k"] for r in acc if r["usable"] == "no"})
    for k in cls:
        out[k] = AA.rate([{**r, "decision": r["u"]["dec"][rule]} for r in rs], lambda r: r["decision"] == "accepted",
                         lambda r, k=k: r["usable"] == "no" and r["k"] == k)
    if any("k_both" in r for r in acc):
        out["A_both_judges"] = AA.rate([{**r, "decision": r["u"]["dec"][rule]} for r in rs],
                                       lambda r: r["decision"] == "accepted",
                                       lambda r: r["usable"] == "no" and r.get("k_both"))
    out["w_acc"] = round(sw, 1)
    return out


def modes(ds, rk, rule="v10") -> dict:
    """Failure modes among the class-A Opus false accepts of a rule (for the fix proposal)."""
    c = collections.Counter()
    ex = collections.defaultdict(list)
    for u in ds["units"]:
        o = u["opus"]
        if u["dec"][rule] != "accepted" or not o or o["usable"] != "no":
            continue
        r = rk["opus55"].get(u["item"])
        if klass(o, r) != "A":
            continue
        tags = [q for q, bad in (("robot", o["robot"] == "different"), ("camera", o["camera"] == "different"),
                                 ("ghost", o["ghost"] == "yes"),
                                 ("obj_behaviour", (r or {}).get("obj_behaviour") == "different")) if bad]
        t = "+".join(tags)
        c[t] += 1
        ex[t].append({"item": u["item"], "family": u["family"], "w": round(u["w"], 1), "note": o.get("note"),
                      "reask_note": (r or {}).get("note")})
    return {"counts": dict(c.most_common()), "examples": ex}


def pc(x):
    if not x or x.get("p_w") is None:
        return "–"
    return f"{100 * x['p_w']:.1f} [{100 * x['ci_w'][0]:.0f}, {100 * x['ci_w'][1]:.0f}] ({x['k']})"


def cmd_report(a) -> int:
    rk = {aud: reask_labels(aud) for aud in AUD}
    res, md = {"reask_n": {k: len(v) for k, v in rk.items()}}, []
    md += ["# False accepts split by effect on the sample (post-hoc diagnostic)", "",
           "A = action label invalid (robot / camera / ghost / object behaviour); B = appearance-only spec violation "
           "(object look, scene, missing edit); C = neither flagged. Object behaviour vs appearance from the re-ask "
           f"(`{PROMPT.name}`, same sheets; answers: {res['reask_n']}); 'obj?' = object question not re-asked.",
           "Weighted % of accepts [95% CI] (unweighted count). Consensus: both judges no; class A if either judge "
           "says A, 'A_both' if both do.", ""]
    for name, fn in (("fresh", fresh_set), ("dev", dev_set)):
        if name not in a.sets:
            continue
        ds = fn()
        res[name] = {}
        md += [f"## {name} ({'held-out test' if name == 'fresh' else 'DEVELOPMENT set, used to choose v10'})", "",
               "| rule | judge | FA | A | B | C | other |", "|---|---|---|---|---|---|---|"]
        for rule in RULES:
            res[name][rule] = {}
            for judge in ("opus", "gpt", "opus_sub", "consensus"):
                s = split(rows(ds, judge, rk), rule)
                res[name][rule][judge] = s
                other = {k: v for k, v in s.items() if k not in ("n_acc", "FA", "A", "B", "C", "w_acc")}
                md.append(f"| {rule} | {judge} | {pc(s['FA'])} | {pc(s.get('A'))} | {pc(s.get('B'))} | "
                          f"{pc(s.get('C'))} | " + "; ".join(f"{k} {pc(v)}" for k, v in other.items()) + " |")
        res[name]["v10_A_modes_opus"] = modes(ds, rk)
        md += ["", f"v10 class-A Opus false accepts by failed question ({name}): "
               f"{res[name]['v10_A_modes_opus']['counts']}", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fa_split.json").write_text(json.dumps(res, indent=1))
    (OUT / "fa_split.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("batches")
    b.add_argument("--sets", nargs="+", default=["fresh", "dev"])
    b.add_argument("--size", type=int, default=25)
    r = sp.add_parser("report")
    r.add_argument("--sets", nargs="+", default=["fresh", "dev"])
    a = ap.parse_args()
    return cmd_batches(a) if a.cmd == "batches" else cmd_report(a)


if __name__ == "__main__":
    raise SystemExit(main())
