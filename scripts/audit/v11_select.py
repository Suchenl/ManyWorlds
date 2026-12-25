#!/usr/bin/env python3
"""Gate v11 threshold choice on the DEVELOPMENT set (400 model-audited units), as pre-registered in
outputs/tmp/v11/PREREG.md: v11 = v10 + reject when p_leak >= θ; leave-one-collection-out CV over the dev collections,
objective = weighted Opus class-A false accepts + 0.5 x weighted Opus-usable rejects; θ = the value picked in the
most folds (ties -> larger θ). Also: the full-data tradeoff per θ (Opus / GPT / consensus FA, class A / B, dev
acceptance share), AUC of p_leak, and main-release counts per θ when the production scores exist.

    python scripts/audit/v11_select.py [--leak-dir outputs/tmp/v11/leak] [--out outputs/tmp/v11]
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GRID = [None, 0.9, 0.7, 0.5, 0.3, 0.2, 0.1]
FR_COST = 0.5


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


FS = _mod("fa_split")
AA = FS.AA


def scores(d: Path) -> dict:
    out = {}
    for p in sorted(d.glob("leak_*.jsonl")):
        for x in open(p):
            if x.startswith("{"):
                r = json.loads(x)
                if r.get("p_leak") is not None:
                    out[r["key"]] = r["p_leak"]
    return out


def dec(u, th):
    if u["dec"]["v10"] != "accepted" or th is None:
        return u["dec"]["v10"]
    p = u["p_leak"]
    return "pending" if p is None else ("rejected" if p >= th else "accepted")


def auc(pos, neg):
    if not pos or not neg:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--leak-dir", default=str(REPO / "outputs/tmp/v11/leak"))
    ap.add_argument("--out", default=str(REPO / "outputs/tmp/v11"))
    a = ap.parse_args()
    S = scores(Path(a.leak_dir))
    ds = FS.dev_set()
    dt = {r["item"]: r for r in map(json.loads, open(REPO / "outputs/tmp/v10/dev_table.jsonl"))}
    rk = {aud: FS.reask_labels(aud) for aud in FS.AUD}
    U = []
    for u in ds["units"]:
        r = dt[u["item"]]
        o = u["opus"]
        U.append({**u, "domain": r["domain"], "p_leak": S.get(f"{r['run']}|{r['unit']}"),
                  "opus_k": FS.klass(o, rk["opus55"].get(u["item"])) if o and o["usable"] == "no" else None})
    miss = sum(u["p_leak"] is None for u in U)

    def cost(us, th):
        c = 0.0
        for u in us:
            o = u["opus"]
            if not o or o["usable"] not in ("yes", "no"):
                continue
            acc = dec(u, th) == "accepted"
            c += u["w"] * (acc and o["usable"] == "no" and u["opus_k"] == "A")
            c += FR_COST * u["w"] * (u["dec"]["v10"] == "accepted" and not acc and o["usable"] == "yes")
        return c

    doms = sorted({u["domain"] for u in U})
    picks, held = {}, []
    for d in doms:
        tr = [u for u in U if u["domain"] != d]
        th = min(GRID, key=lambda t: (cost(tr, t), GRID.index(t)))
        picks[d] = th
        held += [{**u, "_d": dec(u, th)} for u in U if u["domain"] == d]
    cnt = collections.Counter(picks.values())
    chosen = max(cnt, key=lambda t: (cnt[t], -GRID.index(t)))
    hrows = [{"w": u["w"], "decision": u["_d"], "usable": u["opus"]["usable"], "k": u["opus_k"]} for u in held
             if u["opus"] and u["opus"]["usable"] in ("yes", "no")]
    acc = lambda r: r["decision"] == "accepted"  # noqa: E731
    res = {"prereg": "outputs/tmp/v11/PREREG.md", "grid": GRID, "dev_missing_p_leak": miss,
           "loco_picks": {d: picks[d] for d in doms}, "pick_counts": {str(k): v for k, v in cnt.items()},
           "chosen_theta": chosen, "full_data_pick": min(GRID, key=lambda t: (cost(U, t), GRID.index(t))),
           "cv_heldout": {"FA": AA.rate(hrows, acc, lambda r: r["usable"] == "no"),
                          "FA_A": AA.rate(hrows, acc, lambda r: r["usable"] == "no" and r["k"] == "A"),
                          "retention": AA.rate(hrows, lambda r: r["usable"] == "yes", acc)}}
    # full-data tradeoff per θ (dev set; reuses fa_split rows / split with the v11 decision as an extra rule)
    table = {}
    for th in GRID:
        name = f"v11@{th}"
        for u in U:
            u["dec"][name] = dec(u, th)
        table[name] = {j: FS.split(FS.rows(ds, j, rk), name) for j in ("opus", "gpt", "consensus")}
        sw = sum(u["w"] for u in U)
        table[name]["dev_accept_share_w"] = sum(u["w"] for u in U if u["dec"][name] == "accepted") / sw
        table[name]["dev_flips_vs_v10"] = sum(u["dec"]["v10"] == "accepted" and u["dec"][name] != "accepted" for u in U)
    res["dev_table"] = table
    acc10 = [u for u in U if u["dec"]["v10"] == "accepted" and u["p_leak"] is not None]
    tags = json.loads((REPO / "outputs/tmp/v10/fa_split/goal_leak_tags.json").read_text())["dev"]["leak_items"]
    res["auc"] = {
        "hand_tagged_leak_vs_other_v10_accepts": auc([u["p_leak"] for u in acc10 if u["item"] in tags],
                                                     [u["p_leak"] for u in acc10 if u["item"] not in tags]),
        "opus_classA_vs_usable_v10_accepts": auc(
            [u["p_leak"] for u in acc10 if u["opus_k"] == "A"],
            [u["p_leak"] for u in acc10 if u["opus"] and u["opus"]["usable"] == "yes"]),
        "opus_unusable_vs_usable_v10_accepts": auc(
            [u["p_leak"] for u in acc10 if u["opus"] and u["opus"]["usable"] == "no"],
            [u["p_leak"] for u in acc10 if u["opus"] and u["opus"]["usable"] == "yes"]),
        "n": {"tagged": sum(u["item"] in tags for u in acc10), "A": sum(u["opus_k"] == "A" for u in acc10),
              "accepts": len(acc10)}}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "select.json").write_text(json.dumps(res, indent=1))
    md = ["# v11 threshold on the DEVELOPMENT set (400 model-audited units; pre-registered in PREREG.md)", "",
          f"LOCO picks: {res['pick_counts']} -> **θ = {chosen}** (full-data pick {res['full_data_pick']}); "
          f"dev units without p_leak: {miss}.", "",
          f"Held-out-collection (pooled) Opus FA {FS.pc(res['cv_heldout']['FA'])}, class A "
          f"{FS.pc(res['cv_heldout']['FA_A'])}, retention {FS.pc(res['cv_heldout']['retention'])}.", "",
          f"AUC: {json.dumps(res['auc'])}", "",
          "| rule | Opus FA | Opus A | Opus B | GPT FA | GPT A | GPT B | cons. FA | cons. A | dev accept share | flips vs v10 |",
          "|---" * 11 + "|"]
    for name, t in table.items():
        o, g, c = t["opus"], t["gpt"], t["consensus"]
        md.append(f"| {name} | {FS.pc(o['FA'])} | {FS.pc(o.get('A'))} | {FS.pc(o.get('B'))} | {FS.pc(g['FA'])} | "
                  f"{FS.pc(g.get('A'))} | {FS.pc(g.get('B'))} | {FS.pc(c['FA'])} | {FS.pc(c.get('A'))} | "
                  f"{100 * t['dev_accept_share_w']:.1f} | {t['dev_flips_vs_v10']} |")
    (out / "select.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
