#!/usr/bin/env python3
"""Human calibration set on fresh held-out test 2: the units BOTH model judges labelled (Opus 5.5 on all 300,
GPT-5.6 on the 100-unit j2 subset), on the same picked attempt (run / attempt / gen_dir) the judges' sheets were
built from, so human, Opus and GPT labels sit on identical units and the j2 design weights (weight_j2 = N_h / n_h of
the j2 draw) carry over to every human rate.

  A1 labels all items. A2 labels a stratified double-label subset (default 40) for inter-annotator agreement:
  A2 is randomly drawn within each v11 stratum (pass / leak / other rejects), without conditioning on
  model disagreement. This allows a representative weighted estimate of human agreement, rather than over-weighting
  hard model-disagreement examples. Disagreement status is recorded only for post-hoc descriptive analysis.

Item ids are fresh anonymous hashes (not the judges' g... ids). The page only sees items_public.json (id, task,
edit, clip); sample.jsonl is the key (judge item id, stratum, weights, decisions none / v10 / v11, p_leak, A2 cell)
and is never served.

    python scripts/audit/build_human_calib_f2.py [--fresh2 outputs/tmp/v11/fresh2] [--out outputs/tmp/human_calib_f2]
    # clips (remote node): python scripts/audit/build_media.py --sample outputs/tmp/human_calib_f2/sample.jsonl
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("bhc", Path(__file__).resolve().parent / "build_human_calib.py")
BHC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BHC)
STRATA = ("pass", "leak", "rej")
PROTOCOL_VERSION = "f2_fourq_20261022"
QUESTIONS = ["action_compatible", "start_state", "edit_completion", "overall_usability"]
PROMPT_ZH = json.loads((Path(__file__).resolve().parent / "human_audit_prompts_zh.json").read_text())


def jl(p: Path) -> list:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def leak_scores(keys: set) -> dict:
    out = {}
    for p in sorted((REPO / "outputs/tmp/v11/leak").glob("leak_*.jsonl")):
        for d in jl(p):
            if d.get("key") in keys and isinstance(d.get("p_leak"), (int, float)):
                out[d["key"]] = d["p_leak"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fresh2", default=str(REPO / "outputs/tmp/v11/fresh2"))
    ap.add_argument("--out", default=str(REPO / "outputs/tmp/human_calib_f2"))
    ap.add_argument("--judges", nargs=2, default=("opus55", "gpt56"))
    ap.add_argument("--n-double", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261014)
    args = ap.parse_args()
    f2, out = Path(args.fresh2), Path(args.out)
    if (out / "labels").exists() and any((out / "labels").glob("*.jsonl")):
        raise SystemExit(f"{out}/labels already holds labels; refusing to rebuild over them")
    j2 = jl(f2 / "j2" / "sample.jsonl")
    L1 = {d["item"]: d for d in jl(f2 / f"labels_{args.judges[0]}.jsonl")}
    L2 = {d["item"]: d for d in jl(f2 / "j2" / f"labels_{args.judges[1]}.jsonl")}
    units = [s for s in j2 if s["item"] in L1 and s["item"] in L2]
    lk = leak_scores({f"{s['run']}|{s['unit']}" for s in units})
    rows = []
    for s in units:
        st = s["stratum"].split("|")[0]
        v11 = s["decision_v11"]
        v10 = "accepted" if s["failed_v11"] == ["p_leak"] else v11
        dis = BHC.judges_disagree(L1[s["item"]], L2[s["item"]])
        hid = "h" + hashlib.sha1(f"{args.seed}|{s['item']}".encode()).hexdigest()[:10]
        rows.append({"item": hid, "judge_item": s["item"], "unit": s["unit"], "run": s["run"], "attempt": s["attempt"],
                     "gen_dir": s["gen_dir"], "family": s["family"], "real": bool(s["src"].get("real")),
                     "domain": s["src"].get("domain"), "stratum": s["stratum"], "v11_cell": st,
                     "weight": s["weight"], "weight_j2": s["weight_j2"],
                     "dec": {"none": "accepted", "v10": v10, "v11": v11}, "failed_v11": s["failed_v11"],
                     "p_leak": lk.get(f"{s['run']}|{s['unit']}"), "judges_disagree": dis,
                     "a2_cell": f"{st}|{'disagree' if dis else 'agree'}",
                     "edit": s.get("edit") or "", "task": s["src"].get("task_sentence") or ""})
    # Representative stratified A2 sample. NEVER condition sampling on either model's labels:
    # the 40-item agreement check should not be enriched for model disagreements.
    if not 0 < args.n_double <= len(rows):
        raise SystemExit(f"n-double must be between 1 and {len(rows)}")
    by_st = collections.Counter(r["v11_cell"] for r in rows)
    raw = {st: args.n_double * by_st[st] / len(rows) for st in STRATA}
    quota = {st: int(raw[st]) for st in STRATA}
    for st in sorted(STRATA, key=lambda k: (raw[k] - quota[k], k), reverse=True)[:args.n_double - sum(quota.values())]:
        quota[st] += 1
    dbl = set()
    for st in STRATA:
        pool = sorted((r["item"] for r in rows if r["v11_cell"] == st),
                      key=lambda i: hashlib.sha1(f"{args.seed}|a2|{i}".encode()).hexdigest())
        dbl.update(pool[:quota[st]])
    for r in rows:
        r["double"] = r["item"] in dbl
    rows.sort(key=lambda r: r["item"])
    missing_prompt_translations = sorted(r["item"] for r in rows if r["item"] not in PROMPT_ZH["sample"])
    if missing_prompt_translations:
        raise SystemExit("缺少任务或编辑要求的中文译文，请先补齐：" + ", ".join(missing_prompt_translations))
    pub = [{"item": r["item"], "edit": r["edit"], "task": r["task"],
            "edit_zh": PROMPT_ZH["sample"][r["item"]]["edit"],
            "task_zh": PROMPT_ZH["sample"][r["item"]]["task"],
            "media": f"media/{r['item']}.mp4"} for r in rows]
    out.mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    (out / "sample.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (out / "items_public.json").write_text(json.dumps(sorted(pub, key=lambda x: x["item"]), indent=0, ensure_ascii=False))
    (out / "assignments.json").write_text(json.dumps(
        {"note": "annotator id -> 'all' | 'double'; ids not listed get 'default'. double_items = the A2 subset "
                 "(server-side only, never sent to the page).", "default": "double", "A1": "all",
         "double_items": sorted(dbl)}, indent=1))
    (out / "page.json").write_text(json.dumps(
        {"title": "新测试集 2 人工审核",
         "protocol_version": PROTOCOL_VERSION,
         "questions": QUESTIONS}, indent=1))
    cells = collections.Counter(r["a2_cell"] for r in rows)
    strata = {"seed": args.seed, "source": str(f2 / "j2"), "judges": list(args.judges), "total": len(rows),
              "double": len(dbl), "weight": "weight_j2 (j2 draw: N_h / n_h)",
              "a2_sampling": "stratified_random_without_model_disagreement_enrichment",
              "protocol_version": PROTOCOL_VERSION,
              "v11_cells": {st: {"n": by_st[st], "double": sum(r["double"] for r in rows if r["v11_cell"] == st)}
                            for st in STRATA},
              "a2_cells": {c: {"n": n, "double": sum(r["double"] for r in rows if r["a2_cell"] == c)}
                           for c, n in sorted(cells.items())},
              "p_leak_missing": sum(r["p_leak"] is None for r in rows)}
    (out / "strata.json").write_text(json.dumps(strata, indent=1))
    print(json.dumps(strata, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
