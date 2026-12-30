#!/usr/bin/env python3
"""Analysis of the model audit of the release gate, validated by the small human set.

    python scripts/audit/analyze_model_audit.py --auditor opus55 \
        [--auditor2 gpt56]                                   # second model judge: model-model agreement
        [--decisions outputs/tmp/model_audit/decisions_v9.jsonl]   # rederive_gate.py output; default v8r
        [--human A1 --human2 A2]                             # labels in outputs/tmp/human_calib/labels/
        [--eye120]                                           # agreement with the 120 development labels

1. Gate vs auditor on the ~1,000-unit held-out sample: FA = P(auditor unusable | gate accept), P(auditor usable |
   gate reject), usable retention, miss rate; unweighted Wilson 95% CIs and design-weighted (N_h / n_h onto the full
   release, Wilson on the Kish effective n); per stratum dimension; per failure type (which question the auditor
   failed) among accepts; expected unusable pairs in the release. Auditor "unsure" items are excluded and bounded.
2. Auditor vs human per question on the calibration set (A1 on all items; A1-A2 kappa on the double-labelled ones):
   agreement, Cohen's kappa, sensitivity / specificity for the failure answer, weighted by calib_weight. A question is
   RELIABLE when kappa >= 0.6 and failure sensitivity >= 0.7 (with >= 5 human failures), else the analysis falls back
   to the human set for it: the failure rate among gate accepts is estimated from the human labels (weighted), and
   for "usable" the FA is also misclassification-corrected (Rogan-Gladen with the human-measured sensitivity /
   specificity, bootstrap CI).
3. Consistency of the auditor with the earlier Opus 5.5 development labels (eye120: usable vs good); these are model labels, NOT human.
Writes <model_audit>/analysis_<auditor>_<decisions>.{json,md}.

Fresh-test-2 human calibration (build_human_calib_f2.py; the 100 units both judges labelled):

    python scripts/audit/analyze_model_audit.py --human-calib-f2 outputs/tmp/human_calib_f2 --human A1 --human2 A2 \
        [--labels-dir DIR] [--out DIR]          # default: <set>/labels, <set>/analysis_<human>.{json,md}
    python scripts/audit/analyze_model_audit.py --human-calib-f2 outputs/tmp/human_calib_f2 --make-synthetic DIR

(a) Human rates for four direct answers: action compatibility, start-state leakage, edit completion and overall
    usability. Unknowns are censored and shown as weighted bounds. Per-error reason tags are descriptive only.
(b) Directly aligned human/model comparisons for edit completion and overall usability; approximate action comparison
    from the old model sublabels; human start-state answers vs the frozen p_leak checker.
(c) A1 vs A2 agreement and kappa for the four required answers. Only <labels-dir>/<id>.jsonl is read (never
    labels_test/ or TEST_ ids, never practice files); synthetic records are refused unless --labels-dir is given.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("aa", Path(__file__).resolve().parent / "analyze_audit.py")
AA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AA)
wilson, kappa, kappa_ci, rate, fmt = AA.wilson, AA.kappa, AA.kappa_ci, AA.rate, AA.fmt
QS = ("robot", "camera", "object", "ghost", "edit", "usable")
FAIL = {"robot": {"different"}, "camera": {"different"}, "object": {"different"}, "ghost": {"yes"}, "edit": {"no"},
        "usable": {"no"}}


def jl(p: Path) -> list:
    return [json.loads(x) for x in open(p)] if p.exists() else []


def last_complete(p: Path) -> dict:
    out = {}
    for d in jl(p):
        out[d["item"]] = d
    return {k: v["answers"] for k, v in out.items() if v.get("complete")}


def wsum(rows, f):
    return sum(r["w"] for r in rows if f(r))


def per_question(pairs: list, q: str) -> dict:
    """pairs: [{w, h: human answers, m: model answers}] -> agreement stats for question q."""
    ps = [p for p in pairs if p["h"].get(q) not in (None, "unsure")
          and p["m"].get(q) not in (None, "unsure")]
    if not ps:
        return {"n": 0}
    h = [p["h"][q] for p in ps]
    m = [p["m"][q] for p in ps]
    hf = [x in FAIL[q] for x in h]
    mf = [x in FAIL[q] for x in m]
    agree = sum(a == b for a, b in zip(h, m))
    lo, hi = kappa_ci(hf, mf) if len(ps) > 3 else (None, None)
    out = {"n": len(ps), "agreement": wilson(agree, len(ps)), "kappa_full": kappa(h, m),
           "kappa_fail": kappa(hf, mf), "kappa_fail_ci": [lo, hi], "human_fail": sum(hf)}
    nf, nok = sum(hf), len(hf) - sum(hf)
    out["sensitivity"] = wilson(sum(a and b for a, b in zip(hf, mf)), nf)
    out["specificity"] = wilson(sum((not a) and (not b) for a, b in zip(hf, mf)), nok)
    W = sum(p["w"] for p in ps)
    out["agreement_w"] = sum(p["w"] for p, a, b in zip(ps, h, m) if a == b) / W
    kf, se = out["kappa_fail"], out["sensitivity"][0]
    out["reliable"] = bool(kf is not None and kf >= 0.6 and (nf < 5 or (se is not None and se >= 0.7)))
    return out


def rogan_gladen(p_obs, se, sp):
    if None in (p_obs, se, sp) or se + sp - 1 <= 0.05:
        return None
    return min(1.0, max(0.0, (p_obs + sp - 1) / (se + sp - 1)))


# --- fresh-test-2 human calibration -------------------------------------------------------------------------------
F2_PROTOCOL_VERSION = "f2_fourq_20261022"
F2_QS = ("action_compatible", "start_state", "edit_completion", "overall_usability")
F2_FAIL = {"action_compatible": {"no"}, "start_state": {"yes"},
           "edit_completion": {"partial", "no"}, "overall_usability": {"no"}}
F2_ANSWERS = {
    "action_compatible": {"yes", "no", "unsure"},
    "start_state": {"no", "yes", "unsure"},
    "edit_completion": {"complete", "partial", "no", "unsure"},
    "overall_usability": {"yes", "no", "unsure"},
}
F2_ISSUE_REASONS = {"robot_motion", "object_behavior", "camera", "ghost_robot", "visibility", "other"}
F2_RULES = ("none", "v10", "v11")
THETA_LEAK = 0.3
_fs = importlib.util.spec_from_file_location("fa_split", Path(__file__).resolve().parent / "fa_split.py")
FS = importlib.util.module_from_spec(_fs)
_fs.loader.exec_module(FS)


def f2_needs_issue_reasons(h: dict) -> bool:
    return h.get("action_compatible") == "no" or (
        h.get("overall_usability") == "no"
        and h.get("start_state") != "yes"
        and h.get("edit_completion") not in {"partial", "no"}
    )


def f2_validate_answers(h: dict, who: str, item: str) -> None:
    missing = set(F2_QS) - set(h)
    extra = set(h) - set(F2_QS) - {"issue_reasons"}
    invalid = {q: h.get(q) for q, values in F2_ANSWERS.items()
               if q in h and (not isinstance(h[q], str) or h[q] not in values)}
    reasons = h.get("issue_reasons", [])
    bad_reasons = (not isinstance(reasons, list) or any(not isinstance(x, str) for x in reasons)
                   or (isinstance(reasons, list) and (len(reasons) != len(set(reasons))
                       or set(reasons) - F2_ISSUE_REASONS)))
    if missing or extra or invalid or bad_reasons:
        raise SystemExit(f"NOT FINAL: {who} item {item} has missing/invalid answers "
                         f"(missing={sorted(missing)}, extra={sorted(extra)}, invalid={invalid})")
    if f2_needs_issue_reasons(h) and not reasons:
        raise SystemExit(f"NOT FINAL: {who} item {item} needs at least one conditional issue reason")
    if not f2_needs_issue_reasons(h) and reasons:
        raise SystemExit(f"NOT FINAL: {who} item {item} has issue reasons without a flagged anomaly")


def human_action_flag(h: dict):
    """Direct Q1 answer only; issue-reason tags never fill in or override it."""
    if h.get("action_compatible") == "no":
        return True
    if h.get("action_compatible") == "yes":
        return False
    return None


def judge_class_a(m: dict, include_object: bool = False) -> bool:
    """Approximate action-compatibility classifier from the frozen model's old sublabels."""
    if m.get("usable") == "unsure":
        return None
    if m.get("usable") == "yes":
        return False
    if m.get("usable") != "no":
        return None
    obvious = m.get("robot") == "different" or m.get("camera") == "different" or m.get("ghost") == "yes"
    return bool(obvious or (include_object and m.get("object") == "different"))


def f2_per_question(pairs: list, human_key: str, judge_key: str, fail: set, normalize_judge=lambda x: x) -> dict:
    """Agreement for aligned human/model fields; unsure is excluded for that field only."""
    ps = []
    for p in pairs:
        h, m = p["h"].get(human_key), normalize_judge(p["m"].get(judge_key))
        if h not in (None, "unsure") and m not in (None, "unsure"):
            ps.append((p["w"], h, m))
    if not ps:
        return {"n": 0}
    h, m = [x[1] for x in ps], [x[2] for x in ps]
    hf, mf = [x in fail for x in h], [x in fail for x in m]
    n, nf, ng = len(ps), sum(hf), len(ps) - sum(hf)
    W = sum(x[0] for x in ps)
    lo, hi = kappa_ci(hf, mf) if n > 3 else (None, None)
    return {"n": n, "agreement": wilson(sum(a == b for a, b in zip(h, m)), n), "kappa_full": kappa(h, m),
            "kappa_fail": kappa(hf, mf), "kappa_fail_ci": [lo, hi], "human_fail": nf,
            "sensitivity": wilson(sum(a and b for a, b in zip(hf, mf)), nf),
            "specificity": wilson(sum((not a) and (not b) for a, b in zip(hf, mf)), ng),
            "agreement_w": sum(x[0] for x, a, b in zip(ps, h, m) if a == b) / W if W else None}


def bin_agree(pairs: list) -> dict:
    """[(w, a, b)] booleans -> n, agreement (Wilson), kappa, weighted agreement, positives on each side."""
    if not pairs:
        return {"n": 0}
    a, b = [x[1] for x in pairs], [x[2] for x in pairs]
    lo, hi = kappa_ci(a, b) if len(pairs) > 3 else (None, None)
    W = sum(x[0] for x in pairs)
    return {"n": len(pairs), "agreement": wilson(sum(x == y for x, y in zip(a, b)), len(a)), "kappa": kappa(a, b),
            "kappa_ci": [lo, hi], "agreement_w": sum(x[0] for x in pairs if x[1] == x[2]) / W if W else None,
            "pos_first": sum(a), "pos_second": sum(b)}


def f2_rate(units: list, rule: str, flag, reps: int = 2000) -> dict:
    """Design-weighted P(flag | accepted), with a stratified bootstrap interval.

    Unknown answers are explicitly counted and bounded, not assumed negative.
    The design-weighted Wilson/Kish interval remains for backward comparison;
    use ci_strat_boot for the paper when the complete 100-item labeling is available.
    """
    all_rows = [{"w": u["w"], "dec": u["dec"][rule], "f": flag(u), "cell": u["v11_cell"]} for u in units]
    known = [r for r in all_rows if r["f"] is not None]
    out = rate(known, lambda r: r["dec"] == "accepted", lambda r: r["f"])
    selected = [r for r in all_rows if r["dec"] == "accepted"]
    unknown = [r for r in selected if r["f"] is None]
    out["unknown_accepted"] = len(unknown)
    W = sum(r["w"] for r in selected)
    out["unknown_weight_share"] = sum(r["w"] for r in unknown) / W if W else None
    out["unknown_bounds"] = [
        sum(r["w"] for r in selected if r["f"] is True) / W,
        sum(r["w"] for r in selected if r["f"] is not False) / W,
    ] if W else None
    by = collections.defaultdict(list)
    for r in all_rows:
        by[r["cell"]].append(r)
    rng = random.Random(47)
    bs = []
    for _ in range(reps):
        draw = [row[i] for row in by.values() for i in (rng.randrange(len(row)) for _ in row)]
        good = [r for r in draw if r["dec"] == "accepted" and r["f"] is not None]
        sw = sum(r["w"] for r in good)
        if sw:
            bs.append(sum(r["w"] for r in good if r["f"]) / sw)
    bs.sort()
    out["ci_strat_boot"] = [bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]] if bs else None
    return out


def f2_paired(units: list, rule: str, base: str, flag, reps: int, seed: int = 0) -> dict:
    rr = [dict(u, f=flag(u)) for u in units]
    rr = [r for r in rr if r["f"] is not None]

    def wr(rs, ru):
        sw = sum(r["w"] for r in rs if r["dec"][ru] == "accepted")
        return sum(r["w"] for r in rs if r["dec"][ru] == "accepted" and r["f"]) / sw if sw else float("nan")
    by = collections.defaultdict(list)
    for r in rr:
        by[r["v11_cell"]].append(r)
    rng, ds = random.Random(seed), []
    for _ in range(reps):
        bs = [v[rng.randrange(len(v))] for v in by.values() for _ in v]
        ds.append(wr(bs, rule) - wr(bs, base))
    ds = sorted(x for x in ds if x == x)
    return {"d": wr(rr, rule) - wr(rr, base), "ci": [ds[int(0.025 * len(ds))], ds[int(0.975 * len(ds)) - 1]] if ds else None,
            "n": len(rr)}


def read_human(labels_dir: Path, a: str, allow_synthetic: bool) -> dict:
    if a.startswith("TEST_"):
        raise SystemExit(f"{a}: TEST_ ids are smoke tests, not annotators")
    p = labels_dir / f"{a}.jsonl"
    recs = jl(p)
    if any(r.get("synthetic") for r in recs) and not allow_synthetic:
        raise SystemExit(f"{p} holds synthetic records; refusing (dry runs must pass --labels-dir explicitly)")
    return last_complete(p)


def make_synthetic(set_dir: Path, out: Path, fresh2: Path, seed: int = 7) -> int:
    """Synthetic dry-run labels only; they are never human evidence."""
    opts = {"action_compatible": ["yes", "no", "unsure"], "start_state": ["no", "yes", "unsure"],
            "edit_completion": ["complete", "partial", "no", "unsure"],
            "overall_usability": ["yes", "no", "unsure"]}
    cal = jl(set_dir / "sample.jsonl")
    op = {d["item"]: d for d in jl(fresh2 / "labels_opus55.jsonl")}
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(exist_ok=True)
    a1, a2 = [], []
    for s in cal:
        m = op[s["judge_item"]]
        af = judge_class_a(m, include_object=True)
        base = {"action_compatible": "unsure" if af is None else ("no" if af else "yes"),
                "start_state": "yes" if (s.get("p_leak") or 0) >= 0.5 else "no",
                "edit_completion": {"yes": "complete", "partial": "partial", "no": "no"}.get(m.get("edit"), "unsure"),
                "overall_usability": m.get("usable") if m.get("usable") in opts["overall_usability"] else "unsure"}
        h1 = {q: (rng.choice(opts[q]) if rng.random() < 0.15 else v) for q, v in base.items()}
        h1["issue_reasons"] = ["other"] if f2_needs_issue_reasons(h1) else []
        a1.append({"item": s["item"], "annotator": "A1", "answers": h1, "complete": True, "synthetic": True})
        if s["double"]:
            h2 = {q: (rng.choice(opts[q]) if rng.random() < 0.10 else h1[q]) for q in F2_QS}
            h2["issue_reasons"] = ["other"] if f2_needs_issue_reasons(h2) else []
            a2.append({"item": s["item"], "annotator": "A2", "answers": h2, "complete": True, "synthetic": True})
    for name, rows in (("A1", a1), ("A2", a2)):
        (out / "labels" / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "README_SYNTHETIC.md").write_text(
        "# 合成数据演练标签——不是人工审核结果\n\n"
        "由 `analyze_model_audit.py --make-synthetic` 根据自动评审答案加入随机扰动生成 "
        "（A1：15% 的答案重新抽取；A2：在 A1 基础上重新抽取 10%；起始状态答案按检查器阈值生成），仅用于检查分析流程。"
        "每条记录都带有合成标记。不得引用此目录中的任何数字。\n")
    print(f"合成数据演练：A1 {len(a1)} 条，A2 {len(a2)} 条 -> {out}/labels")
    return 0


def human_f2(a) -> int:
    sd = Path(a.human_calib_f2)
    f2 = Path(a.fresh2)
    page_path = sd / "page.json"
    page = json.loads(page_path.read_text()) if page_path.exists() else {}
    if page.get("protocol_version") != F2_PROTOCOL_VERSION or page.get("questions") != list(F2_QS):
        raise SystemExit(f"{page_path} is not the frozen {F2_PROTOCOL_VERSION} protocol; rebuild the sample before analysis")
    if a.make_synthetic:
        return make_synthetic(sd, Path(a.make_synthetic), f2)
    if not a.human:
        raise SystemExit("--human is required")
    ldir = Path(a.labels_dir) if a.labels_dir else sd / "labels"
    cal = jl(sd / "sample.jsonl")
    J = {"opus55": {d["item"]: d for d in jl(f2 / "labels_opus55.jsonl")},
         "gpt56": {d["item"]: d for d in jl(f2 / "j2" / "labels_gpt56.jsonl")}}
    H1 = read_human(ldir, a.human, bool(a.labels_dir))
    H2 = read_human(ldir, a.human2, bool(a.labels_dir)) if a.human2 else {}
    U = [{"item": s["item"], "w": s["weight_j2"], "dec": s["dec"], "v11_cell": s["v11_cell"], "p_leak": s.get("p_leak"),
          "double": s["double"], "h": H1.get(s["item"]), "j": {k: v.get(s["judge_item"]) for k, v in J.items()}}
         for s in cal]
    HU = [u for u in U if u["h"]]
    expected_a1 = {u["item"] for u in U}
    expected_double = {u["item"] for u in U if u["double"]}
    if a.final:
        missing_a1 = sorted(expected_a1 - set(H1))
        missing_a2 = sorted(expected_double - set(H2))
        extra_a1 = sorted(set(H1) - expected_a1)
        extra_a2 = sorted(set(H2) - expected_double)
        if len(U) != 100 or len(expected_double) != 40 or missing_a1 or missing_a2 or extra_a1 or extra_a2:
            raise SystemExit(
                f"NOT FINAL: sample={len(U)}, A2 assignment={len(expected_double)}, "
                f"A1 missing/extra={len(missing_a1)}/{len(extra_a1)}, A2 missing/extra={len(missing_a2)}/{len(extra_a2)}")
        for u in U:
            f2_validate_answers(H1[u["item"]], a.human, u["item"])
            if u["double"]:
                f2_validate_answers(H2[u["item"]], a.human2, u["item"])

    synthetic_rows = jl(ldir / f"{a.human}.jsonl")
    if a.human2:
        synthetic_rows += jl(ldir / f"{a.human2}.jsonl")
    res = {"protocol_version": F2_PROTOCOL_VERSION, "set": str(sd), "labels_dir": str(ldir),
           "human": a.human, "human2": a.human2, "items": len(U), "human_complete": len(HU),
           "human2_complete": len(H2), "double_items": len(expected_double),
           "weights": "weight_j2 (N_h / n_h of the fresh-2 j2 draw)",
           "synthetic": any(r.get("synthetic") for r in synthetic_rows),
           "analysis_scope": "Four directly answered human fields are analyzed. Conditional issue reasons are descriptive only; no deleted per-failure binary labels are inferred."}
    res["issue_reason_counts_descriptive"] = {
        who: dict(collections.Counter(reason for h in labels.values() for reason in h.get("issue_reasons", [])))
        for who, labels in ((a.human, H1), (a.human2, H2)) if who
    }

    def ok(x, q):
        return x is not None and x.get(q) not in (None, "unsure")

    # (a) Compare only constructs with a defensible match to the frozen judge labels.
    res["human_vs_judge"] = {}
    for jn in J:
        pairs = [{"w": u["w"], "h": u["h"], "m": u["j"][jn]} for u in HU if u["j"][jn]]
        d = {
            "overall_usability": f2_per_question(
                pairs, "overall_usability", "usable", F2_FAIL["overall_usability"]),
            "edit_completion": f2_per_question(
                pairs, "edit_completion", "edit", F2_FAIL["edit_completion"],
                lambda x: {"yes": "complete", "partial": "partial", "no": "no"}.get(x, x)),
        }
        lo, hi = [], []
        for p in pairs:
            human = human_action_flag(p["h"])
            if human is None:
                continue
            ml, mh = judge_class_a(p["m"]), judge_class_a(p["m"], include_object=True)
            if ml is not None:
                lo.append((p["w"], human, ml))
            if mh is not None:
                hi.append((p["w"], human, mh))
        d["action_compatibility_approx"] = {
            "lower_bound": bin_agree(lo), "upper_bound": bin_agree(hi),
            "caution": "Approximation from the old model robot/camera/object/ghost labels; model object mixed behavior and appearance."}
        res["human_vs_judge"][jn] = d

    lk = [(u["w"], u["h"]["start_state"] == "yes", u["p_leak"] >= THETA_LEAK) for u in HU
          if u["p_leak"] is not None and ok(u["h"], "start_state")]
    res["start_state_vs_leak_check"] = dict(
        bin_agree(lk), theta=THETA_LEAK, note="first = human start-state leakage answer, second = frozen p_leak threshold")
    pos = [x for x in lk if x[2]]
    hp = [x for x in lk if x[1]]
    res["start_state_vs_leak_check"]["leak_check_precision"] = wilson(sum(x[1] for x in pos), len(pos))
    res["start_state_vs_leak_check"]["leak_check_recall"] = wilson(sum(x[2] for x in hp), len(hp))

    # (b) Weighted direct rates, plus strict/lenient edit-completion sensitivity estimates.
    def human_edit_failure(u, strict):
        h = u["h"]
        x = h.get("edit_completion") if h else None
        if x in (None, "unsure"):
            return None
        return x in {"partial", "no"} if strict else x == "no"

    def model_edit_failure(u, src, strict):
        m = u["j"].get(src) or {}
        x = {"yes": "complete", "partial": "partial", "no": "no"}.get(m.get("edit"), m.get("edit"))
        if x in (None, "unsure"):
            return None
        return x in {"partial", "no"} if strict else x == "no"

    def flags(src):
        if src == "human":
            return {
                "overall_unusable": lambda u: None if not ok(u["h"], "overall_usability") else u["h"]["overall_usability"] == "no",
                "action_incompatible": lambda u: human_action_flag(u["h"]) if u["h"] else None,
                "start_state_leakage": lambda u: None if not ok(u["h"], "start_state") else u["h"]["start_state"] == "yes",
                "edit_incomplete_strict": lambda u: human_edit_failure(u, True),
                "edit_incomplete_lenient": lambda u: human_edit_failure(u, False),
            }
        return {
            "overall_unusable": lambda u: None if u["j"][src].get("usable") not in {"yes", "no"} else u["j"][src]["usable"] == "no",
            "action_incompatible_model_lower": lambda u: judge_class_a(u["j"][src]),
            "action_incompatible_model_upper": lambda u: judge_class_a(u["j"][src], include_object=True),
            "edit_incomplete_strict": lambda u: model_edit_failure(u, src, True),
            "edit_incomplete_lenient": lambda u: model_edit_failure(u, src, False),
        }

    res["rates"] = {}
    for src in ("human", "opus55", "gpt56"):
        units = HU if src == "human" else [u for u in HU if u["j"][src]]
        fl = flags(src)
        res["rates"][src] = {
            k: {r: f2_rate(units, r, f, a.boot) for r in F2_RULES}
            for k, f in fl.items()
        }
        res["rates"][src]["paired"] = {
            k: {"v11-v10": f2_paired(units, "v11", "v10", f, a.boot),
                "v10-none": f2_paired(units, "v10", "none", f, a.boot)}
            for k, f in fl.items()
        }
    res["rates"]["human"]["usable_retention"] = {
        r: rate([{"w": u["w"], "dec": u["dec"][r], "g": u["h"]["overall_usability"] == "yes"}
                 for u in HU if ok(u["h"], "overall_usability")],
                lambda x: x["g"], lambda x, r=r: x["dec"] == "accepted") for r in F2_RULES
    }

    # (c) The 40-item double-labelled subset: only the four direct answers get item-level kappas.
    if a.human2:
        dbl = [u for u in U if u["h"] and u["item"] in H2]
        res["a1_vs_a2"] = {"n": len(dbl), "questions": {}}
        for q in F2_QS:
            ps = [(H1[u["item"]][q], H2[u["item"]][q]) for u in dbl
                  if H1[u["item"]].get(q) not in (None, "unsure")
                  and H2[u["item"]].get(q) not in (None, "unsure")]
            if not ps:
                continue
            fa, fb = [x in F2_FAIL[q] for x, _ in ps], [y in F2_FAIL[q] for _, y in ps]
            res["a1_vs_a2"]["questions"][q] = {
                "n": len(ps), "agreement": wilson(sum(x == y for x, y in ps), len(ps)),
                "kappa": kappa([x for x, _ in ps], [y for _, y in ps]),
                "kappa_fail": kappa(fa, fb),
                "kappa_fail_ci": list(kappa_ci(fa, fb)) if len(ps) > 3 else [None, None]
            }
        res["a1_vs_a2"]["overall_usability_by_v11_cell"] = {
            c: bin_agree([(u["w"], H1[u["item"]]["overall_usability"] == "no",
                           H2[u["item"]]["overall_usability"] == "no")
                          for u in dbl if u["v11_cell"] == c
                          and ok(H1[u["item"]], "overall_usability")
                          and ok(H2[u["item"]], "overall_usability")])
            for c in ("pass", "leak", "rej")
        }
        res["a1_vs_a2"]["disagree_overall_usability"] = sorted(
            u["item"] for u in dbl
            if H1[u["item"]]["overall_usability"] != H2[u["item"]]["overall_usability"])
        res["a1_vs_a2"]["issue_reason_counts_note"] = (
            "Descriptive multi-select counts only; reasons are not independent binary outcomes and receive no kappa.")

    out = Path(a.out) if a.out else sd
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"analysis_{a.human}{'_' + a.human2 if a.human2 else ''}"
    stem.with_suffix(".json").write_text(json.dumps(res, indent=1, default=str))
    pct = lambda w: "–" if not w or w[0] is None else f"{100 * w[0]:.1f}% [{100 * w[1]:.1f}, {100 * w[2]:.1f}]"  # noqa: E731
    k2 = lambda x: "–" if x is None else f"{x:.2f}"  # noqa: E731
    wp = lambda r: "–" if not r or r.get("p_w") is None else (
        f"{100 * r['p_w']:.1f} "
        + (f"[{100 * r['ci_strat_boot'][0]:.1f}, {100 * r['ci_strat_boot'][1]:.1f}]"
           if r.get("ci_strat_boot") else f"[{100 * r['ci_w'][0]:.1f}, {100 * r['ci_w'][1]:.1f}]")
        + f"（有效数 {r['n']}，无法判断 {r.get('unknown_accepted', 0)}）")
    dp = lambda d: "–" if not d or d.get("ci") is None else (
        f"{100 * d['d']:+.1f} [{100 * d['ci'][0]:+.1f}, {100 * d['ci'][1]:+.1f}]")
    reviewer_names = {"A1": "审核员一（A1）", "A2": "审核员二（A2）"}
    judge_names = {"human": "人工审核", "opus55": "Opus 5.5 自动评审", "gpt56": "GPT-5.6 自动评审"}
    question_names = {
        "action_compatible": "动作兼容性",
        "overall_usability": "整体可用性",
        "edit_completion": "编辑完成度",
        "start_state": "起始状态泄漏",
    }
    metric_names = {
        "overall_unusable": "整体不可用",
        "action_incompatible": "动作不兼容",
        "start_state_leakage": "起始状态泄漏",
        "edit_incomplete_strict": "编辑未完成（严格口径）",
        "edit_incomplete_lenient": "编辑未完成（宽松口径）",
        "action_incompatible_model_lower": "动作不兼容（下界）",
        "action_incompatible_model_upper": "动作不兼容（上界）",
    }
    rule_names = {"none": "不筛选", "v10": "v10", "v11": "v11"}
    cell_names = {"pass": "通过", "leak": "起始状态泄漏拒绝", "rej": "其他原因拒绝"}
    reason_names = {
        "robot_motion": "机器人或夹爪运动错误",
        "object_behavior": "物体运动或接触错误",
        "camera": "相机位置或取景改变",
        "ghost_robot": "幽灵或缺失机器人部件",
        "visibility": "严重遮挡、模糊或曝光问题",
        "other": "其他问题",
    }
    title_reviewers = "、".join(reviewer_names.get(x, x) for x in (a.human, a.human2) if x)
    md = [f"# 新测试集 2 人工审核结果（{title_reviewers}）", ""]
    if res["synthetic"]:
        md += ["**合成数据演练：以下不是人工标注，任何数字都不得引用。**", ""]
    md += [f"协议版本：`{F2_PROTOCOL_VERSION}`。审核员一完成 {len(HU)}/{len(U)} 条"
           + (f"；审核员二完成 {len(H2)} 条" if a.human2 else "")
           + "。按 `weight_j2` 加权（各层总体数 N_h / 抽样数 n_h）；区间为加权威尔逊／基什区间和分层自助抽样 95% 区间，并列出无法判断答案的上下界。",
           "", "## 人工审核与自动评审的一致性", "",
           "只有整体可用性和编辑完成度有可直接对齐的字段。动作兼容性与自动评审旧分项作近似比较；起始状态泄漏则与冻结的 `p_leak` 检查器比较。", "",
           "| 对照对象 | 指标 | 有效数 | 人工判为失败数 | 一致率及区间 | 加权一致率 | κ（全部答案） | κ（失败判定） |",
           "|---|---|---:|---:|---|---:|---:|---:|"]
    for jn, d in res["human_vs_judge"].items():
        for q in ("overall_usability", "edit_completion"):
            v = d[q]
            if v.get("n"):
                md.append(f"| {judge_names.get(jn, jn)} | {question_names[q]} | {v['n']} | {v['human_fail']} | {pct(v['agreement'])} | "
                          f"{100 * v['agreement_w']:.1f}% | {k2(v['kappa_full'])} | {k2(v['kappa_fail'])} |")
        for bound in ("lower_bound", "upper_bound"):
            v = d["action_compatibility_approx"][bound]
            weighted_agreement = "–" if v.get("agreement_w") is None else f"{100 * v['agreement_w']:.1f}%"
            bound_name = "下界" if bound == "lower_bound" else "上界"
            md.append(f"| {judge_names.get(jn, jn)} | 动作兼容性（{bound_name}） | {v.get('n', 0)} | "
                      f"{v.get('pos_first', 0)} | {pct(v.get('agreement'))} | "
                      f"{weighted_agreement} | "
                      f"{k2(v.get('kappa'))} | – |")
    s = res["start_state_vs_leak_check"]
    md += ["", "## 起始状态泄漏检查器", "",
           f"人工审核第二题与 v11 的 `p_leak ≥ {THETA_LEAK}` 判定比较：有效数 {s.get('n', 0)}，一致率 {pct(s.get('agreement'))}，"
           f"κ 系数 {k2(s.get('kappa'))}；精确率 {pct(s.get('leak_check_precision'))}，召回率 {pct(s.get('leak_check_recall'))}。", "",
           "## 筛选器通过样本中的加权条件失败率", "",
           "点估计不计入无法判断的答案；同时报告其加权下界和上界。编辑未完成的严格口径包括部分完成和未完成；宽松口径只包括未完成。", "",
           "| 评审来源 | 指标 | 不筛选 | v10 | v11 | v11 − v10（百分点） | v10 − 不筛选（百分点） |",
           "|---|---|---|---|---|---|---|"]
    for src, d in res["rates"].items():
        for metric, values in d.items():
            if metric in ("paired", "usable_retention"):
                continue
            pr = d["paired"][metric]
            md.append(f"| {judge_names.get(src, src)} | {metric_names.get(metric, metric)} | {wp(values['none'])} | {wp(values['v10'])} | {wp(values['v11'])} | "
                      f"{dp(pr['v11-v10'])} | {dp(pr['v10-none'])} |")
    rt = res["rates"]["human"]["usable_retention"]
    md += ["", "人工判断为可用样本的筛选器保留率 P（筛选器通过｜整体可用）："
           + "；".join(f"{rule_names.get(r, r)}：{wp(rt[r])}" for r in F2_RULES),
           "", "## 两位审核员的一致性", ""]
    if "a1_vs_a2" in res:
        c = res["a1_vs_a2"]
        md += [f"双人复核子集：{c['n']} 条（在 v11 抽样层内随机抽取）。", "",
               "| 必答问题 | 有效数 | 一致率及区间 | κ（全部答案） | κ（失败与非失败）［95% 区间］ |",
               "|---|---:|---|---:|---|"]
        md += [f"| {question_names.get(q, q)} | {v['n']} | {pct(v['agreement'])} | {k2(v['kappa'])} | "
               f"{k2(v['kappa_fail'])} [{k2(v['kappa_fail_ci'][0])}, {k2(v['kappa_fail_ci'][1])}] |"
               for q, v in c["questions"].items()]
        md.append("按 v11 抽样层统计的整体可用性：" + "；".join(
            f"{cell_names.get(cc, cc)}：有效数 {x.get('n', 0)}，κ 系数 {k2(x.get('kappa'))}"
            for cc, x in c["overall_usability_by_v11_cell"].items()))
        md.append(f"两位审核员对整体可用性的答案不一致：{len(c['disagree_overall_usability'])} 条。")
        reason_counts = res["issue_reason_counts_descriptive"]
        reason_lines = []
        for who, counts in reason_counts.items():
            readable = "；".join(f"{reason_names.get(reason, reason)}：{count} 次"
                                 for reason, count in sorted(counts.items())) or "无选择记录"
            reason_lines.append(f"{reviewer_names.get(who, who)}：{readable}")
        md.append("条件式异常原因选择次数（仅作描述，可多选）：" + "。".join(reason_lines))
        md.append("这些原因标签不能推导每种故障各自的独立阳性率或 κ 系数。")
    md += ["", "统计边界：保留两位审核员的原始答案。原因仅用于事后描述问题类型，不代替已删除的逐项故障判断。", ""]
    stem.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0



def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-audit", default=str(REPO / "outputs/tmp/model_audit"))
    ap.add_argument("--human-calib", default=str(REPO / "outputs/tmp/human_calib"))
    ap.add_argument("--auditor", default=None, help="required except with --human-calib-f2")
    ap.add_argument("--auditor2", default=None)
    ap.add_argument("--auditor2-dir", default=None,
                    help="second-judge audit dir (a subset of --model-audit, e.g. <model-audit>/j2); its sample.jsonl "
                         "carries weight_j2, used for every second-judge and consensus rate")
    ap.add_argument("--decisions", default=None)
    ap.add_argument("--human", default=None)
    ap.add_argument("--human2", default=None)
    ap.add_argument("--eye120", action="store_true")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--final", action="store_true", help="refuse incomplete A1/A2 labels in fresh-2 final report")
    ap.add_argument("--human-calib-f2", default=None, help="fresh-test-2 human set (build_human_calib_f2.py output)")
    ap.add_argument("--fresh2", default=str(REPO / "outputs/tmp/v11/fresh2"), help="judge labels for --human-calib-f2")
    ap.add_argument("--labels-dir", default=None, help="--human-calib-f2: read labels from here (dry runs)")
    ap.add_argument("--out", default=None, help="--human-calib-f2: output dir (default: the set dir)")
    ap.add_argument("--make-synthetic", default=None, metavar="DIR", help="--human-calib-f2: write dry-run labels to DIR")
    a = ap.parse_args()
    if a.human_calib_f2:
        return human_f2(a)
    if not a.auditor:
        ap.error("--auditor is required")
    ma, hc = Path(a.model_audit), Path(a.human_calib)
    sample = {s["item"]: s for s in jl(ma / "sample.jsonl")}
    M = {d["item"]: d for d in jl(ma / f"labels_{a.auditor}.jsonl")}
    tag = "v8r"
    dec = {i: s["decision_v8r"] for i, s in sample.items()}
    if a.decisions:
        tag = Path(a.decisions).stem.replace("decisions_", "")
        dec.update({d["item"]: d["decision"] for d in jl(Path(a.decisions))})
    res = {"auditor": a.auditor, "decisions": tag, "sample": len(sample), "auditor_labelled": len(set(M) & set(sample)),
           "auditor_meta": json.loads((ma / f"labels_{a.auditor}.meta.json").read_text())
           if (ma / f"labels_{a.auditor}.meta.json").exists() else None}

    rows_all = [{"item": i, "w": s["weight"], "decision": dec[i], "s": s, "m": M[i],
                 "usable": M[i]["usable"]} for i, s in sample.items() if i in M]
    rows = [r for r in rows_all if r["usable"] in ("yes", "no")]
    acc = lambda r: r["decision"] == "accepted"  # noqa: E731
    rej = lambda r: r["decision"] == "rejected"  # noqa: E731
    bad = lambda r: r["usable"] == "no"  # noqa: E731
    good = lambda r: r["usable"] == "yes"  # noqa: E731
    R = {"FA": rate(rows, acc, bad), "FRr": rate(rows, rej, good), "retention": rate(rows, good, acc),
         "miss": rate(rows, bad, acc), "auditor_unsure": sum(r["usable"] == "unsure" for r in rows_all),
         "FA_unsure_as_unusable": rate([dict(r, usable="no" if r["usable"] == "unsure" else r["usable"]) for r in rows_all], acc, bad)}
    res["gate_vs_auditor"] = R
    st = json.loads((ma / "strata.json").read_text())
    n_rel = sum(v["N_release"] for k, v in st["strata"].items() if k.startswith("pass"))
    if R["FA"].get("p_w") is not None:
        res["expected_unusable_in_release"] = {"released_units_v8r": n_rel, "estimate": round(R["FA"]["p_w"] * n_rel),
                                               "ci": [round(R["FA"]["ci_w"][0] * n_rel), round(R["FA"]["ci_w"][1] * n_rel)]}
    res["failure_types_among_accepts"] = {q: rate(rows_all, acc, lambda r, q=q: r["m"].get(q) in FAIL[q]) for q in QS[:5]}
    dims = {"source type": lambda s: "real" if s["src"].get("real") else "sim", "family": lambda s: s["family"],
            "collection": lambda s: s["src"].get("domain"), "embodiment": lambda s: s["src"].get("embodiment"),
            "motion domain": lambda s: "in" if s.get("boundary") == [] else "out",
            "evidence group": lambda s: s["evidence_group"], "VLM rescue": lambda s: s["motion_rescue"],
            "motion source": lambda s: s["motion"],
            "any check disabled": lambda s: "partial" if s["skipped_v8r"] else "all applicable"}
    res["by"] = {dn: {v: {"FA": rate([r for r in rows if str(k(r["s"])) == v], acc, bad),
                          "FRr": rate([r for r in rows if str(k(r["s"])) == v], rej, good)}
                      for v in sorted({str(k(r["s"])) for r in rows})} for dn, k in dims.items()}

    if a.auditor2:
        ma2 = Path(a.auditor2_dir) if a.auditor2_dir else ma
        M2 = {d["item"]: d for d in jl(ma2 / f"labels_{a.auditor2}.jsonl")}
        w2 = {s["item"]: s.get("weight_j2") or s["weight"] for s in jl(ma2 / "sample.jsonl")}
        both = sorted(set(M) & set(M2))
        res["model_model"] = {q: {"n": len(both), "kappa": kappa([M[i].get(q) for i in both], [M2[i].get(q) for i in both]),
                                  "kappa_fail": kappa([M[i].get(q) in FAIL[q] for i in both], [M2[i].get(q) in FAIL[q] for i in both]),
                                  "agreement": sum(M[i].get(q) == M2[i].get(q) for i in both) / max(1, len(both))} for q in QS}
        cons = {i: {"usable": M[i]["usable"] if M[i]["usable"] == M2[i]["usable"] else "unsure"} for i in both}
        pair = {i: (M[i]["usable"], M2[i]["usable"]) for i in both}
        strict = {i: {"usable": "no" if "no" in p else ("yes" if p == ("yes", "yes") else "unsure")} for i, p in pair.items()}
        lenient = {i: {"usable": "no" if p == ("no", "no") else ("yes" if "yes" in p else "unsure")} for i, p in pair.items()}
        res["gate_vs_judges"] = {}
        for name, L, W in ((a.auditor, M, None), (f"{a.auditor} (on the {a.auditor2} subset)", {i: M[i] for i in both}, w2),
                           (a.auditor2, M2, w2), ("consensus", cons, w2), ("either judge fails (strict)", strict, w2),
                           ("both judges fail (lenient)", lenient, w2)):
            rr = [{"item": i, "w": W[i] if W else s["weight"], "decision": dec[i], "s": s, "usable": L[i]["usable"]}
                  for i, s in sample.items() if i in L]
            ok = [r for r in rr if r["usable"] in ("yes", "no")]
            res["gate_vs_judges"][name] = {"FA": rate(ok, acc, bad), "FRr": rate(ok, rej, good), "retention": rate(ok, good, acc),
                                           "excluded_unsure_or_disagree": len(rr) - len(ok)}
        res["judges_disagree_usable"] = sorted(i for i in both if M[i]["usable"] != M2[i]["usable"])

    # --- human validation of the auditor
    fallback = {}
    if a.human:
        cal = {s["item"]: s for s in jl(hc / "sample.jsonl")}
        H1 = last_complete(hc / "labels" / f"{a.human}.jsonl")
        H2 = last_complete(hc / "labels" / f"{a.human2}.jsonl") if a.human2 else {}
        dbl = sorted(set(H1) & set(H2))
        res["human_inter_annotator"] = {q: {"n": len(dbl), "kappa": kappa([H1[i].get(q) for i in dbl], [H2[i].get(q) for i in dbl]),
                                            "kappa_fail": kappa([H1[i].get(q) in FAIL[q] for i in dbl], [H2[i].get(q) in FAIL[q] for i in dbl]),
                                            "agreement": sum(H1[i].get(q) == H2[i].get(q) for i in dbl) / max(1, len(dbl))} for q in QS}
        pairs = [{"item": i, "w": cal[i]["calib_weight"], "h": H1[i], "m": M[i], "decision": dec.get(i, cal[i]["decision_v8r"]),
                  "cell": cal[i]["calib_cell"]} for i in cal if i in H1 and i in M]
        res["auditor_vs_human"] = {q: per_question(pairs, q) for q in QS}
        res["auditor_vs_human_by_cell"] = {c: {q: per_question([p for p in pairs if p["cell"] == c], q) for q in ("robot", "usable")}
                                           for c in sorted({p["cell"] for p in pairs})}
        accp = [p for p in pairs if p["decision"] == "accepted"]
        for q in QS:
            if not res["auditor_vs_human"][q].get("reliable", True):
                hr = [{"w": p["w"], "f": p["h"].get(q) in FAIL[q]} for p in accp if p["h"].get(q) and p["h"].get(q) != "unsure"]
                k, n, W = sum(x["f"] for x in hr), len(hr), sum(x["w"] for x in hr)
                pw = sum(x["w"] for x in hr if x["f"]) / W if W else None
                fallback[q] = {"source": "human calibration set (gate accepts only)", "k": k, "n": n,
                               "p": wilson(k, n), "p_w": pw}
        # misclassification-corrected FA from the auditor's usable answers, with human-measured se/sp among accepts
        def se_sp(ps):
            hb = [p for p in ps if p["h"].get("usable") in ("yes", "no") and p["m"].get("usable") in ("yes", "no")]
            nb = [p for p in hb if p["h"]["usable"] == "no"]
            ng = [p for p in hb if p["h"]["usable"] == "yes"]
            se = sum(p["m"]["usable"] == "no" for p in nb) / len(nb) if nb else None
            sp = sum(p["m"]["usable"] == "yes" for p in ng) / len(ng) if ng else None
            return se, sp
        se, sp = se_sp(pairs)
        fa_obs = R["FA"].get("p_w")
        corr = rogan_gladen(fa_obs, se, sp)
        rng, boots = random.Random(0), []
        arows = [r for r in rows if acc(r)]
        for _ in range(a.boot if corr is not None else 0):
            bp = [rng.choice(pairs) for _ in pairs]
            br = [rng.choice(arows) for _ in arows]
            W = sum(r["w"] for r in br)
            c = rogan_gladen(sum(r["w"] for r in br if bad(r)) / W if W else None, *se_sp(bp))
            if c is not None:
                boots.append(c)
        boots.sort()
        res["FA_corrected"] = {"auditor_se_unusable": se, "auditor_sp_usable": sp, "FA_auditor_w": fa_obs, "FA_corrected": corr,
                               "ci": [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]] if boots else None}
    res["fallback"] = fallback

    if a.eye120:
        ed = ma / "eye120"
        E = {d["item"]: d for d in jl(ed / f"labels_{a.auditor}.jsonl")}
        ea = json.loads((REPO / "outputs/bench/cache/w1/pilot/report/eye_audit_2026-10-01.json").read_text())
        badi = set(ea["bad_idx"])
        its = [i for i in E if E[i]["usable"] in ("yes", "no")]
        eg = [int(i[1:]) not in badi for i in its]
        mg = [E[i]["usable"] == "yes" for i in its]
        nb = sum(not g for g in eg)
        res["eye120"] = {"provenance": "CONSISTENCY check, not human validation: eye_audit_2026-10-01.json was labelled by a Claude Opus 5.5 agent from 4-frame source-over-generated sheets",
                         "n": len(its), "auditor_unsure": sum(E[i]["usable"] == "unsure" for i in E),
                         "agreement": wilson(sum(a_ == b for a_, b in zip(eg, mg)), len(its)), "kappa": kappa(eg, mg),
                         "bad_caught": wilson(sum((not g) and (not m) for g, m in zip(eg, mg)), nb),
                         "good_kept": wilson(sum(g and m for g, m in zip(eg, mg)), len(its) - nb)}

    for r in rows_all:
        r.pop("s")
    res["items_detail"] = rows_all
    out = ma / f"analysis_{a.auditor}_{tag}"
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=str))

    pct = lambda w: "–" if not w or w[0] is None else f"{100 * w[0]:.1f}% [{100 * w[1]:.1f}, {100 * w[2]:.1f}]"  # noqa: E731
    md = [f"# Model audit of the release gate ({tag}; auditor {a.auditor})", "",
          f"{res['auditor_labelled']} of {len(sample)} sampled videos labelled; {R['auditor_unsure']} 'unsure' on usable.", "",
          "## Gate vs auditor (Wilson 95% CI; weighted = design-weighted onto the full release)", ""]
    for k, lab in (("FA", "false accept P(auditor unusable | gate accept)"), ("FRr", "P(auditor usable | gate reject)"),
                   ("retention", "usable retention P(accept | usable)"), ("miss", "P(accept | unusable)"),
                   ("FA_unsure_as_unusable", "FA with auditor-unsure counted unusable")):
        md.append(f"- {lab}: {fmt(R[k])}")
    if "expected_unusable_in_release" in res:
        e = res["expected_unusable_in_release"]
        md.append(f"- expected unusable among {e['released_units_v8r']} released pairs: {e['estimate']} [{e['ci'][0]}, {e['ci'][1]}]")
    md += ["", "## Failure types among gate accepts (auditor)", ""] + [f"- {q}: {fmt(v, False)}" for q, v in res["failure_types_among_accepts"].items()]
    if "auditor_vs_human" in res:
        md += ["", "## Auditor vs human (calibration set)", "",
               "| question | n | human fails | agreement | kappa (fail vs ok) | sensitivity | specificity | reliable |", "|---|---:|---:|---|---|---|---|---|"]
        for q, v in res["auditor_vs_human"].items():
            if v.get("n"):
                kf = v["kappa_fail"]
                md.append(f"| {q} | {v['n']} | {v['human_fail']} | {pct(v['agreement'])} | {'–' if kf is None else f'{kf:.2f}'} | "
                          f"{pct(v['sensitivity'])} | {pct(v['specificity'])} | {'yes' if v['reliable'] else 'NO -> human fallback'} |")
        md += ["", "Human inter-annotator (double-labelled): " + ", ".join(
            f"{q} kappa {v['kappa_fail']:.2f}" for q, v in res["human_inter_annotator"].items() if v["n"] and v["kappa_fail"] is not None)]
        fc = res["FA_corrected"]
        if fc["FA_corrected"] is not None:
            md.append(f"- misclassification-corrected FA: {100 * fc['FA_corrected']:.1f}%"
                      + (f" [{100 * fc['ci'][0]:.1f}, {100 * fc['ci'][1]:.1f}]" if fc["ci"] else "")
                      + f" (auditor se {fc['auditor_se_unusable']:.2f}, sp {fc['auditor_sp_usable']:.2f})")
        for q, v in fallback.items():
            md.append(f"- fallback {q}: human failure rate among gate accepts {pct(v['p'])}"
                      + (f", weighted {100 * v['p_w']:.1f}%" if v["p_w"] is not None else ""))
    if "eye120" in res:
        e = res["eye120"]
        ks = "–" if e["kappa"] is None else f"{e['kappa']:.2f}"
        md += ["", f"## Auditor vs eye120 labels ({e['provenance']})", "",
               f"- n {e['n']} (unsure {e['auditor_unsure']}): agreement {pct(e['agreement'])}, kappa {ks}, "
               f"bad caught {pct(e['bad_caught'])}, good kept {pct(e['good_kept'])}"]
    if "model_model" in res:
        md += ["", "## Gate under each judge and their consensus (consensus = both judges agree on usable)", "",
               "| judge | FA P(unusable given accept) | P(usable given reject) | usable retention | excluded |", "|---|---|---|---|---:|"]
        md += [f"| {n} | {fmt(v['FA'])} | {fmt(v['FRr'])} | {fmt(v['retention'])} | {v['excluded_unsure_or_disagree']} |"
               for n, v in res["gate_vs_judges"].items()]
        md += ["", f"## Judge-judge agreement ({a.auditor} vs {a.auditor2})", "",
               "| question | kappa (all answers) | kappa (failure vs not) | raw agreement |", "|---|---|---|---:|"]
        k2 = lambda x: "–" if x is None else f"{x:.2f}"  # noqa: E731
        md += [f"| {q} | {k2(v['kappa'])} | {k2(v['kappa_fail'])} | {100 * v['agreement']:.1f}% |"
               for q, v in res["model_model"].items()]
        md.append(f"- items where the judges disagree on usable: {len(res['judges_disagree_usable'])}")
    for dn, d in res["by"].items():
        md += ["", f"## By {dn}", "", "| value | FA | usable among rejects |", "|---|---|---|"] + \
              [f"| {v} | {fmt(x['FA'])} | {fmt(x['FRr'])} |" for v, x in d.items()]
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:14]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
