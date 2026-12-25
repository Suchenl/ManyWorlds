#!/usr/bin/env python3
"""E2 (pending_results.md) analysis of the fresh-test-2 human calibration (build_human_calib_f2.py).

Reads the frozen four-question sample (protocol f2_fourq_20261022) and the annotator records
A1 (all 100 items) / A2 (the 40-item stratified double-label subset), and writes
_validation_exps/20261023-human-calib-f2/{results.json,results.md}:

  1. Design-weighted (fixed `weight_j2` = N_h / n_h of the j2 draw) overall rates of the four
     direct answers, per screening rule (none / v10 / v11), with stratified bootstrap intervals
     and explicit unknown (无法判断) bounds. Unknowns are censored and bounded, never filled as 0.
  2. The main-paper table numbers: four outcomes among samples accepted under full screening (v11).
  3. Stratified breakdowns by v11 cell (pass / leak / rej) and by run x v11 cell.
  4. A1-vs-A2 per-question agreement and Cohen's kappa on the double-label subset only;
     disagreements are listed separately and never merged into an adjudicated label.
  5. Human start-state answers vs the frozen p_leak>=0.3 checker (separate calibration section;
     model-review calibration is NOT merged here and lives in analyze_model_audit.py outputs).

Statistical routines are imported from analyze_model_audit.py (canonical implementation) so the
numbers reproduce `analyze_model_audit.py --human-calib-f2 ... --human A1 --human2 A2 --final`.

    python scripts/audit/analyze_human_calib_f2.py \
        [--set outputs/tmp/human_calib_f2] [--fresh2 outputs/tmp/v11/fresh2] \
        [--out _validation_exps/20261023-human-calib-f2] [--boot 2000]
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_DEFAULT = REPO / "_validation_exps/20261023-human-calib-f2"

_spec = importlib.util.spec_from_file_location("ama", Path(__file__).resolve().parent / "analyze_model_audit.py")
AMA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AMA)

jl, read_human, f2_validate_answers = AMA.jl, AMA.read_human, AMA.f2_validate_answers
f2_rate, f2_per_question, bin_agree = AMA.f2_rate, AMA.f2_per_question, AMA.bin_agree
wilson, kappa, kappa_ci, rate = AMA.wilson, AMA.kappa, AMA.kappa_ci, AMA.rate
F2_QS, F2_FAIL, F2_RULES, F2_PROTOCOL_VERSION, THETA_LEAK = (
    AMA.F2_QS, AMA.F2_FAIL, AMA.F2_RULES, AMA.F2_PROTOCOL_VERSION, AMA.THETA_LEAK)


def human_edit_failure(u: dict, strict: bool):
    """Strict: partial+incomplete; lenient: incomplete only. Unsure -> censored (None)."""
    h = u["h"]
    x = h.get("edit_completion") if h else None
    if x in (None, "unsure"):
        return None
    return x in {"partial", "no"} if strict else x == "no"


def human_flags() -> dict:
    """Direct four-answer flags; issue-reason tags never fill in or override any answer."""
    def ok(h, q):
        return h is not None and h.get(q) not in (None, "unsure")
    return {
        "overall_unusable": lambda u: None if not ok(u["h"], "overall_usability") else u["h"]["overall_usability"] == "no",
        "action_incompatible": lambda u: AMA.human_action_flag(u["h"]),
        "start_state_leakage": lambda u: None if not ok(u["h"], "start_state") else u["h"]["start_state"] == "yes",
        "edit_incomplete_strict": lambda u: human_edit_failure(u, True),
        "edit_incomplete_lenient": lambda u: human_edit_failure(u, False),
    }


QUESTION_ZH = {
    "action_compatible": "动作兼容性", "start_state": "起始状态泄漏",
    "edit_completion": "编辑完成度", "overall_usability": "整体可用性",
}
METRIC_ZH = {
    "overall_unusable": "整体不可用", "action_incompatible": "动作不兼容",
    "start_state_leakage": "起始状态泄漏", "edit_incomplete_strict": "编辑未完成（严格口径）",
    "edit_incomplete_lenient": "编辑未完成（宽松口径）",
}
RULE_ZH = {"none": "不筛选（总体）", "v10": "v10 通过", "v11": "v11（完全筛选）通过"}
CELL_ZH = {"pass": "v11 通过层", "leak": "起始状态泄漏拒绝层", "rej": "其他原因拒绝层"}


def pct(x):
    """Scale any [..] of proportions to percent; keeps its own length (wilson: [p,lo,hi], boot: [lo,hi])."""
    return None if x is None else [100 * t for t in x]


def pct2(x):
    """Two-element [lo, hi] -> [lo, hi] in percent."""
    return None if x is None else [100 * t for t in x]


def rate_cell(r):
    """Compact view of one f2_rate result (percent)."""
    if not r or r.get("p_w") is None:
        return None
    return {"p_w_pct": 100 * r["p_w"], "ci_strat_boot_pct": pct(r.get("ci_strat_boot")),
            "ci_wilson_kish_pct": pct(r.get("ci_w")), "n": r.get("n"), "n_eff": r.get("n_eff"),
            "unknown_accepted": r.get("unknown_accepted", 0),
            "unknown_weight_share": r.get("unknown_weight_share"),
            "unknown_bounds_pct": pct2(r.get("unknown_bounds"))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", dest="set_dir", default=str(REPO / "outputs/tmp/human_calib_f2"))
    ap.add_argument("--fresh2", default=str(REPO / "outputs/tmp/v11/fresh2"))
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap replicates (f2_rate default 2000)")
    a = ap.parse_args()

    sd, fresh2, out = Path(a.set_dir), Path(a.fresh2), Path(a.out)
    page = json.loads((sd / "page.json").read_text())
    if page.get("protocol_version") != F2_PROTOCOL_VERSION or page.get("questions") != list(F2_QS):
        raise SystemExit(f"{sd}/page.json is not the frozen {F2_PROTOCOL_VERSION} protocol")

    cal = jl(sd / "sample.jsonl")
    H1 = read_human(sd / "labels", "A1", False)
    H2 = read_human(sd / "labels", "A2", False)
    raw1 = jl(sd / "labels/A1.jsonl")
    raw2 = jl(sd / "labels/A2.jsonl")

    U = [{"item": s["item"], "w": s["weight_j2"], "dec": s["dec"], "v11_cell": s["v11_cell"],
          "run": s["run"], "p_leak": s.get("p_leak"), "double": s["double"],
          "h": H1.get(s["item"])} for s in cal]
    HU = [u for u in U if u["h"]]
    dbl = [u for u in U if u["h"] and u["item"] in H2]

    # Completeness / observability bookkeeping (never assume everything is observable).
    def obs(raw, annotator, universe):
        items = {r["item"] for r in raw}
        comp = {r["item"] for r in raw if r.get("complete")}
        partial = sorted(items - comp)
        return {"annotator": annotator, "records": len(raw), "items_touched": len(items),
                "items_complete": len(comp), "items_partial_only": len(partial),
                "items_missing": len(universe - items), "partial_item_ids": partial}
    uni = {u["item"] for u in U}
    uni_dbl = {u["item"] for u in U if u["double"]}

    res = {
        "protocol_version": F2_PROTOCOL_VERSION,
        "generated_by": "scripts/audit/analyze_human_calib_f2.py",
        "set": str(sd), "fresh2": str(fresh2),
        "weights": "fixed weight_j2 (N_h / n_h of the fresh-2 j2 draw; strata.json)",
        "bootstrap": {"reps": a.boot, "grouping": "v11_cell strata", "seed": 47,
                      "kappa_ci": {"reps": 2000, "seed": 0}},
        "items": len(U), "double_items": sum(1 for u in U if u["double"]),
        "observability": {
            "A1": obs(raw1, "A1", uni),
            "A2": obs(raw2, "A2", uni_dbl),
            "note": "records include intermediate saves; analysis uses the latest record per item and only complete ones",
        },
        "assumptions": [
            "weight_j2 used as fixed design weights exactly as frozen in build_human_calib_f2.py / strata.json; "
            "no re-derivation of the j2 draw strata (weights are not uniform within a v11 cell, so the draw's own "
            "strata are finer than the reported cells).",
            "The requested h3/kling x direct/visual_action x accepted/rejected stratification belongs to the earlier "
            "20260925 human-calibration set; this fresh-test-2 sample is stratified by v11 cell (pass/leak/rej) and "
            "its runs are h3 variants only, so strata are reported by v11 cell and run x v11 cell.",
            "'full screening accepted' (主文表) = samples accepted under the v11 decision column.",
            "A2 agreement statistics are computed only on the double-label subset and are not reweighted to the population.",
            "Issue reasons are descriptive multi-select counts only; no per-failure binary labels or kappas are inferred.",
        ],
    }

    # ---- 1. overall design-weighted four-field estimates, per screening rule -----------------------
    flags = human_flags()
    res["overall"] = {m: {r: rate_cell(f2_rate(HU, r, f, a.boot)) for r in F2_RULES} for m, f in flags.items()}

    # ---- 2. paper main-table numbers: accepted under full screening (v11) --------------------------
    res["paper_table_v11_accepted"] = {m: res["overall"][m]["v11"] for m in
                                       ("action_incompatible", "start_state_leakage",
                                        "edit_incomplete_strict", "edit_incomplete_lenient", "overall_unusable")}

    # ---- 3. stratified breakdowns ------------------------------------------------------------------
    def strat(group_key, units):
        g = collections.defaultdict(list)
        for u in units:
            g[group_key(u)].append(u)
        return {k: {"n": len(us), "n_accepted_v11": sum(1 for u in us if u["dec"]["v11"] == "accepted"),
                    "metrics": {m: rate_cell(f2_rate(us, "v11", f, a.boot)) for m, f in flags.items()}}
                for k, us in sorted(g.items()) if len(us) >= 5}
    res["strata_v11_cell_accepted_v11"] = strat(lambda u: u["v11_cell"], HU)
    res["strata_run_x_cell_accepted_v11"] = strat(lambda u: f"{u['run']}|{u['v11_cell']}", HU)

    # ---- 4. A1 vs A2 on the double-label subset ----------------------------------------------------
    ag = {"n": len(dbl), "questions": {}}
    for q in F2_QS:
        ps = [(H1[u["item"]][q], H2[u["item"]][q]) for u in dbl
              if H1[u["item"]].get(q) not in (None, "unsure")
              and H2[u["item"]].get(q) not in (None, "unsure")]
        if not ps:
            continue
        fa = [x in F2_FAIL[q] for x, _ in ps]
        fb = [y in F2_FAIL[q] for _, y in ps]
        ag["questions"][q] = {
            "n": len(ps), "agreement": pct(wilson(sum(x == y for x, y in ps), len(ps))),
            "kappa": kappa([x for x, _ in ps], [y for _, y in ps]),
            "kappa_fail": kappa(fa, fb),
            "kappa_fail_ci": list(kappa_ci(fa, fb)) if len(ps) > 3 else [None, None],
        }
    ag["overall_usability_by_v11_cell"] = {
        c: bin_agree([(u["w"], H1[u["item"]]["overall_usability"] == "no",
                       H2[u["item"]]["overall_usability"] == "no")
                      for u in dbl if u["v11_cell"] == c
                      and H1[u["item"]].get("overall_usability") not in (None, "unsure")
                      and H2[u["item"]].get("overall_usability") not in (None, "unsure")])
        for c in ("pass", "leak", "rej")}
    ag["disagreements"] = [
        {"item": u["item"], "v11_cell": u["v11_cell"], "run": u["run"], "w": u["w"],
         "A1": H1[u["item"]], "A2": H2[u["item"]]}
        for u in dbl if any(H1[u["item"]].get(q) != H2[u["item"]].get(q) for q in F2_QS)]
    ag["disagreement_note"] = ("原始答案保留；任何仲裁/共识必须另列，不得替换或合并两人的原始答案。"
                               "Kappa 只在双人复核子集上计算，不代表总体一致率。")
    res["a1_vs_a2"] = ag

    # ---- 5. separate calibration: human start-state vs frozen p_leak checker (model review NOT merged) ----
    lk = [(u["w"], u["h"]["start_state"] == "yes", u["p_leak"] >= THETA_LEAK) for u in HU
          if u["p_leak"] is not None and u["h"].get("start_state") not in (None, "unsure")]
    chk = dict(bin_agree(lk), theta=THETA_LEAK)
    pos = [x for x in lk if x[2]]
    hp = [x for x in lk if x[1]]
    chk["leak_check_precision"] = pct(wilson(sum(x[1] for x in pos), len(pos))) if pos else None
    chk["leak_check_recall"] = pct(wilson(sum(x[2] for x in hp), len(hp))) if hp else None
    chk["n_p_leak_missing"] = sum(1 for u in HU if u["p_leak"] is None)
    res["start_state_vs_leak_checker"] = chk
    res["model_review_calibration_note"] = (
        "人工与自动评审（Opus 5.5 / GPT-5.6 / p_leak 检查器）的校准单独进行，不与人工总体估计合并；"
        "模型对照数字见 outputs/tmp/human_calib_f2/analysis_A1_A2.json（analyze_model_audit.py）。")

    # ---- write results.json --------------------------------------------------------------------------
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))

    # ---- results.md ----------------------------------------------------------------------------------
    P = lambda r, key="ci_strat_boot_pct": ("–" if not r or r.get("p_w_pct") is None else (  # noqa: E731
        f"{r['p_w_pct']:.1f} [{r.get(key)[0]:.1f}, {r.get(key)[1]:.1f}]"
        if r.get(key) and r[key][0] is not None else f"{r['p_w_pct']:.1f}"))
    K = lambda x: "–" if x is None else f"{x:.2f}"  # noqa: E731
    md = ["# E2 人工质量校准（新测试集 2，四题协议 f2_fourq_20261022）", "",
          f"数据：`{sd}`（labels A1 {len(raw1)} 行 / A2 {len(raw2)} 行，含中间保存；"
          f"完成条目 A1 {obs(raw1, 'A1', uni)['items_complete']}/{len(uni)}、"
          f"A2 {obs(raw2, 'A2', uni_dbl)['items_complete']}/{len(uni_dbl)}）。"
          "分析只取每人每条目的最新 complete 记录；无法判断（unsure）作缺失并给出加权上下界，不填零。",
          "", "## 1. 总体四字段加权估计（weight_j2 固定设计权重）", "",
          "点估计不计入无法判断；区间为按 v11 层分层的自助抽样 95% 区间（seed=47），另附加权威尔逊/基什区间。", "",
          "| 指标 | 筛选条件 | 加权率%（分层 bootstrap 95% CI） | 加权率%（Wilson/Kish） | 有效数 | 无法判断（接受侧） | 加权 unknown 界 [下, 上] |",
          "|---|---|---|---|---:|---:|---|"]
    for m in ("overall_unusable", "action_incompatible", "start_state_leakage",
              "edit_incomplete_strict", "edit_incomplete_lenient"):
        for r in F2_RULES:
            c = res["overall"][m][r]
            ub = c["unknown_bounds_pct"] if c else None
            md.append(f"| {METRIC_ZH[m]} | {RULE_ZH[r]} | {P(c)} | {P(c, 'ci_wilson_kish_pct')} | "
                      f"{c['n'] if c else '–'} | {c['unknown_accepted'] if c else '–'} | "
                      f"{('[' + f'{ub[0]:.1f}, {ub[1]:.1f}' + ']') if ub and ub[0] is not None else '–'} |")
    md += ["", "## 2. 主文空表 `fig/tab_human_pending.tex` 填写（full screening = v11 通过样本）", "",
           "表中 Rate 与 95% interval 依次取下表「加权率%」与「分层 bootstrap CI」列；严格口径为编辑未完成主指标，宽松口径进补充。", "",
           "| Human outcome（论文行） | 加权率% | 95% interval | 有效数 | unknown 界 |",
           "|---|---|---|---:|---|"]
    paper_row = {"action_incompatible": "Action incompatible", "start_state_leakage": "Start-state leakage",
                 "edit_incomplete_strict": "Edit incomplete（严格口径）", "overall_unusable": "Overall unusable"}
    CISTR = lambda c: ("–" if not c or not c.get("ci_strat_boot_pct") or c["ci_strat_boot_pct"][0] is None  # noqa: E731
                       else f"[{c['ci_strat_boot_pct'][0]:.1f}, {c['ci_strat_boot_pct'][1]:.1f}]")
    for m, label in paper_row.items():
        c = res["paper_table_v11_accepted"][m]
        md.append(f"| {label} | {P(c)} | {CISTR(c)} | "
                  f"{c['n'] if c else '–'} | {P(c, 'unknown_bounds_pct') if c else '–'} |")
    md += ["", "填写说明：把表中四个 Rate 值替换 `\\pendingvalue`（Rate 列），95% interval 列替换第二个 `\\pendingvalue`；"
           "保留 `tab:human-calibration` 标签与四行语义。caption 应注明：n=100 主审（有效分母见表）、"
           "A2 复核 40 条、weight_j2 加权、v11 通过样本、unsure 作缺失并给界；编辑未完成采用严格口径（部分完成计入）。", "",
           "## 3. 分层区间（v11 通过样本内）", "", "### 3.1 按 v11 抽样层", "",
           "| 层 | 条目数 | v11 接受数 | 整体不可用% | 动作不兼容% | 起始状态泄漏% | 编辑未完成（严格）% |", "|---|---:|---:|---|---|---|---|"]
    for c, d in res["strata_v11_cell_accepted_v11"].items():
        mm = d["metrics"]
        md.append(f"| {CELL_ZH.get(c, c)} | {d['n']} | {d['n_accepted_v11']} | {P(mm['overall_unusable'])} | "
                  f"{P(mm['action_incompatible'])} | {P(mm['start_state_leakage'])} | {P(mm['edit_incomplete_strict'])} |")
    md += ["", "### 3.2 按 run × v11 层", "",
           "| run | 层 | 条目数 | v11 接受数 | 整体不可用% | 动作不兼容% | 起始状态泄漏% | 编辑未完成（严格）% |",
           "|---|---|---:|---:|---|---|---|---|"]
    for c, d in res["strata_run_x_cell_accepted_v11"].items():
        run, cell = c.split("|")
        mm = d["metrics"]
        md.append(f"| {run} | {CELL_ZH.get(cell, cell)} | {d['n']} | {d['n_accepted_v11']} | {P(mm['overall_unusable'])} | "
                  f"{P(mm['action_incompatible'])} | {P(mm['start_state_leakage'])} | {P(mm['edit_incomplete_strict'])} |")
    md += ["", "注：本集合的 run 均为 h3 变体，不存在 kling 或 direct/visual_action 维度（该分层属于 20260925 旧集）；"
           "分层内条目较少，区间仅供描述，不下结论。", "",
           "## 4. A1/A2 一致率与 Kappa（仅双人复核子集，n=40）", "",
           "| 必答问题 | 有效数 | 一致率% [95% CI] | κ（全部答案） | κ（失败/非失败） [95% CI] |", "|---|---:|---|---|---|"]
    for q in F2_QS:
        v = ag["questions"].get(q)
        if not v:
            continue
        ci = v["kappa_fail_ci"]
        md.append(f"| {QUESTION_ZH[q]} | {v['n']} | {v['agreement'][0]:.1f} [{v['agreement'][1]:.1f}, {v['agreement'][2]:.1f}] | "
                  f"{K(v['kappa'])} | {K(v['kappa_fail'])} [{K(ci[0])}, {K(ci[1])}] |")
    md += ["", "A2 是按 v11 层随机抽取的分层复核子集，一致率不外推为总体一致率；"
           "整体可用性分歧按层分解见 results.json（`a1_vs_a2.overall_usability_by_v11_cell`）。", "",
           "### 分歧条目（另列，不合并仲裁）", "",
           "| item | v11 层 | run | A1 四答 | A2 四答 |", "|---|---|---|---|---|"]
    for d in ag["disagreements"]:
        q4 = lambda h: "/".join(str(h.get(q)) for q in F2_QS)  # noqa: E731
        md.append(f"| `{d['item']}` | {CELL_ZH.get(d['v11_cell'], d['v11_cell'])} | {d['run']} | {q4(d['A1'])} | {q4(d['A2'])} |")
    agp = pct(chk["agreement"]) if chk.get("agreement") else None
    prp = chk["leak_check_precision"]
    rcp = chk["leak_check_recall"]
    md += ["", "两位审核员的原始答案全部保留（`labels/A1.jsonl`、`labels/A2.jsonl`）；负责人后续仲裁必须另列，不得覆盖原始答案或冒充两人一致。", "",
           "## 5. 分开的校准（不合并）", "",
           f"人工第 2 题与冻结的 `p_leak ≥ {THETA_LEAK}` 检查器：有效数 {chk.get('n', 0)}，"
           + (f"一致率 {agp[0]:.1f}% [{agp[1]:.1f}, {agp[2]:.1f}]，κ {K(chk.get('kappa'))}；" if agp else "一致率 –；")
           + (f"检查器精确率 {prp[0]:.1f}% [{prp[1]:.1f}, {prp[2]:.1f}]，" if prp else "检查器精确率 –，")
           + (f"召回率 {rcp[0]:.1f}% [{rcp[1]:.1f}, {rcp[2]:.1f}]" if rcp else "召回率 –")
           + f"（p_leak 缺失 {chk['n_p_leak_missing']} 条，不计入）。", "",
           "与自动评审模型（Opus 5.5 / GPT-5.6）的一致性属于模型评审校准，单独见 "
           "`outputs/tmp/human_calib_f2/analysis_A1_A2.json`；本文不把模型评审与人工结果合并成单一数字。", "",
           "## 6. 假设与限制", ""]
    md += [f"- {x}" for x in res["assumptions"]]
    md += ["- 主审与复核均无法覆盖全部 80,894 条发布数据；人工校准只校准模型评审，不构成全量人工真值。",
           "- 分层子样本量小（如 rej 层 n=15），分层区间宽，仅作描述。",
           "- 合成演练（_SYNTHETIC_dryrun）数字一律不得引用。",
           "",
           f"复现：`python3 scripts/audit/analyze_human_calib_f2.py --set {sd} --fresh2 {fresh2} --out {out}`"]
    (out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {out}/results.json and {out}/results.md")
    print(json.dumps({"paper_table_v11_accepted": res["paper_table_v11_accepted"]}, ensure_ascii=False, indent=1))
    print(json.dumps({"a1_vs_a2_kappa": {q: v["kappa"] for q, v in ag["questions"].items()}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
