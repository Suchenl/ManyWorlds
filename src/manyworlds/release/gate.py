"""Release gate (gate_rule_v4) over the stored verification scores of one generated unit.

v4 = v3 (``report/gate_rule_v3.json``: ``pck_0.05 >= 0.628``, ``obj_traj_err <= 0.3``, view check
``view_err <= 0.1`` when SIFT ``match_frac >= 0.5``, otherwise the structural fallback
``struct_err <= 0.03`` and ``struct_cc >= 0.3``) + for the object family the VLM edit check
``p_edit >= 0.93`` (``report/gate_rule_v4.json``). v5 = v4 + for real (pseudo-GT) sources whose
source-video tracker ceiling ``pck_ceiling`` is below 0.628 the pck bar becomes ``0.85 * ceiling``, and
the pck check is skipped below a ceiling of 0.3 (``report/gate_rule_v5.json``). v6 = v5 for every source:
sim sources with exact GT can have a low tracker ceiling too (``report/gate_rule_v6.json``). Same decision code as
``assets/paper/fig/src/htmlfig.verdict``: a metric that is absent / NaN is skipped (recorded in
``skipped``). A unit without a preservation score file (or an object edit without ``p_edit``) is
``unscored`` unless one of the checks that are available already fails (then ``rejected``).
"""

from __future__ import annotations
import os

import json
import math
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

from manyworlds.bench.paths import BENCH_OUT

PILOT = BENCH_OUT / "cache" / "w1" / "pilot"
REPORT = PILOT / "report"
GATE_VERSION = "gate_rule_v6"
DEFAULT_V3 = {"keys": {"pck_0.05": {"theta": 0.628, "hib": True}, "obj_traj_err": {"theta": 0.3, "hib": False}},
              "view": {"theta": 0.1, "min_match_frac": 0.5, "struct_theta": 0.03, "struct_min_cc": 0.3},
              "view_jsonl": {"h3_s": ["", "h3_sv"]}}
DEFAULT_V4 = {"object_edit": {"families": ["object"], "key": "p_edit", "theta": 0.93,
                              "jsonl": "cache/w1/pilot/vjudge/object_vl32.jsonl"}}
# W1 components whose failure (e.g. tracker OOM) leaves a gate key unset; a skipped key must not pass the unit
GATE_COMPONENTS = ("sam3", "sam2", "cowtracker", "tapnextpp")
DEFAULT_V5 = {"pck_ceiling": {"key": "pck_0.05", "ratio": 0.85, "min_ceiling": 0.3, "real_only": False}}
# v7 (require_edit, dataset release): the VLM edit check for the five non-object families and an absolute
# brightness floor for every family; thresholds frozen on the eye-labelled pilot (docs/cvpr_plan.md)
DEFAULT_V7 = {"appearance_edit": {"families": ["scene", "lighting", "material", "clutter", "robot_appearance"],
                                  "key": "p_edit", "theta": 0.5},
              "exposure": {"key": "luma", "min": 15.0}}
GATE_VERSION_EDIT = "gate_rule_v7"
# v8 (default, motion="v8"; motion="v7" keeps the GT pck check): the robot-motion check compares the generated-video
# track with the SAME tracker's track on the source video (symmetric PCK, scripts/dataset/motion_v8_track.py +
# metrics/motion_check.py) instead of with GT; units without the motion keys, or with too little keypoint coverage,
# keep the v7 pck check (outputs/tmp/kp_redesign/REPORT.md). Motion keys come from the score file or from
# <motion_dir>/<run>/<unit>.json.
DEFAULT_V8 = {"motion": {"replaces": "pck_0.05", "key": "motion_sym_pck03", "theta": 0.6701, "hib": True,
                         "cov_key": "motion_cov", "min_cov": 0.3}}
GATE_VERSION_MOTION = "gate_rule_v8"
# v8 + rescue (default, motion_rescue=True): outside the prior applicability boundary of the motion check
# (motion_check.applicability) a motion-check reject stands only when the side-by-side VLM (metrics/motion_vlm.py,
# <motion_vlm_dir>/<run>/<unit>.json from scripts/dataset/motion_vlm_rescue.py) gives p_same_motion <= theta;
# without that score such a unit is unscored (pending_motion_vlm). motion_rescue=False is pure v8 (paper ablation).
DEFAULT_V8_RESCUE = {"key": "p_same_motion", "theta": 0.1483, "hib": True}
GATE_VERSION_RESCUE = "gate_rule_v8r"
# v9 (opt-in, rule="v9" = v8r + ghost + temporal + exposure_vis; v8r stays the default) adds, after the v8r decision:
#   ghost     reject when p_arm >= 0.2 on a source with one arm never in view (bench/models/base.hidden_arm of the
#             source gt.npz; ghost_scope="all" checks every unit): side-by-side Qwen3.8-27B (no thinking) "extra robot
#             arm / robot part not in the source" (outputs/tmp/ghost/{REPORT.md,ghost_vlm.py}); p_arm from the score
#             file or the ghost_vlm jsonl records {"unit", "run", "p_arm"} (later files win; "error" records count as
#             missing). Outside hidden-arm sources p_arm >= 0.2 also fires on intact dual-arm / recoloured robots
#             (outputs/tmp/gatev9/REPORT.md: 5 of 9 flagged usable eye120 videos), so it is not gated there.
#   temporal  reject when v9_warp_robot > 20 or v9_warp_bg_rel > 0.0861 (generated-minus-source warp error with the
#             source flow, video_quality.temporal_curves, inside the robot /
#             luminance-normalized outside robot + object; outputs/tmp/metrics_v9/{REPORT.md,proposal.json}; the
#             proposal's robot bar 17.19 is relaxed to 20, which keeps 3 more usable eye120 videos); keys from the
#             score file or <dir>/<run>/<unit>/gen.json "metrics" (scripts/metrics_v9_score.py).
# Missing keys: no ghost record / non-finite p_arm, or no gen.json, leaves the unit ``unscored`` (pending_ghost /
# pending_temporal) unless another check already rejects it. A gen.json whose warp key is None / NaN (no robot mask,
# empty background region) skips that key, as v3 skips an absent metric.
#   exposure  (exposure_vis) replaces the absolute luma floor: a render with luma < 15 passes when luma >= 8 and the
#             robot stays readable, robot_dr >= 25 (p95 - p5 of the generated luma inside the dilated source robot
#             mask, 8 frames; outputs/tmp/gatev9/{exposure.py,exposure_rule.py}: keeps 155/164 model-labelled usable
#             dark renders, rejects 10/15 unusable). robot_dr comes from the score file or the exposure jsonl
#             records {"run", "unit", "robot_dr"}; a dark render without one is unscored (pending_exposure).
GHOST_ROOT = Path(os.path.expandvars("${MANYWORLDS_OUTPUT}/ghost_fix"))
METRICS_V9_ROOT = Path(os.path.expandvars("${MANYWORLDS_OUTPUT}/metrics_v9"))
EXPOSURE_V9_ROOT = Path(os.path.expandvars("${MANYWORLDS_OUTPUT}/prod/tmp/gatev9/exposure"))
DEFAULT_V9 = {"ghost": {"key": "p_arm", "theta": 0.2, "scope": "hidden_arm",
                        "jsonl": [str(GHOST_ROOT / f"ghost_vlm_{n}.jsonl") for n in ("released", "v9", "gf")],
                        "source_dirs": [str(EXPOSURE_V9_ROOT.parents[2] / "sources"),
                                        str(BENCH_OUT.parent / "dataset" / "sources"), str(BENCH_OUT / "sources")]},
              "temporal": {"keys": {"v9_warp_robot": 20.0, "v9_warp_bg_rel": 0.08609233333333335},
                           "dirs": [str(METRICS_V9_ROOT / "prod" / "prod"), str(METRICS_V9_ROOT / "prod_gf" / "prod")]},
              "exposure": {"key": "luma", "min": 15.0, "luma_min": 8.0, "vis_key": "robot_dr", "vis_min": 25.0,
                           "jsonl": [str(EXPOSURE_V9_ROOT / f) for f in ("feats.jsonl", "feats_extra.jsonl")]}}
GATE_VERSION_V9 = "gate_rule_v9"
# v10 (opt-in, rule="v10") = v9 without the VLM motion rescue (a motion reject outside the applicability domain stands)
# and two more reject conditions, all pre-registered (outputs/tmp/v10/{CANDIDATES,DESIGN}.md; chosen on the 400
# model-audited units, a development set; scripts/audit/gate_v10_candidates.py row E10):
#   ghost_all  p_arm >= 0.5 rejects on every source; hidden-arm sources keep the v9 bar 0.2. Same p_arm records and
#              missing-key rule as v9 (no record -> pending_ghost).
#   bg_family  material edits: v9_warp_bg_rel <= 0.043 (half the v9 bar) — surface edits that swim or smear.
# v10k (rule="v10k") = v10 + keep, added post hoc on the same development set (row F1):
#   keep       v9_keep_lpips_black <= 0.15 (LPIPS of the region the edit must keep, from the same gen.json; only
#              defined where the edit has a keep region, i.e. object / robot_appearance; None skips it as for the
#              other temporal keys) — object identity / appearance changes that obj_traj_err cannot see.
DEFAULT_V10 = {"ghost_all": {"key": "p_arm", "theta": 0.5},
               "bg_family": {"key": "v9_warp_bg_rel", "families": {"material": 0.043}},
               "keep": {"key": "v9_keep_lpips_black", "theta": 0.15}}
GATE_VERSION_V10 = "gate_rule_v10"
GATE_VERSION_V10K = "gate_rule_v10k"
# v11 (opt-in, rule="v11") = v10 + goal-state leakage: reject when p_leak >= 0.3, p_leak = p(Yes) of the Qwen3.8-27B
# judge asked whether the generated start (1% / 10% frames) already shows the task partly done relative to the source
# first / last frame (scripts/audit/leak_vlm.py, prompt frozen in 2ee086c; bar pre-registered in
# outputs/tmp/v11/PREREG.md, picked by leave-one-collection-out CV on the 400 dev units in 12/12 folds). Records
# {"key": "<run>|<unit>", "p_leak"} in leak_*.jsonl under LEAK_ROOT (later lines win); no record -> pending_leak.
LEAK_ROOT = Path(__file__).resolve().parents[3] / "outputs/tmp/v11/leak"
DEFAULT_V11 = {"leak": {"key": "p_leak", "theta": 0.3, "dir": str(LEAK_ROOT)}}
GATE_VERSION_V11 = "gate_rule_v11"
RULES = {"v8r": {"motion": "v8", "motion_rescue": True},
         "v9": {"motion": "v8", "motion_rescue": True, "ghost": True, "temporal": True, "exposure_vis": True},
         "v10": {"motion": "v8", "motion_rescue": False, "ghost": True, "temporal": True, "exposure_vis": True,
                 "v10": True},
         "v10k": {"motion": "v8", "motion_rescue": False, "ghost": True, "temporal": True, "exposure_vis": True,
                  "v10": True, "keep": True},
         "v11": {"motion": "v8", "motion_rescue": False, "ghost": True, "temporal": True, "exposure_vis": True,
                 "v10": True, "leak": True}}


@dataclass
class GateResult:
    status: str                         # accepted | rejected | unscored
    passed: bool | None
    version: str = GATE_VERSION
    failed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    scores: dict = field(default_factory=dict)       # gate inputs: pck_0.05, obj_traj_err, view_err, struct_err, p_edit ...
    metrics: dict = field(default_factory=dict)      # full ScoreRecord.metrics (report-only keys included)
    thresholds: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)      # which files the scores came from

    def to_dict(self) -> dict:
        return asdict(self)


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


@lru_cache(maxsize=None)
def _rules(report: str) -> tuple[dict, dict]:
    rep = Path(report)
    v3 = json.loads((rep / "gate_rule_v3.json").read_text()) if (rep / "gate_rule_v3.json").exists() else DEFAULT_V3
    v4 = json.loads((rep / "gate_rule_v4.json").read_text()) if (rep / "gate_rule_v4.json").exists() else DEFAULT_V4
    v5f = next((rep / f for f in ("gate_rule_v6.json", "gate_rule_v5.json") if (rep / f).exists()), None)
    v5 = json.loads(v5f.read_text()) if v5f else DEFAULT_V5
    return v3, {**v4, **v5}


def pck_theta(rec: dict, key: str, theta: float, rule: dict) -> float | None:
    """Pseudo-GT keypoints the tracker cannot follow even on the source video: when the source-video
    ceiling is below ``theta`` the bar drops to ``ratio * ceiling``; below ``min_ceiling`` the check is
    uninformative and skipped (None)."""
    w1 = (rec.get("extra") or {}).get("w1") or {}
    if rule.get("real_only", True) and not (w1.get("source_policy") or {}).get("real"):
        return theta
    ceil = ((w1.get("timings") or {}).get("pck_ceiling") or {}).get(key)
    if not _finite(ceil) or ceil >= theta:
        return theta
    if ceil < rule["min_ceiling"]:
        return None
    return rule["ratio"] * ceil


@lru_cache(maxsize=None)
def _jsonl_index(path: str, key_fields: tuple[str, ...]) -> dict:
    out = {}
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        if line.startswith("{"):
            d = json.loads(line)
            out[tuple(d.get(k, "") for k in key_fields)] = d
    return out


def score_file(model: str, unit: str, root: str = "", extra_dirs: tuple[Path, ...] = ()) -> Path | None:
    """ScoreRecord path. root "" = main pilot (cache/w1/pilot/{bench,scope}); "_x" = generations/_x/w1root."""
    cands = [Path(d) / model / f"{unit}.json" for d in extra_dirs]
    if root:
        cands.append(BENCH_OUT / "generations" / root / "w1root" / "scores" / model / f"{unit}.json")
    else:
        cands += [PILOT / s / "scores" / model / f"{unit}.json" for s in ("bench", "scope")]
    return next((c for c in cands if c.exists()), None)


def view_record(model: str, unit: str, root: str, v3: dict, report: Path = REPORT) -> tuple[dict | None, str | None]:
    for name, (r, mod) in v3.get("view_jsonl", {}).items():
        if r != root or mod != model:
            continue
        f = report / "vc" / f"{name}.jsonl"
        d = _jsonl_index(str(f), ("unit",)).get((unit,))
        if d is not None:
            return d, str(f)
    return None, None


def evaluate(model: str, unit: str, family: str, root: str = "", report: Path = REPORT,
             extra_score_dirs: tuple[Path, ...] = (), require_view: bool = False,
             require_edit: bool = False, motion: str = "v8",
             motion_dirs: tuple[Path, ...] = (), motion_rescue: bool = True,
             motion_vlm_dirs: tuple[Path, ...] = (), rule: str | None = None, ghost: bool = False,
             temporal: bool = False, ghost_files: tuple[Path, ...] | None = None,
             temporal_dirs: tuple[Path, ...] | None = None, exposure_vis: bool = False,
             exposure_files: tuple[Path, ...] | None = None, ghost_scope: str | None = None,
             ghost_source_dirs: tuple[Path, ...] | None = None, leak_dir: Path | None = None) -> GateResult:
    """require_view: a unit without a view check is ``unscored`` instead of passing on the other checks
    (dataset release; the bench pilot figures skip it, as htmlfig.verdict does).
    require_edit: v7 = v6 + ``p_edit`` for the non-object families and the ``luma`` floor; a missing key is
    ``unscored``.
    motion: "v8" swaps the pck check for the symmetric motion check (DEFAULT_V8) where its keys are present;
    "v7" keeps the GT pck check. A unit scored with ``--skip-tracker`` that needs the pck fallback is ``unscored``.
    motion_rescue (v8 only): DEFAULT_V8_RESCUE outside the applicability boundary; ``sources["motion_rescue"]``
    records the path taken.
    rule: a named rule of RULES ("v8r", "v9") overriding motion / motion_rescue / ghost / temporal.
    ghost / temporal: the v9 checks (DEFAULT_V9), applied after the v8r decision; ghost_files / temporal_dirs
    override the default ghost_vlm jsonl files / metrics_v9 output dirs; ghost_scope ("hidden_arm" default, "all")
    and ghost_source_dirs (<dir>/<source id>/gt.npz) select the units the ghost check applies to.
    exposure_vis (require_edit only): the v9 robot-visibility rule instead of the absolute luma floor;
    exposure_files overrides the default exposure jsonl files.
    rule="v10": v9 without the rescue + DEFAULT_V10 ghost on every source and material background bar; "v10k" also
    the keep LPIPS. rule="v11": v10 + DEFAULT_V11 leak check (leak_dir overrides the leak_*.jsonl directory)."""
    v10 = keep = leak = False
    if rule is not None:
        rk = {"motion": "v8", "motion_rescue": True, "ghost": False, "temporal": False, "exposure_vis": False,
              "v10": False, "keep": False, "leak": False, **RULES[rule]}
        motion, motion_rescue, ghost, temporal = rk["motion"], rk["motion_rescue"], rk["ghost"], rk["temporal"]
        exposure_vis, v10, keep, leak = rk["exposure_vis"], rk["v10"], rk["keep"], rk["leak"]
    v3, v4 = _rules(str(report))
    th = {k: dict(c) for k, c in v3["keys"].items()}
    vr = v3["view"]
    th["view"] = {k: vr[k] for k in ("theta", "min_match_frac", "struct_theta", "struct_min_cc") if k in vr}
    oe = v4.get("object_edit", DEFAULT_V4["object_edit"])
    parts = set(family.split("+")) if family else set()  # compositional edits: "scene+lighting"
    is_object = bool(parts & set(oe.get("families", ["object"])))
    if is_object:
        th[oe["key"]] = {"theta": oe["theta"], "hib": True}
    ae, ex = DEFAULT_V7["appearance_edit"], DEFAULT_V7["exposure"]
    is_app = require_edit and bool(parts & set(ae["families"]))
    if is_app:
        th[ae["key"]] = {"theta": ae["theta"], "hib": True}
    if require_edit:
        th[ex["key"]] = {"theta": ex["min"], "hib": True}
    res = GateResult(status="unscored", passed=None, thresholds=th,
                     version=GATE_VERSION_EDIT if require_edit else GATE_VERSION)

    rec: dict = {}
    sf = score_file(model, unit, root, extra_score_dirs)
    if sf is not None:
        rec = json.loads(sf.read_text())
        res.metrics = rec.get("metrics", {})
        res.sources["score_file"] = str(sf)
    for k in v3["keys"]:
        res.scores[k] = res.metrics.get(k)

    # scripts/dataset_verify.py merges view / object-edit keys into the score file; the bench pilot kept them
    # in registry jsonl files
    if "match_frac" in res.metrics:
        vd = {k: res.metrics.get(k) for k in ("view_err", "match_frac", "struct_err", "struct_cc")}
    else:
        vd, vf = view_record(model, unit, root, v3, report)
        if vd is not None:
            res.sources["view_jsonl"] = vf
    if vd is not None:
        for k in ("view_err", "match_frac", "struct_err", "struct_cc"):
            res.scores[k] = vd.get(k)

    if is_object:
        if oe["key"] in res.metrics:
            res.scores[oe["key"]] = res.metrics[oe["key"]]
        else:
            jl = BENCH_OUT / oe.get("jsonl", DEFAULT_V4["object_edit"]["jsonl"])
            d = _jsonl_index(str(jl), ("root", "model", "unit")).get((root, model, unit))
            res.scores[oe["key"]] = d.get(oe["key"]) if d else None
            if d:
                res.sources["object_edit_jsonl"] = str(jl)

    mo = DEFAULT_V8["motion"]
    use_motion = False
    md = None
    if motion == "v8":
        res.version = GATE_VERSION_RESCUE if motion_rescue else GATE_VERSION_MOTION
        mv, cov = res.metrics.get(mo["key"]), res.metrics.get(mo["cov_key"])
        if mo["key"] in res.metrics:
            md = res.metrics
        else:
            mf = next((p for p in (Path(d) / model / f"{unit}.json" for d in motion_dirs) if p.exists()), None)
            if mf is not None:
                md = json.loads(mf.read_text())
                mv, cov = md.get(mo["key"]), md.get(mo["cov_key"])
                res.sources["motion_file"] = str(mf)
        use_motion = _finite(mv) and _finite(cov) and cov >= mo["min_cov"]
        res.sources["motion"] = "v8" if use_motion else "v7_pck_fallback"
        if use_motion:
            res.scores[mo["key"]] = mv
            res.thresholds[mo["key"]] = {"theta": mo["theta"], "hib": mo["hib"]}
            res.thresholds.pop(mo["replaces"], None)
            if (mv < mo["theta"]) if mo["hib"] else (mv > mo["theta"]):
                res.failed.append(mo["key"])
    pc = v4.get("pck_ceiling")
    for k, c in v3["keys"].items():
        if use_motion and k == mo["replaces"]:
            continue
        v = res.metrics.get(k)
        theta = c["theta"]
        if pc and k == pc["key"]:
            theta = pck_theta(rec, k, theta, pc)
            if theta != c["theta"]:
                res.thresholds[k] = {**c, "theta": theta, "rule": "pck_ceiling"}
        if not _finite(v) or theta is None:
            res.skipped.append(k)
        elif (v < theta) if c["hib"] else (v > theta):
            res.failed.append(k)
    if vd is None:
        res.skipped.append("view")
    elif _finite(vd.get("match_frac")) and vd["match_frac"] >= vr["min_match_frac"] and _finite(vd.get("view_err")):
        if vd["view_err"] > vr["theta"]:
            res.failed.append("view_err")
    elif not (_finite(vd.get("struct_err")) and vd["struct_err"] <= vr["struct_theta"]
              and (vd.get("struct_cc") or 0) >= vr["struct_min_cc"]):
        res.failed.append("struct_err")
    if is_object:
        v = res.scores.get(oe["key"])
        if not _finite(v):
            res.skipped.append(oe["key"])
        elif v < oe["theta"]:
            res.failed.append(oe["key"])
    edit_missing = []
    for on, k, theta in ((is_app, ae["key"], ae["theta"]), (require_edit, ex["key"], ex["min"])):
        if not on:
            continue
        v = res.scores[k] = res.metrics.get(k)
        if not _finite(v):
            res.skipped.append(k)
            edit_missing.append(k)
        elif v < theta and k == ex["key"] and exposure_vis:
            vis = _exposure_vis(res, model, unit, v, exposure_files)
            if vis is None:
                res.skipped.append(k)
                edit_missing.append("pending_exposure")
            elif not vis:
                res.failed.append(k)
        elif v < theta:
            res.failed.append(k)
    # The gate is a conjunction, so any failed check rejects. Acceptance needs the preservation score
    # file (htmlfig.verdict returns None without it) and, for object edits, the VLM edit score.
    timings = ((rec.get("extra") or {}).get("w1") or {}).get("timings") or {}
    errors = timings.get("errors") or {}
    res.sources["scorer_errors"] = sorted(k for k in errors if k in GATE_COMPONENTS)
    # --skip-tracker scores leave pck unset on purpose; without the v8 keys the unit still needs the v7 tracker pass
    pck_pending = bool(timings.get("tracker_skipped")) and not use_motion and mo["replaces"] in res.skipped
    if pck_pending:
        res.sources["motion"] = "pending_v7_tracker"
    vlm_pending = (motion == "v8" and motion_rescue
                   and _rescue(res, model, unit, family, md, mo["key"] if use_motion else mo["replaces"],
                               motion_vlm_dirs))
    v9_pending = _v9(res, model, unit, ghost, temporal, ghost_files, temporal_dirs, ghost_scope, ghost_source_dirs,
                     family=family if v10 else None, keep=keep)
    if leak:
        v9_pending = _leak(res, model, unit, leak_dir) or v9_pending
    if v10:
        res.version = GATE_VERSION_V11 if leak else GATE_VERSION_V10K if keep else GATE_VERSION_V10
    elif exposure_vis and require_edit and not (ghost and temporal):
        res.version += "+exposure"
    if res.failed:
        res.passed, res.status = False, "rejected"
    elif (sf is None or (is_object and oe["key"] in res.skipped) or (require_view and vd is None)
          or res.sources["scorer_errors"] or edit_missing or pck_pending or vlm_pending or v9_pending):
        res.passed, res.status = None, "unscored"
    else:
        res.passed, res.status = True, "accepted"
    return res


@lru_cache(maxsize=None)
def _ghost_index(files: tuple[str, ...], key: str) -> dict:
    """{(run, unit): (p, file)} over ghost_vlm jsonl files; later files / lines win, error records are dropped."""
    out = {}
    for f in files:
        p = Path(f)
        if not p.exists():
            continue
        with open(p) as fh:
            for line in fh:
                if not line.startswith("{"):
                    continue
                d = json.loads(line)
                if "error" not in d and _finite(d.get(key)):
                    out[(d.get("run", ""), d["unit"])] = (d[key], f)
    return out


@lru_cache(maxsize=None)
def _leak_index(d: str, key: str) -> dict:
    """{(run, unit): p} over <d>/leak_*.jsonl ({"key": "<run>|<unit>"}); later files / lines win, errors dropped."""
    out = {}
    for p in sorted(Path(d).glob("leak_*.jsonl")):
        with open(p) as fh:
            for line in fh:
                if line.startswith("{"):
                    r = json.loads(line)
                    if "error" not in r and _finite(r.get(key)):
                        out[tuple(r["key"].split("|", 1))] = r[key]
    return out


def _leak(res: GateResult, model: str, unit: str, leak_dir: Path | None) -> bool:
    """DEFAULT_V11 leak check in place; True when p_leak is missing (``sources["leak"]`` = pending_leak)."""
    lc = DEFAULT_V11["leak"]
    k = lc["key"]
    res.thresholds[k] = {"theta": lc["theta"], "hib": False, "rule": "reject_if_ge"}
    p = res.metrics.get(k)
    if not _finite(p):
        p = _leak_index(str(leak_dir if leak_dir is not None else lc["dir"]), k).get((model, unit))
    res.scores[k] = p
    if not _finite(p):
        res.skipped.append(k)
        res.sources["leak"] = "pending_leak"
        return True
    res.sources["leak"] = "scored"
    if p >= lc["theta"]:
        res.failed.append(k)
    return False


@lru_cache(maxsize=None)
def _exposure_index(files: tuple[str, ...], key: str) -> dict:
    """{(run, unit): (value, file)} over exposure jsonl files (outputs/tmp/gatev9/exposure.py feats); later win."""
    out = {}
    for f in files:
        p = Path(f)
        if p.exists():
            for line in p.read_text().splitlines():
                if line.startswith("{"):
                    d = json.loads(line)
                    if _finite(d.get(key)):
                        out[(d.get("run", ""), d["unit"])] = (d[key], f)
    return out


def _exposure_vis(res: GateResult, model: str, unit: str, luma: float,
                  files: tuple[Path, ...] | None) -> bool | None:
    """DEFAULT_V9 exposure for a render below the luma floor: True = robot visible (passes), False = rejected,
    None = no visibility record (``sources["exposure"]``)."""
    ec = DEFAULT_V9["exposure"]
    k = ec["vis_key"]
    res.thresholds[k] = {"theta": ec["vis_min"], "hib": True, "rule": "luma_below_floor_only",
                         "luma_min": ec["luma_min"]}
    v = res.metrics.get(k)
    if not _finite(v):
        v, f = _exposure_index(tuple(map(str, files if files is not None else ec["jsonl"])), k).get((model, unit),
                                                                                                    (None, None))
        if f:
            res.sources["exposure_jsonl"] = f
    res.scores[k] = v
    if luma < ec["luma_min"]:
        res.sources["exposure"] = "too_dark"
        return False
    if not _finite(v):
        res.sources["exposure"] = "pending_exposure"
        return None
    res.sources["exposure"] = "visible" if v >= ec["vis_min"] else "robot_not_visible"
    return v >= ec["vis_min"]


@lru_cache(maxsize=None)
def _hidden_side(source_id: str, dirs: tuple[str, ...]) -> str | None:
    """Hidden arm side of a source ("" when both / no arm pair is in view), None without a gt.npz."""
    from manyworlds.bench.models.base import hidden_arm
    gt = next((p for p in (Path(d) / source_id / "gt.npz" for d in dirs) if p.exists()), None)
    if gt is None:
        return None
    h = hidden_arm(str(gt))
    return h[1] if h else ""


def _v9(res: GateResult, model: str, unit: str, ghost: bool, temporal: bool,
        ghost_files: tuple[Path, ...] | None, temporal_dirs: tuple[Path, ...] | None,
        ghost_scope: str | None = None, ghost_source_dirs: tuple[Path, ...] | None = None,
        family: str | None = None, keep: bool = False) -> bool:
    """Apply the DEFAULT_V9 checks in place; True when a v9 key is still missing (``sources["v9"]``).
    family (rules v10 / v10k only): also apply DEFAULT_V10 — the ghost check on every source and the per-family
    background bar; keep (v10k): the keep check."""
    if not (ghost or temporal):
        return False
    v10 = family is not None
    res.version = GATE_VERSION_V9 if ghost and temporal else res.version + ("+ghost" if ghost else "+temporal")
    pending = []
    gc = DEFAULT_V9["ghost"]
    g_theta, g_rule = gc["theta"], "reject_if_ge"
    if ghost and (ghost_scope or gc["scope"]) == "hidden_arm":
        dirs = tuple(map(str, ghost_source_dirs if ghost_source_dirs is not None else gc["source_dirs"]))
        side = _hidden_side(unit.split("__")[0], dirs)
        res.sources["ghost_scope"] = "no_gt" if side is None else (f"hidden_{side}" if side else "both_or_single")
        if v10 and not side:
            g_theta, g_rule = DEFAULT_V10["ghost_all"]["theta"], "reject_if_ge_v10_all_sources"
        else:
            ghost = bool(side)
    if ghost:
        k = gc["key"]
        res.thresholds[k] = {"theta": g_theta, "hib": False, "rule": g_rule}
        if _finite(res.metrics.get(k)):
            p = res.metrics[k]
        else:
            files = tuple(map(str, ghost_files if ghost_files is not None else gc["jsonl"]))
            p, f = _ghost_index(files, k).get((model, unit), (None, None))
            if f:
                res.sources["ghost_jsonl"] = f
        res.scores[k] = p
        if not _finite(p):
            res.skipped.append(k)
            pending.append("pending_ghost")
        elif p >= g_theta:
            res.failed.append(k)
    if temporal:
        tc = DEFAULT_V9["temporal"]
        keys = dict(tc["keys"])
        if v10:
            bf, kc = DEFAULT_V10["bg_family"], DEFAULT_V10["keep"]
            keys[bf["key"]] = min([keys[bf["key"]]] + [bf["families"][f] for f in family.split("+")
                                                         if f in bf["families"]])
            if keep:
                keys[kc["key"]] = kc["theta"]
        tm = res.metrics if all(k in res.metrics for k in tc["keys"]) else None
        if tm is None:
            dirs = temporal_dirs if temporal_dirs is not None else tuple(map(Path, tc["dirs"]))
            tf = next((p for p in (Path(d) / model / unit / "gen.json" for d in dirs) if p.exists()), None)
            if tf is not None:
                tm = json.loads(tf.read_text()).get("metrics") or {}
                res.sources["temporal_file"] = str(tf)
        for k, theta in keys.items():
            res.thresholds[k] = {"theta": theta, "hib": False}
            v = res.scores[k] = (tm or {}).get(k)
            if not _finite(v):
                res.skipped.append(k)
            elif v > theta:
                res.failed.append(k)
        if tm is None:
            pending.append("pending_temporal")
    res.sources["v9"] = ",".join(pending) or "scored"
    return bool(pending)


def _rescue(res: GateResult, model: str, unit: str, family: str, md: dict | None, mkey: str,
            vlm_dirs: tuple[Path, ...]) -> bool:
    """Apply DEFAULT_V8_RESCUE in place. Only a reject by the motion check alone (``mkey``: the v8 key, or pck_0.05
    when the unit fell back to it) outside the boundary can change; True when that unit still needs its VLM score.
    Units without v8 motion keys keep the v8 decision (the boundary needs the tracked keypoint count)."""
    from manyworlds.bench.metrics.motion_check import applicability

    rs = DEFAULT_V8_RESCUE
    if md is None:
        res.sources["motion_rescue"] = "no_motion_keys"
        return False
    inside, why = applicability(unit, family, md.get("n_tracks"), md.get(DEFAULT_V8["motion"]["cov_key"]))
    res.sources["motion_boundary"] = why
    if mkey not in res.failed:
        res.sources["motion_rescue"] = "motion_pass"
    elif inside:
        res.sources["motion_rescue"] = "inside_boundary"
    elif res.failed != [mkey]:
        res.sources["motion_rescue"] = "other_check_failed"
    else:
        vf = next((p for p in (Path(d) / model / f"{unit}.json" for d in vlm_dirs) if p.exists()), None)
        p = json.loads(vf.read_text()).get(rs["key"]) if vf is not None else None
        if not _finite(p):
            res.failed.remove(mkey)
            res.sources["motion_rescue"] = "pending_motion_vlm"
            res.skipped.append(rs["key"])
            return True
        res.sources["motion_vlm_file"] = str(vf)
        res.scores[rs["key"]] = p
        res.thresholds[rs["key"]] = {"theta": rs["theta"], "hib": rs["hib"], "rule": "rescue_outside_boundary"}
        if p > rs["theta"]:
            res.failed.remove(mkey)
            res.sources["motion_rescue"] = "rescued"
        else:
            res.sources["motion_rescue"] = "vlm_confirms_reject"
    return False
