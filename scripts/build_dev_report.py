#!/usr/bin/env python
"""Regenerate the figures and tables of the internal development log
(assets/devlog/devlog.tex) from the experiment records under _validation_exps/.

Everything is derived from files on disk (scores, results.json, montages), so
re-running this script and recompiling the paper refreshes the report.
Writes assets/devlog/fig/dev/*.jpg|pdf and assets/devlog/fig/dev/autogen.tex.

  python scripts/build_dev_report.py
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
X = REPO / "_validation_exps"
OUT = REPO / "assets/devlog/fig/dev"
FAMILIES = ["scene_background", "lighting", "material_texture", "clutter_distractors", "robot_appearance"]
FAM_TEX = {"scene_background": "scene", "lighting": "lighting", "material_texture": "material",
           "clutter_distractors": "clutter", "robot_appearance": "robot paint"}
TASKS = ["PnPCounterToSink", "PnPCounterToCab", "OpenSingleDoor"]


def jpg(src: Path, name: str, max_w: int = 1700) -> str:
    im = Image.open(src).convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.Resampling.LANCZOS)
    im.save(OUT / name, quality=85)
    return f"fig/dev/{name}"


def fmt(x, nd=2):
    return "--" if x is None else f"{x:.{nd}f}"


def ci(v):
    return "--" if not v or v[0] is None else f"[{v[0]:.2f}, {v[1]:.2f}]"


def tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%")


def read_csv(p: Path) -> list[dict]:
    return list(csv.DictReader(open(p))) if p.exists() else []


def fnum(r, k):
    v = r.get(k, "")
    return None if v in ("", None) else float(v)


def frames(path: Path, n_pick: int = 4) -> list[np.ndarray]:
    r = imageio.get_reader(str(path))
    f = [x for x in r]
    r.close()
    idx = [round(q * (len(f) - 1)) for q in np.linspace(0, 1, n_pick)]
    return [f[i] for i in idx]


def grid(rows: list[tuple[str, Path]], out_name: str, size: int = 200, n: int = 4) -> str:
    lab = 250
    can = Image.new("RGB", (lab + size * n, size * len(rows)), "white")
    d = ImageDraw.Draw(can)
    font = ImageFont.load_default(size=20)
    for r, (label, p) in enumerate(rows):
        for c, fr in enumerate(frames(p, n)):
            can.paste(Image.fromarray(fr).resize((size, size)), (lab + c * size, r * size))
        d.text((6, r * size + size // 2 - 10), label, fill="black", font=font)
    can.save(OUT / out_name, quality=85)
    return f"fig/dev/{out_name}"


def savefig(fig, name: str) -> str:
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)
    return f"fig/dev/{name}"


# ---------------------------------------------------------------- figures
def figures() -> dict[str, str]:
    f: dict[str, str] = {}
    S = X / "20260924-robocasa-sources/media/alignment"
    f["align"] = jpg(S / "robocasa_OpenSingleDoor_demo_0.png", "align_opensingledoor.jpg")
    f["hires_src"] = jpg(X / "20260925-hires-input-ablation/lo_vs_hi.png", "hires_sources.jpg")
    C = X / "20260924-scene-paired-canary/media/montages"
    f["canary7"] = jpg(C / "scene_lab_seed7.png", "canary_scene_lab_s7.jpg")
    f["canary42"] = jpg(C / "scene_lab_seed42.png", "canary_scene_lab_s42.jpg")
    M = X / "20260924-core-intrinsic/media/montages"
    for p in sorted(M.glob("*.png")):
        # e.g. h3__robocasa_PnPCounterToSink_demo_5__robot_red__seed7.png -> core_h3_robot_red.jpg
        backbone, _, target, _ = p.stem.split("__")
        f[f"core_{backbone}_{target}"] = jpg(p, f"core_{backbone}_{target}.jpg")
    K = X / "20260924-kling-canary"
    f["kling_kf"] = jpg(K / "kling_keyframe_pair.png", "kling_keyframe_pair.jpg")
    f["kling_omni"] = jpg(K / "kling_omni_canary.png", "kling_omni_canary.jpg")
    # E3b montage: source / AnchorDream / H3 direct / H3 visual_action
    A = X / "20260924-anchordream-intrinsic/runs"
    case = sorted((A / "anchordream").iterdir())[0].name
    job = json.loads((A / "anchordream" / case / "anchordream/seed_000000/job.json").read_text())
    f["e3b"] = grid([("source (MimicGen obs)", Path(job["source_video"])),
                     ("Visual Action (FK)", Path(job["visual_action"])),
                     ("AnchorDream (released)", A / "anchordream" / case / "anchordream/seed_000000/generated.mp4"),
                     ("H3 direct", A / "h3" / case / "direct/seed_000007/generated.mp4"),
                     ("H3 visual_action", A / "h3" / case / "visual_action/seed_000007/generated.mp4")], "e3b_montage.jpg")
    MV = X / "20260925-camera-multiview-canary"
    for p in sorted(MV.glob("montage_*.png")):
        f["mv_" + ("wrist" if "eye_in_hand" in p.name else "right")] = jpg(p, p.stem + ".jpg")
    D = X / "20260924-policy-usefulness"
    f["pol_256"] = jpg(D / "diagnostics/h3_256px_policy_generation.png", "policy_256px_example.jpg")
    f["pol_res"] = jpg(D / "diagnostics/h3_resolution_length_compare.png", "policy_resolution_compare.jpg")
    # one accepted 480 px policy generation per task
    rows = []
    for task in TASKS:
        for sp in sorted((D / "generation_runs_480/h3").glob(f"robocasa_mg_{task}_demo_*/direct/seed_000007/scores.json")):
            s = json.loads(sp.read_text())
            if s.get("accepted"):
                job = json.loads((sp.parent / "job.json").read_text())
                rows += [(f"{task} source", Path(job["source_video"])), (f"generated ({s['target_id']})", sp.parent / "generated.mp4")]
                break
    if rows:
        f["pol_480"] = grid(rows, "policy_480_accepted.jpg", size=170, n=5)
    O = X / "20260925-object-reference-planner/montages"
    for name in ("O1G2_compatible_cake_preserve", "O2u_incompatible_pot_untrusted", "G1_narrow_bottle_contact_adapt"):
        if (O / f"{name}.jpg").exists():
            f["obj_" + name.split("_")[0]] = jpg(O / f"{name}.jpg", f"obj_{name}.jpg")
    T = X / "20260925-trajectory-derived-canary/media/montage_dx_p4_light_golden_seed7.png"
    if T.exists():
        f["traj"] = jpg(T, "traj_dx_p4.jpg")
    return f


def plots(policy: dict | None) -> dict[str, str]:
    f = {}
    E = X / "20260924-core-intrinsic"
    e1 = read_csv(E / "e1_capability.csv")
    fig, ax = plt.subplots(figsize=(7, 2.8))
    w = 0.38
    for k, route in enumerate(("direct", "visual_action")):
        vals = [next((fnum(r, "accepted_rate") for r in e1 if r["backbone"] == "h3" and r["family"] == fam and r["route"] == route), 0) for fam in FAMILIES]
        ax.bar(np.arange(5) + (k - 0.5) * w, vals, w, label=f"H3 {route}")
    ax.set_xticks(range(5), [FAM_TEX[x] for x in FAMILIES])
    ax.set_ylabel("accepted rate")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    f["e1_bar"] = savefig(fig, "e1_accept_by_family.pdf")

    sw = read_csv(E / "threshold_sweep.csv")
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    for bb in ("h3", "kling"):
        for route, ls in (("direct", "-"), ("visual_action", "--")):
            pts = sorted((fnum(r, "geometry_min"), fnum(r, "accepted_rate")) for r in sw if r["backbone"] == bb and r["route"] == route)
            if pts:
                ax.plot(*zip(*pts), ls, marker="o", label=f"{bb} {route}")
    ax.axvline(0.578, color="gray", lw=0.8)
    ax.set_xlabel("task-geometry threshold (depth-ring corr.)")
    ax.set_ylabel("accepted rate")
    ax.legend(frameon=False, fontsize=7)
    f["sweep"] = savefig(fig, "threshold_sweep.pdf")

    hr = json.loads((X / "20260925-hires-input-ablation/analysis/hires_vs_lowres.json").read_text())
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for k, res in enumerate(("lowres", "hires")):
        vals = [hr["routes"][r][res]["accepted_rate"] for r in ("direct", "visual_action")]
        ax.bar(np.arange(2) + (k - 0.5) * 0.38, vals, 0.38, label="128 px upsampled" if res == "lowres" else "native 480 px")
    ax.set_xticks(range(2), ["direct", "visual_action"])
    ax.set_ylabel("accepted rate")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7)
    f["hires_bar"] = savefig(fig, "hires_accept.pdf")

    if policy:
        conds = ["source_only", "ours", "anchordream", "mimicgen_oracle"]
        fig, ax = plt.subplots(figsize=(7, 2.8))
        w = 0.2
        for k, c in enumerate(conds):
            vals, lo, hi = [], [], []
            for t in TASKS:
                pt = policy[c]["per_task"][t]
                s = pt["success"] or 0.0
                vals.append(s)
                cc = pt["ci95"] or [s, s]
                lo.append(s - cc[0])
                hi.append(cc[1] - s)
            ax.bar(np.arange(3) + (k - 1.5) * w, vals, w, yerr=[lo, hi], capsize=2, label=c)
        ax.set_xticks(range(3), TASKS)
        ax.set_ylabel("rollout success")
        ax.legend(frameon=False, fontsize=7, ncol=4)
        f["policy_bar"] = savefig(fig, "policy_success.pdf")
    return f


# ---------------------------------------------------------------- tables
def tables(policy: dict | None, policy_final: bool) -> str:
    E = X / "20260924-core-intrinsic"
    L = []
    e1 = read_csv(E / "e1_capability.csv")
    L += [r"\newcommand{\devTabEone}{%", r"\begin{tabular}{llcccc}\toprule",
          r"backbone & family & route & action cons. & task geom. & accepted \\ \midrule"]
    for r in e1:
        L.append(f"{r['backbone']} & {FAM_TEX[r['family']]} & {tex_escape(r['route'])} & {fmt(fnum(r,'action_consistency'))} & "
                 f"{fmt(fnum(r,'task_geometry'))} & {fmt(fnum(r,'accepted_rate'))} \\\\")
    L += [r"\bottomrule\end{tabular}}", ""]
    e2 = read_csv(E / "e2_conditioning.csv")
    L += [r"\newcommand{\devTabEtwo}{%", r"\begin{tabular}{llrccc}\toprule",
          r"backbone & family & pairs & $\Delta$ accepted [95\% CI] & $\Delta$ action cons. & $\Delta$ task geom. \\ \midrule"]
    for r in e2:
        L.append(f"{r['backbone']} & {FAM_TEX.get(r['family'], r['family'])} & {r['n_pairs']} & "
                 f"{fmt(fnum(r,'delta_accepted_rate'))} {ci([fnum(r,'delta_accepted_rate_ci_lo'), fnum(r,'delta_accepted_rate_ci_hi')])} & "
                 f"{fmt(fnum(r,'delta_action_consistency'))} & {fmt(fnum(r,'delta_task_geometry'))} \\\\")
    L += [r"\bottomrule\end{tabular}}", ""]
    ad = read_csv(E / "anchordream_generation_comparison.csv")
    L += [r"\newcommand{\devTabAD}{%", r"\begin{tabular}{lrcccc}\toprule",
          r"route & n & action cons. & task geom. & target fid. & accepted \\ \midrule"]
    for r in ad:
        L.append(f"{tex_escape(r['route'])} & {int(float(r['n']))} & {fmt(fnum(r,'action_consistency'))} & {fmt(fnum(r,'task_geometry'))} & "
                 f"{fmt(fnum(r,'target_fidelity'))} & {fmt(fnum(r,'accepted_rate'))} \\\\")
    L += [r"\bottomrule\end{tabular}}", ""]
    hr = json.loads((X / "20260925-hires-input-ablation/analysis/hires_vs_lowres.json").read_text())
    L += [r"\newcommand{\devTabHires}{%", r"\begin{tabular}{lrccc}\toprule",
          r"route & pairs & accepted (128$\to$480) & $\Delta$ accepted [95\% CI] & $\Delta$ action cons. \\ \midrule"]
    for route, rep in hr["routes"].items():
        L.append(f"{tex_escape(route)} & {rep['n_pairs']} & {fmt(rep['lowres']['accepted_rate'])}$\\to${fmt(rep['hires']['accepted_rate'])} & "
                 f"{fmt(rep['delta_hires_minus_lowres/accepted'])} {ci(rep['delta_hires_minus_lowres/accepted_ci95'])} & "
                 f"{fmt(rep['delta_hires_minus_lowres/action_consistency'])} \\\\")
    L += [r"\bottomrule\end{tabular}}", ""]
    mv = json.loads((X / "20260925-camera-multiview-canary/results.json").read_text())
    L += [r"\newcommand{\devTabMV}{%", r"\begin{tabular}{llcccccc}\toprule",
          r"camera & condition & IoU target & IoU anchor & copies anchor & scene & object & sync \\ \midrule"]
    for k, v in mv.items():
        if "/" not in k:
            continue
        cam, cond = k.split("/")
        L.append(f"{tex_escape(cam.replace('robot0_', ''))} & {tex_escape(cond)} & {fmt(v['iou_target_cam'])} & {fmt(v['iou_anchor_cam'])} & "
                 f"{v['follows_anchor_camera']}/{v['n']} & {fmt(v['scene_consistency'],1)} & {fmt(v['object_consistency'],1)} & {fmt(v['temporal_sync'],1)} \\\\")
    L += [r"\bottomrule\end{tabular}}", ""]
    ob = json.loads((X / "20260925-object-reference-planner/results.json").read_text())
    L += [r"\newcommand{\devTabObj}{%", r"\begin{tabular}{lcrccc}\toprule",
          r"condition & pre-gen. reject & runs & robot IoU & accepted v3 & accepted excl. depth \\ \midrule"]
    for name, c in ob["part_a_c_conditions"].items():
        s = c.get("summary") or {}
        L.append(f"{tex_escape(name)} & {'yes' if c.get('rejected_pre_generation') else 'no'} & {s.get('n_runs', 0)} & "
                 f"{fmt(s.get('robot_mask_iou_mean'))} & {s.get('accepted_v3', '--')} & {s.get('accepted_excl_depth_geometry', '--')} \\\\")
    L += [r"\bottomrule\end{tabular}}", ""]
    g = json.loads((X / "20260925-trajectory-derived-canary/gates.json").read_text())
    L += [r"\newcommand{\devTabTraj}{%", r"\begin{tabular}{lcp{0.5\linewidth}lc}\toprule",
          r"transform & gates & rejected by & IK max res. (m) & sim success \\ \midrule"]
    for name, v in g.items():
        sim = v.get("sim") or {}
        L.append(f"{tex_escape(name)} & {'pass' if v['accepted'] else 'reject'} & {tex_escape(', '.join(v.get('rejected_by') or [])) or '--'} & "
                 f"{v['ik_max_pos_residual_m']:.1e} & {'yes' if sim.get('success_final') else ('no' if sim else '--')} \\\\")
    L += [r"\bottomrule\end{tabular}}", ""]
    L += [r"\newcommand{\devTabPolicy}{%", r"\begin{tabular}{lcccc}\toprule",
          r"condition & " + " & ".join(TASKS) + r" & mean \\ \midrule"]
    if policy:
        for cnd, s in policy.items():
            cells = []
            for t in TASKS:
                pt = s["per_task"][t]
                k = round((pt["success"] or 0) * pt["episodes"]) if pt["episodes"] else 0
                cells.append("--" if not pt["episodes"] else f"{k}/{pt['episodes']} {ci(pt['ci95'])}")
            L.append(f"{tex_escape(cnd)} & " + " & ".join(cells) + f" & {fmt(s['mean_success'])} \\\\")
    L += [r"\bottomrule\end{tabular}}", ""]
    L.append(r"\newcommand{\devPolicyStatus}{" + ("final" if policy_final else r"\textbf{interim} (some rollouts still running)") + "}")
    L.append(r"\newcommand{\devUpdated}{" + dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC") + "}")
    return "\n".join(L) + "\n"


def policy_results() -> tuple[dict | None, bool]:
    P = X / "20260924-policy-usefulness"
    final = (P / "stage2_markers/collected").exists() and (P / "results.json").exists()
    if final:
        return json.loads((P / "results.json").read_text()), True
    tmp = REPO / "outputs/dev_report_policy_interim"
    tmp.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(REPO / "scripts/policy_pilot.py"), "collect", "--eval-root",
                    str(REPO / "outputs/policy_eval_pilot"), "--out-dir", str(tmp)], check=True, capture_output=True)
    return json.loads((tmp / "results.json").read_text()), False


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    policy, final = policy_results()
    figs = {**figures(), **plots(policy)}
    (OUT / "autogen.tex").write_text(tables(policy, final))
    (OUT / "figures.json").write_text(json.dumps(figs, indent=2) + "\n")
    print(json.dumps({"figures": len(figs), "policy_final": final}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
