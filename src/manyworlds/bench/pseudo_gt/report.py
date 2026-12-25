"""Coverage / quality summary per domain, and ``apply``: point source.json at the merged pseudo GT.

``apply`` keeps a byte-identical backup ``outputs/bench/pseudo_gt/<id>/source.orig.json`` (written once)
and changes only ``gt_path`` plus ``extra.{gt_path_original, gt_pending, pseudo_gt}``; re-running is
idempotent. Undo = copy the backup back.
"""

from __future__ import annotations

import collections
import json
import shutil

import numpy as np

from .common import OUT, alias_keypoint_names, load_source, out_dir, source_dir, write_json
from .stage_build import is_wrist


def alias_gt(path) -> bool:
    """Rename calibrated keypoints in a merged gt.npz to the W1 convention (idempotent; keeps originals)."""
    z = np.load(path, allow_pickle=True)
    if "keypoint_names" not in z.files or "keypoint_names_orig" in z.files:
        return False
    a = alias_keypoint_names(z["keypoint_names"])
    if a is None:
        return False
    d = {k: z[k] for k in z.files}
    d["keypoint_names_orig"], d["keypoint_names"] = d["keypoint_names"], a
    np.savez_compressed(path, **d)
    return True


def group_column_mismatch(path) -> str | None:
    """W1 pairs keypoint groups with ``gripper_closed`` columns by position; flag sources where the counts differ
    (e.g. one visible gripper of a two-arm robot), since the pairing is then arbitrary."""
    from ..metrics.preservation import keypoint_groups

    z = np.load(path, allow_pickle=True)
    if "keypoint_names" not in z.files or "gripper_closed" not in z.files:
        return None
    n_g = len(keypoint_groups([str(n) for n in z["keypoint_names"]]))
    gc = z["gripper_closed"]
    n_c = gc.shape[-1] if gc.ndim > 1 else 1
    if n_g and n_g != n_c:
        return f"keypoint_groups ({n_g}) != gripper_closed columns ({n_c}): positional pairing unreliable"
    return None


def _info(sid: str) -> dict | None:
    p = out_dir(sid) / "pseudo_gt.json"
    return json.loads(p.read_text()) if p.exists() else None


def summarize(ids: list[str]) -> dict:
    per = collections.defaultdict(lambda: collections.Counter())
    reasons = collections.defaultdict(collections.Counter)
    for sid in ids:
        info = _info(sid)
        dom = load_source(sid)["domain"]
        c = per[dom]
        c["n"] += 1
        if info is None:
            err = (out_dir(sid) / "build_error.json").exists() or (out_dir(sid) / "locate_error.json").exists()
            c["error" if err else "not_built"] += 1
            continue
        c[info["quality"]] += 1
        acc = info["accepted_keys"]
        for k in ("robot_mask", "keypoints", "object_mask", "contact", "object_at_rest"):
            c[f"has_{k}"] += k in acc
        if info["robot"]["ok"]:
            c["robot_text_only"] += info.get("robot_seg_mode") == "text_only"
        for w in info["robot"]["why"]:
            reasons[dom]["robot: " + w.split(" ")[0]] += 1
        for w in info.get("object", {}).get("why", []):
            reasons[dom]["object: " + w.split(" ")[0]] += 1
        for w in info["keypoints"].get("why", []):
            if "calibrated" not in w and "not attempted" not in w:
                reasons[dom]["kp: " + w[:30]] += 1
    return {"per_domain": {d: dict(c) for d, c in sorted(per.items())},
            "reasons": {d: dict(r.most_common()) for d, r in sorted(reasons.items())}}


def to_markdown(summary: dict) -> str:
    cols = ["n", "good", "partial", "robot_fail", "error", "not_built", "has_robot_mask", "has_keypoints",
            "has_object_mask", "has_contact", "has_object_at_rest"]
    lines = ["| domain | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    tot = collections.Counter()
    for d, c in summary["per_domain"].items():
        lines.append(f"| {d} | " + " | ".join(str(c.get(k, 0)) for k in cols) + " |")
        tot.update(c)
    lines.append("| **all** | " + " | ".join(str(tot.get(k, 0)) for k in cols) + " |")
    return "\n".join(lines)


def run(ids: list[str]) -> None:
    s = summarize(ids)
    write_json(s, OUT / "summary.json")
    md = to_markdown(s)
    (OUT / "summary.md").write_text(md + "\n")
    print(md)
    print(json.dumps(s["reasons"], indent=1, ensure_ascii=False))


def apply(ids: list[str], dry_run: bool = False) -> None:
    n = 0
    for sid in ids:
        info = _info(sid)
        if info is None:
            continue
        live = source_dir(sid) / "source.json"
        backup = out_dir(sid) / "source.orig.json"
        if not backup.exists():
            shutil.copy2(live, backup)
        s = json.loads(backup.read_text())
        s["extra"]["gt_path_original"] = s["gt_path"]
        s["gt_path"] = str(out_dir(sid) / "gt.npz")
        s["extra"]["gt_pending"] = info["pending_after"]
        s["extra"]["pseudo_gt"] = {
            "gt_source": "pseudo", "quality": info["quality"], "keys": sorted(info["accepted_keys"]),
            "withheld_keys": info["withheld_keys"], "object_name": info.get("object_name"),
            "robot_ok": info["robot"]["ok"], "object_ok": info.get("object", {}).get("ok"),
            "keypoints_ok": info["keypoints"].get("ok"), "report": str(out_dir(sid) / "pseudo_gt.json"),
            "pipeline": info["provenance"]["pipeline"], "models": info["provenance"]["models"]}
        # consumer flags (read by the scorer; see docs/bench_pseudo_gt.md)
        s["extra"].pop("preservation_exclude", None)
        s["extra"].pop("gripper_diagnostics_skip", None)
        if info["quality"] == "robot_fail":
            s["extra"]["preservation_exclude"] = "pseudo_gt robot_fail: no reliable robot mask"
        if info.get("bimanual") and is_wrist(s["camera"]):
            s["extra"]["gripper_diagnostics_skip"] = ("bimanual_wrist_camera: one gripper in view; left/right "
                                                      "keypoint groups do not map to gripper_closed columns")
        if not dry_run:
            alias_gt(out_dir(sid) / "gt.npz")
            mismatch = group_column_mismatch(out_dir(sid) / "gt.npz")
            if mismatch and "gripper_diagnostics_skip" not in s["extra"]:
                s["extra"]["gripper_diagnostics_skip"] = mismatch
        if dry_run:
            print(sid, s["gt_path"], s["extra"]["pseudo_gt"]["quality"])
        else:
            live.write_text(json.dumps(s, indent=2, ensure_ascii=False))
        n += 1
    print(f"[apply] {'would update' if dry_run else 'updated'} {n} source.json files")
