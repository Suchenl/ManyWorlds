#!/usr/bin/env python
"""Render one shard of RoboCasa answer-known reference videos (evaluation_protocol.md §6.1).

Shard = (source, camera, edit, chunk). It renders the shard's positive (the control when
--edit noedit, else the edit positive) and its chunk of negatives, all by kinematic replay
(mj_forward only, never stepping physics). Per reference video, under
outputs/bench/reference/videos/<ref_id>/:
  video.mp4          480 px native render, fixed fps
  gt.npz             bench.schema.GT_KEYS of the CORRECT action: positives store their own
                     render's ground truth; negatives symlink to their positive's gt.npz
  realized_gt.npz    negatives only: ground truth of what was actually rendered (diagnostics)
  ref.json           manifest row (type, magnitude, positive_id, expected outcome, isolation)
  montage.png        negatives only: positive / negative / |diff| / keypoint overlay
Manifest rows are also appended to outputs/bench/reference/manifest_parts/<shard>.jsonl.

Run on a render node (never the dev machine), e.g. via scripts/bench_render_reference_launch.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.reference import gt as G  # noqa: E402
from manyworlds.bench.reference import perturb as P  # noqa: E402
from manyworlds.bench.reference import robocasa_scene as R  # noqa: E402
from manyworlds.bench.reference.spec import (  # noqa: E402
    SOURCES_CONFIG, camera_short, enumerate_specs, load_variants_config, manifest_row)
from manyworlds.bench.schema import SourceRecord, write_json  # noqa: E402
from manyworlds.rendering.robocasa_replay import ensure_headless_gl  # noqa: E402

OUT = REPO / "outputs" / "bench" / "reference"
THIRD_PERSON = "robot0_agentview_left"
CAMERA_STILL_M = 0.005
ROBOT_DESCRIPTION = {
    "pandamobile": "Franka Panda on mobile base",
    "pandaomron": "Franka Panda 7-DoF arm with parallel gripper on an Omron mobile base with torso lift",
}


def source_key(s: dict) -> str:
    return s.get("source_id") or f"robocasa_{s['task']}_{s['demo']}"


def load_episode(srcs: dict, s: dict) -> R.Episode:
    if "episode" in s:
        ep_dir = REPO / srcs["cache_root"] / s["task"] / f"episode_{int(s['episode']):06d}"
        return R.Episode.load_lerobot(str(ep_dir), s["task"], int(s["episode"]), s["interaction_type"])
    return R.Episode.load(str(Path(srcs["dataset_root"]) / s["hdf5"]), s["demo"], s["task"], s["interaction_type"])


def texture_stats_path() -> Path:
    """Per simulator install: texture file names are resolved in the running robocasa package."""
    import robocasa

    return OUT / f"texture_stats_robocasa{robocasa.__version__}.json"


def write_mp4(frames: np.ndarray, path: Path, fps: float) -> None:
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.mp4")
    w = imageio.get_writer(str(tmp), fps=fps, codec="libx264", quality=None, pixelformat="yuv420p",
                           ffmpeg_params=["-crf", "16", "-preset", "medium"], macro_block_size=1)
    for f in frames:
        w.append_data(np.ascontiguousarray(f))
    w.close()
    tmp.replace(path)


def render_variant(scene: R.Scene, camera: str, v: R.Variant, fps: float) -> tuple[np.ndarray, dict]:
    T = len(v.qpos)
    rgbs, gts = [], []
    hide = np.concatenate([scene.robot_visual, scene.obj.visual_geoms])
    try:
        for t in range(T):
            scene.set_qpos(v.qpos[t])
            for h in v.hooks:
                h(scene, t)
            fr = scene.render(camera)
            absent = bool(v.object_absent[t]) if v.object_absent is not None else False
            g = R.frame_gt(scene, camera, fr, bool(v.closed[t]), absent)
            if v.needs_plate:
                grp = scene.m.geom_group.copy()
                scene.m.geom_group[hide] = R.HIDDEN_GROUP
                fr["plate"] = scene.render(camera, seg=False, depth=False)["rgb"]
                scene.m.geom_group[:] = grp
            rgbs.append(v.post(t, fr, g) if v.post else fr["rgb"])
            gts.append(g)
    finally:
        scene.restore()
    return np.stack(rgbs), R.stack_gt(gts, scene, camera, fps)


def montage(pos: np.ndarray, neg: np.ndarray, gt_pos: dict, gt_neg: dict, label: str, path: Path) -> None:
    from PIL import Image, ImageDraw

    T = len(pos)
    ts = sorted({0, T // 4, T // 2, (3 * T) // 4, T - 1})
    s = 240
    f = np.array([s / pos.shape[2], s / pos.shape[1]])
    rows = []
    for name in ("positive", "negative", "|diff| x4", "kp: gt(red) / rendered(green)"):
        row = []
        for t in ts:
            if name == "positive":
                im = pos[t]
            elif name == "negative":
                im = neg[t]
            elif name.startswith("|diff|"):
                im = np.clip(np.abs(pos[t].astype(int) - neg[t].astype(int)) * 4, 0, 255).astype(np.uint8)
            else:
                im = neg[t]
            pil = Image.fromarray(im).resize((s, s), Image.Resampling.BILINEAR)
            dr = ImageDraw.Draw(pil)
            if name.startswith("kp"):
                for (u, v), (u2, v2) in zip(gt_pos["keypoints"][t] * f, gt_neg["keypoints"][t] * f):
                    dr.ellipse([u - 3, v - 3, u + 3, v + 3], outline=(255, 0, 0))
                    dr.ellipse([u2 - 2, v2 - 2, u2 + 2, v2 + 2], fill=(0, 255, 0))
                for c, col in ((gt_pos["object_centroid"][t], (255, 0, 0)), (gt_neg["object_centroid"][t], (0, 255, 0))):
                    if np.isfinite(c).all():
                        u, v = c * f
                        dr.rectangle([u - 4, v - 4, u + 4, v + 4], outline=col)
            dr.text((4, 4), f"{name} t={t}", fill=(255, 255, 0))
            row.append(np.asarray(pil))
        rows.append(np.concatenate(row, 1))
    img = Image.fromarray(np.concatenate(rows, 0))
    ImageDraw.Draw(img).text((4, img.height - 14), label, fill=(255, 255, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def build_scene(ep: R.Episode, spec_edit, cfg: dict, H: int, W: int, base: R.Scene, base_phys: dict,
                source_set: str = "robocasa") -> tuple[R.Scene, dict]:
    """Scene for one edit (None = unedited ``base``)."""
    if spec_edit is None:
        return base, {}
    fam, p = spec_edit.family, spec_edit.params
    info: dict = {}
    if fam in ("scene", "material"):
        stats = R.texture_stats(texture_stats_path())
        cur = {k: ep.gen_textures().get(v) for k, v in R.TEX_SLOTS.items()}
        tex = {slot: R.pick_texture(stats, slot, cur[slot], pct) for slot, pct in p.items()}
        info["textures"] = {k: Path(v).name for k, v in tex.items()}
        info["textures_source"] = {k: Path(cur[k]).name if cur[k] else "style (distance from slot median)" for k in tex}
        return R.Scene(R.build_scene_xml(ep, textures=tex), ep, H, W), info
    if fam == "clutter":
        union = np.zeros((H, W), dtype=bool)
        for t in range(0, ep.T, 3):
            base.set_qpos(base.qpos_base[t])
            g = base.render(THIRD_PERSON, rgb=False, depth=False)["geom"]
            union |= np.isin(g, base.robot_geoms) | np.isin(g, base.obj.geoms)
        pts = []
        for t in range(0, ep.T, 2):
            base.set_qpos(base.qpos_base[t])
            pts.append(base.d.xpos[base.kp_bodies])
            pts.append(base.d.xpos[base.obj.bodies])
        items = R.plan_clutter(base, union, THIRD_PERSON, int(p["count"]), seed=len(ep.demo) * 7919 + ep.T,
                               traj_points=np.concatenate(pts), **cfg.get("clutter_placement", {}).get(source_set, {}))
        info["clutter"] = items
        info["clutter_requested"] = int(p["count"])
        return R.Scene(R.build_scene_xml(ep, clutter=items), ep, H, W), info
    scene = R.Scene(R.build_scene_xml(ep), ep, H, W)
    if fam == "lighting":
        R.apply_lighting(scene, p, target=base_phys["object_pos_world"][0])
    elif fam == "robot_appearance":
        info.update(R.apply_robot_appearance(scene, p))
    else:
        raise KeyError(fam)
    return scene, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-set", default="robocasa", help="top-level key of configs/bench/reference_sources.json")
    ap.add_argument("--source-index", type=int, required=True)
    ap.add_argument("--camera", default=THIRD_PERSON)
    ap.add_argument("--edit", default="noedit", help="noedit or <family>_<strength>")
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--num-chunks", type=int, default=1)
    ap.add_argument("--kinds", default="", help="comma list of negative kinds to keep (debug)")
    ap.add_argument("--max-frames", type=int, default=0, help="truncate the episode (debug only)")
    ap.add_argument("--no-edited-negatives", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    ensure_headless_gl()
    out = Path(args.out)
    cfg = load_variants_config()
    H, W, fps = cfg["render"]["height"], cfg["render"]["width"], float(cfg["render"]["fps"])
    srcs = json.loads(SOURCES_CONFIG.read_text())[args.source_set]
    s = srcs["sources"][args.source_index]
    ep = load_episode(srcs, s)
    if args.max_frames:
        ep.states_full = ep.states
        ep.states, ep.actions = ep.states[: args.max_frames], ep.actions[: args.max_frames]
    source_id = source_key(s)
    fixed = args.camera != srcs["cameras"]["wrist"]
    articulated = s["interaction_type"] != "pick_place"
    edited_neg = cfg["edited_negatives"]["enabled"] and args.camera in cfg["edited_negatives"]["cameras"] \
        and not args.no_edited_negatives
    specs = enumerate_specs(source_id, args.camera, cfg, fixed_camera=fixed, articulated=articulated,
                            edited_negatives=edited_neg)
    specs = [sp for sp in specs if sp.edit_id == args.edit]
    positive = next(sp for sp in specs if sp.perturbation is None)
    negs = [sp for sp in specs if sp.perturbation is not None]
    if args.kinds:
        keep = set(args.kinds.split(","))
        negs = [sp for sp in negs if sp.perturbation.kind in keep]
    negs = negs[args.chunk:: args.num_chunks]
    shard = f"{source_id}__{camera_short(args.camera)}__{args.edit}__c{args.chunk}of{args.num_chunks}"
    part = out / "manifest_parts" / f"{shard}.jsonl"
    part.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    log = lambda **kw: print(json.dumps({"shard": shard, "t": round(time.time() - t_start, 1), **kw}, default=str), flush=True)

    base = R.Scene(R.build_scene_xml(ep), ep, H, W)
    base_phys = R.physical_gt(base, base.qpos_base)
    base.set_qpos(base.qpos_base[0])
    direction = P.image_plane_direction(base.camera_T_C_W(THIRD_PERSON))
    cam_path = []
    for t in range(0, ep.T, max(1, ep.T // 60)):   # agentview cameras ride on the mobile base
        base.set_qpos(base.qpos_base[t])
        cam_path.append(np.linalg.inv(base.camera_T_C_W(args.camera))[:3, 3])
    cam_travel = float(np.linalg.norm(np.stack(cam_path) - cam_path[0], axis=1).max())
    moving = (not fixed) or cam_travel > CAMERA_STILL_M
    base.set_qpos(base.qpos_base[0])
    scene, edit_info = build_scene(ep, positive.edit, cfg, H, W, base, base_phys, args.source_set)
    log(event="scene_ready", object=scene.obj.name, object_kind=scene.obj.kind, frames=ep.T, negatives=len(negs),
        edit_info={k: v for k, v in edit_info.items() if k != "clutter"})

    common = dict(domain="robocasa", source_set=args.source_set, embodiment=srcs["embodiment"], task=s["task"],
                  demo=ep.demo, hdf5=ep.hdf5, w4_source_ids=s.get("w4_source_ids"),
                  object_kind=scene.obj.kind, object_name=scene.obj.name,
                  interaction_type=s["interaction_type"], camera_moving=moving, camera_travel_m=cam_travel,
                  fps=fps, width=W, height=H,
                  task_sentence=ep.ep_meta.get("lang", ""), render="mujoco kinematic replay (mj_forward only), "
                  "full scene from episode model_file + generative textures + ep_meta cameras", edit_info=edit_info)
    pos_rgb, pos_gt = render_variant(scene, args.camera, R.base_variant(scene), fps)
    pdir = out / "videos" / positive.ref_id
    rows = []
    if args.chunk == 0:
        write_mp4(pos_rgb, pdir / "video.mp4", fps)
        G.save_gt(pdir / "gt.npz", pos_gt, width=W)
        extra = {}
        if positive.edit is not None:
            # edited positive vs the unedited control: geometry must be identical, appearance must change
            if scene is not base:
                ctl_rgb, ctl_gt = render_variant(base, args.camera, R.base_variant(base), fps)
            else:
                ctl_rgb, ctl_gt = pos_rgb, pos_gt
            iso = G.isolation_stats(ctl_gt, pos_gt, ctl_rgb, pos_rgb)
            extra["isolation_vs_control"] = iso
            extra["isolation_verdict"] = G.isolation_verdict(f"edit_{positive.edit.family}", iso, moving)
            del ctl_rgb
        row = manifest_row(positive, video_path=str((pdir / "video.mp4").resolve()), gt_path=str((pdir / "gt.npz").resolve()),
                           num_frames=len(pos_rgb), **common, **extra)
        (pdir / "ref.json").write_text(json.dumps(row, indent=1, default=float))
        rows.append(row)
        if positive.edit is None:
            rec = SourceRecord(source_id=f"{source_id}__{camera_short(args.camera)}", domain="robocasa", tier="calibration",
                               embodiment=srcs["embodiment"], task=s["task"], interaction_type=s["interaction_type"],
                               camera=args.camera, camera_moving=moving, scene_condition="randomized",
                               video_path=row["video_path"], gt_path=row["gt_path"], gt_kind="exact", fps=fps,
                               num_frames=len(pos_rgb), width=W, height=H, robot_description=ROBOT_DESCRIPTION[srcs["embodiment"]],
                               task_sentence=common["task_sentence"],
                               extra={"hdf5": ep.hdf5, "demo": ep.demo, "ref_id": positive.ref_id, "w3_reference": True,
                                      "source_set": args.source_set, "w4_source_ids": s.get("w4_source_ids")})
            write_json(rec, pdir / "source.json")
        log(event="positive_done", ref_id=positive.ref_id)

    for sp in negs:
        p = sp.perturbation
        ndir = out / "videos" / sp.ref_id
        try:
            v = R.make_variant(scene, p.kind, p.magnitude, p.params, base_phys, direction)
        except R.NotApplicable as e:
            row = manifest_row(sp, status="not_applicable", reason=str(e), **common)
            rows.append(row)
            log(event="not_applicable", ref_id=sp.ref_id, reason=str(e))
            continue
        except Exception as e:  # noqa: BLE001
            rows.append(manifest_row(sp, status="failed", reason=repr(e), **common))
            log(event="failed", ref_id=sp.ref_id, error=traceback.format_exc())
            continue
        rgb, rgt = render_variant(scene, args.camera, v, fps)
        write_mp4(rgb, ndir / "video.mp4", fps)
        G.link_gt(pdir / "gt.npz", ndir / "gt.npz")
        G.save_gt(ndir / "realized_gt.npz", rgt, width=W)
        iso = G.isolation_stats(pos_gt, rgt, pos_rgb, rgb)
        verdict = G.isolation_verdict(p.kind, iso, moving)
        montage(pos_rgb, rgb, pos_gt, rgt, sp.ref_id, ndir / "montage.png")
        row = manifest_row(sp, status="ok", video_path=str((ndir / "video.mp4").resolve()),
                           gt_path=str((ndir / "gt.npz").absolute()), realized_gt_path=str((ndir / "realized_gt.npz").resolve()),
                           montage_path=str((ndir / "montage.png").resolve()), num_frames=len(rgb),
                           perturbation_info=v.info, isolation=iso, isolation_verdict=verdict, **common)
        (ndir / "ref.json").write_text(json.dumps(row, indent=1, default=float))
        rows.append(row)
        log(event="negative_done", ref_id=sp.ref_id, verdict=verdict)
    with part.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
    if scene is not base:
        scene.close()
    base.close()
    log(event="shard_done", rows=len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
