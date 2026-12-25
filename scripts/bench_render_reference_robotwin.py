#!/usr/bin/env python
"""Render the RoboTwin 2.0 answer-known reference videos of one W4 calibration job
(evaluation_protocol.md §6.1) by kinematic replay in SAPIEN.

One physics pass re-plays the W4 episode (stored seed + planner joint path) and records the full
state; every positive / negative is then rendered by writing states only (no physics steps).
Cameras: the head (third-person) camera and the wrist camera of the active arm. Per reference
video, under outputs/bench/reference/videos/<ref_id>/ the same files as the RoboCasa driver
(video.mp4, gt.npz, realized_gt.npz, ref.json, montage.png); manifest rows go to
outputs/bench/reference/manifest_parts/rt-<job_id>.jsonl.

Edits: all 5 families x 3 tiers (scene / material = RoboTwin DR texture swaps of wall, ground,
table top and legs; lighting; clutter = static RoboTwin distractor models; robot appearance).
Every negative is rendered unedited on both cameras and once more on the head camera under one
edit tier (round-robin, paired with that edited positive). After every edit revert the render of
a reference frame must equal the control's (render-state leak guard), else the job aborts.

Must run in the RoboTwin env on a GPU node (never the dev machine), with env/setup_env.sh sourced:
  python scripts/bench_render_reference_robotwin.py --job-id aloha-click_bell-clean-calibration1
  python scripts/bench_render_reference_robotwin.py --job-id ... --probe   # consistency checks only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from bench_render_reference import montage  # noqa: E402
from manyworlds.bench.reference import gt as G  # noqa: E402
from manyworlds.bench.reference import perturb as P  # noqa: E402
from manyworlds.bench.reference import robotwin_scene as RS  # noqa: E402
from manyworlds.bench.reference.spec import enumerate_specs, load_variants_config, manifest_row  # noqa: E402
from manyworlds.bench.schema import SourceRecord, write_json  # noqa: E402
from manyworlds.bench.sources import robotwin as rt  # noqa: E402

OUT = REPO / "outputs" / "bench" / "reference"
TEXTURE_CACHE = OUT / "_cache" / "robotwin_texture_stats.json"
# mean |RGB| difference of the reference frame after a revert: renders are deterministic, but adding /
# removing entities (clutter props, proxies, rebuilt surfaces) reshuffles ray-tracing samples (~0.02)
RESTORE_TOL = 0.25


def write_mp4(frames: np.ndarray, path: Path, fps: float) -> None:
    """libx264 CRF 16 via the env's ffmpeg binary (the RoboTwin env has no imageio-ffmpeg plugin)."""
    import shutil
    import subprocess

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.mp4")
    T, H, W = frames.shape[:3]
    ff = shutil.which("ffmpeg") or str(Path(sys.executable).parent / "ffmpeg")
    cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps:.6f}",
           "-i", "-", "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p", str(tmp)]
    subprocess.run(cmd, input=np.ascontiguousarray(frames, dtype=np.uint8).tobytes(), check=True)
    tmp.replace(path)


def fingerprint(scene: RS.Scene, cams: list[str]) -> dict[str, np.ndarray]:
    scene.set_state(scene.base, scene.T // 2)
    fr = scene.render(cams, seg=False)
    scene.restore()
    return {c: fr[c]["rgb"].astype(np.int16) for c in cams}


def restore_error(scene: RS.Scene, fp0: dict[str, np.ndarray]) -> float:
    fp = fingerprint(scene, list(fp0))
    return max(float(np.abs(fp[c] - fp0[c]).mean()) for c in fp0)


def probe(scene: RS.Scene, cams: list[str], z, cfg: dict, stats: dict, direction: np.ndarray, diag: float) -> dict:
    """Write-back / determinism checks plus one frame of every edit and proxy negative."""
    out = {"frames": scene.T, "actors": [a.name for a in scene.rec.actors], "object": scene.obj_name,
           "active_arm": scene.active_arm, "ee_travel": scene.ee_travel,
           "contact_frames": int(scene.contact.sum()), "at_rest_frames": int(scene.at_rest.sum())}
    err = []
    for t in range(0, scene.T, max(1, scene.T // 10)):
        scene.set_state(scene.base, t)
        err.append(float(np.abs(scene.kp_world() - scene.kp_world_rec[t]).max()))
    out["kp_writeback_err_m_max"] = max(err)
    t = scene.T // 2
    scene.set_state(scene.base, t)
    t0 = time.time()
    a = scene.render(cams)
    out["render_s_per_frame_all_cams"] = round(time.time() - t0, 3)
    b = scene.render(cams)
    out["render_repeat_absdiff"] = {c: float(np.abs(a[c]["rgb"].astype(int) - b[c]["rgb"].astype(int)).mean()) for c in cams}
    if z is not None:
        out["vs_w4_absdiff"] = {c: float(np.abs(a[c]["rgb"].astype(int) - z[f"{c}_rgb"][t].astype(int)).mean())
                                for c in cams if f"{c}_rgb" in z}
    fp0 = fingerprint(scene, cams)
    out["edits"] = {}
    for fam, tiers in cfg["edits"].items():
        for tier, p in tiers.items():
            t0 = time.time()
            try:
                revert, info = RS.apply_edit(scene, fam, p, seed=1, stats=stats)
                scene.set_state(scene.base, t)
                fr = scene.render(cams)
                diff = {c: float(np.abs(fr[c]["rgb"].astype(int) - a[c]["rgb"].astype(int)).mean()) for c in cams}
                if tier == "strong":
                    import imageio.v2 as iio
                    iio.imwrite(str(OUT / "_scratch" / f"probe_{scene.job['job_id']}_{fam}.png"), fr["head"]["rgb"])
                revert()
                out["edits"][f"{fam}_{tier}"] = {"absdiff": diff, "restore_err": restore_error(scene, fp0),
                                                 "s": round(time.time() - t0, 1),
                                                 "info": {k: v for k, v in info.items() if k != "props"}}
            except Exception as ex:  # noqa: BLE001
                out["edits"][f"{fam}_{tier}"] = {"error": repr(ex), "tb": traceback.format_exc()[-800:]}
    out["proxies"] = {}
    for kind, mag in (("object_scale", 0.4), ("object_replace", 1.0)):
        try:
            fr_ = [0, t, scene.T - 1]
            base = RS.render_variant(scene, cams, RS.base_variant(scene), float(rt.FPS), frames=fr_)
            v = RS.make_variant(scene, kind, mag, {}, direction, diag)
            res = RS.render_variant(scene, cams, v, float(rt.FPS), frames=fr_)
            out["proxies"][kind] = {
                "object_px_base": {c: [int(m.sum()) for m in base[c][1]["object_mask"]] for c in cams},
                "object_px": {c: [int(m.sum()) for m in res[c][1]["object_mask"]] for c in cams},
                "absdiff": {c: [float(np.abs(res[c][0][k].astype(int) - base[c][0][k].astype(int)).mean())
                                for k in range(3)] for c in cams},
                "info": v.info, "restore_err": restore_error(scene, fp0)}
            import imageio.v2 as iio   # visual check of the middle frame
            iio.imwrite(str(OUT / "_scratch" / f"probe_{scene.job['job_id']}_{kind}.png"), res["head"][0][1])
        except Exception as ex:  # noqa: BLE001
            out["proxies"][kind] = {"error": repr(ex), "tb": traceback.format_exc()[-800:]}
    scene.restore()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--kinds", default="", help="comma list of negative kinds to keep (debug)")
    ap.add_argument("--no-edits", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    cfg = load_variants_config()
    job = RS.load_jobs([args.job_id])[0]
    fps = float(rt.FPS)
    sid = RS.source_id(job)
    part = out / "manifest_parts" / f"{sid}.jsonl"
    t_start = time.time()
    log = lambda **kw: print(json.dumps({"job": args.job_id, "t": round(time.time() - t_start, 1), **kw}, default=str), flush=True)

    stats = RS.texture_stats(TEXTURE_CACHE)
    os.chdir(rt.ROBOTWIN_ROOT)
    sys.path.insert(0, str(rt.ROBOTWIN_ROOT))
    env, rec, meta = RS.replay(job)
    scene = RS.Scene(env, rec, meta, job)
    log(event="replayed", frames=scene.T, w4_frames=meta["n_frames"], success=meta["replay_success"], object=scene.obj_name)
    cams = ["head", scene.active_arm]
    scene.set_state(scene.base, 0)
    fr0 = scene.render(["head"], seg=False)["head"]
    direction = P.image_plane_direction(fr0["T_C_W"])
    H, W = fr0["rgb"].shape[:2]
    diag = float(np.hypot(H, W))
    if args.probe:
        z = np.load(rt.RAW / job["job_id"] / "w4_frames.npz")
        log(event="probe", **probe(scene, cams, z, cfg, stats, direction, diag))
        scene.close()
        return 0
    if scene.T != meta["n_frames"]:
        log(event="warning", msg=f"replay frames {scene.T} != W4 {meta['n_frames']}")

    cam_name = {c: rt.CAMERA_NAME[c] for c in cams}
    single = rt.CONFIGS[job["config"]] == ("aloha",)
    emb = rt.EMBODIMENTS["aloha"][0] if single else "+".join(rt.EMBODIMENTS[e][0] for e in rt.CONFIGS[job["config"]])
    desc = rt.DESCRIPTIONS["aloha"] if single else \
        f"left arm: {rt.DESCRIPTIONS[rt.CONFIGS[job['config']][0]]}; right arm: {rt.DESCRIPTIONS[rt.CONFIGS[job['config']][1]]}"
    specs = {c: enumerate_specs(sid, cam_name[c], cfg, fixed_camera=(c == "head"), articulated=False,
                                edited_negatives=(c == "head")) for c in cams}
    common = dict(domain="robotwin", source_set="robotwin", embodiment=emb, task=job["task"], w4_job_id=job["job_id"],
                  w4_source_ids=[rt.source_id(job, c) for c in cams], config=job["config"], scene_condition=job["scene"],
                  seed=meta["seed"], object_kind="free", object_name=scene.obj_name, active_arm=scene.active_arm,
                  interaction_type=job["interaction_type"], fps=fps, width=W, height=H,
                  task_sentence=meta.get("instruction") or rt.task_sentence(job["task"]),
                  contact_source=RS.CONTACT_SOURCE,
                  render=f"RoboTwin 2.0 SAPIEN {rt.CAMERA_TYPE} kinematic replay (set_qpos / set_pose, no physics steps)")
    rows: list[dict] = []
    keep = set(args.kinds.split(",")) if args.kinds else None

    def spec(c, edit, pert):
        return next(s for s in specs[c] if s.edit == edit and s.perturbation == pert)

    def write_positive(sp, c, rgb, g, **extra):
        d = out / "videos" / sp.ref_id
        write_mp4(rgb, d / "video.mp4", fps)
        G.save_gt(d / "gt.npz", g, width=W)
        row = manifest_row(sp, video_path=str((d / "video.mp4").resolve()), gt_path=str((d / "gt.npz").resolve()),
                           num_frames=len(rgb), camera_moving=c != "head", **extra, **common)
        (d / "ref.json").write_text(json.dumps(row, indent=1, default=float))
        rows.append(row)
        return row

    def write_negative(sp, c, rgb, g, ref, v, kind):
        d = out / "videos" / sp.ref_id
        pdir = out / "videos" / sp.positive_id
        write_mp4(rgb, d / "video.mp4", fps)
        G.link_gt(pdir / "gt.npz", d / "gt.npz")
        G.save_gt(d / "realized_gt.npz", g, width=W)
        iso = G.isolation_stats(ref[1], g, ref[0], rgb)
        verdict = G.isolation_verdict(kind, iso, c != "head")
        montage(ref[0], rgb, ref[1], g, sp.ref_id, d / "montage.png")
        row = manifest_row(sp, status="ok", video_path=str((d / "video.mp4").resolve()),
                           gt_path=str((d / "gt.npz").absolute()), realized_gt_path=str((d / "realized_gt.npz").resolve()),
                           montage_path=str((d / "montage.png").resolve()), num_frames=len(rgb),
                           camera_moving=c != "head", perturbation_info=v.info, isolation=iso,
                           isolation_verdict=verdict, **common)
        (d / "ref.json").write_text(json.dumps(row, indent=1, default=float))
        rows.append(row)
        return verdict["only_target_changed"]

    def render_negatives(sps: list, cams_of, refs: dict, edit_label: str):
        """Render each negative spec (head spec as key) on cams_of(kind); refs[c] = its positive (rgb, gt)."""
        for sp_head in sps:
            p = sp_head.perturbation
            if keep and p.kind not in keep:
                continue
            vcams = cams_of(p.kind)
            vspecs = {c: spec(c, sp_head.edit, p) for c in vcams}
            try:
                v = RS.make_variant(scene, p.kind, p.magnitude, p.params, direction, diag)
                res = RS.render_variant(scene, vcams, v, fps)
            except RS.NotApplicable as ex:
                for c, sp in vspecs.items():
                    rows.append(manifest_row(sp, status="not_applicable", reason=str(ex), camera_moving=c != "head", **common))
                log(event="not_applicable", kind=p.label, edit=edit_label, reason=str(ex))
                continue
            except Exception as ex:  # noqa: BLE001
                for c, sp in vspecs.items():
                    rows.append(manifest_row(sp, status="failed", reason=repr(ex), camera_moving=c != "head", **common))
                log(event="failed", kind=p.label, edit=edit_label, error=traceback.format_exc())
                continue
            ok = {c: write_negative(vspecs[c], c, *res[c], refs[c], v, p.kind) for c in vcams}
            log(event="negative_done", kind=p.label, edit=edit_label, verdicts=ok)

    # control
    ctl = RS.render_variant(scene, cams, RS.base_variant(scene), fps)
    for c in cams:
        sp = spec(c, None, None)
        rgb, g = ctl[c]
        row = write_positive(sp, c, rgb, g)
        rec_ = SourceRecord(source_id=f"{sid}__{cam_name[c]}", domain="robotwin", tier="calibration", embodiment=emb,
                            task=job["task"], interaction_type=job["interaction_type"], camera=cam_name[c],
                            camera_moving=c != "head", scene_condition="clean" if job["scene"] == "clean" else "randomized",
                            video_path=row["video_path"], gt_path=row["gt_path"], gt_kind="exact", fps=fps,
                            num_frames=len(rgb), width=W, height=H, robot_description=desc,
                            task_sentence=common["task_sentence"],
                            extra={"ref_id": sp.ref_id, "w3_reference": True, "w4_job_id": job["job_id"],
                                   "seed": meta["seed"], "object_entity": scene.obj_name})
        write_json(rec_, out / "videos" / sp.ref_id / "source.json")
    fp0 = fingerprint(scene, cams)
    log(event="control_done")

    def check_restored(what: str) -> None:
        e = restore_error(scene, fp0)
        if e > RESTORE_TOL:
            raise RuntimeError(f"render state not restored after {what}: reference-frame absdiff {e:.4f}")

    # edit positives + their edited negatives (head), then revert and verify the render state
    head_negs = [s for s in specs["head"] if s.perturbation is not None]
    if not args.no_edits:
        for e in [s.edit for s in specs["head"] if s.edit is not None and s.perturbation is None]:
            seed = zlib.crc32(f"{job['job_id']}/{e.edit_id}".encode())
            eneg = [s for s in head_negs if s.edit == e]
            try:
                revert, info = RS.apply_edit(scene, e.family, e.params, seed=seed, stats=stats)
            except Exception as ex:  # noqa: BLE001
                for c in cams:
                    rows.append(manifest_row(spec(c, e, None), status="failed", reason=repr(ex), **common))
                for sp in eneg:
                    rows.append(manifest_row(sp, status="failed", reason=f"edit failed: {ex!r}", camera_moving=False, **common))
                log(event="failed", edit=e.edit_id, error=traceback.format_exc())
                check_restored(f"failed edit {e.edit_id}")
                continue
            try:
                res = RS.render_variant(scene, cams, RS.base_variant(scene), fps)
                for c in cams:
                    rgb, g = res[c]
                    iso = G.isolation_stats(ctl[c][1], g, ctl[c][0], rgb)
                    write_positive(spec(c, e, None), c, rgb, g, edit_info=info, isolation_vs_control=iso,
                                   isolation_verdict=G.isolation_verdict(f"edit_{e.family}", iso, c != "head"))
                log(event="edit_done", edit=e.edit_id, info={k: v for k, v in info.items() if k != "props"})
                render_negatives(eneg, lambda k: ["head"], {"head": res["head"]}, e.edit_id)
            finally:
                revert()
            check_restored(e.edit_id)

    # unedited negatives, both cameras from one state pass (background warp: fixed camera only)
    render_negatives([s for s in head_negs if s.edit is None],
                     lambda k: cams if k != "background_warp" else ["head"], ctl, "none")
    check_restored("unedited negatives")
    part.parent.mkdir(parents=True, exist_ok=True)
    tmp = part.with_suffix(".tmp")
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
    tmp.replace(part)
    log(event="job_done", rows=len(rows))
    scene.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
