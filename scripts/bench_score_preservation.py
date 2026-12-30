#!/usr/bin/env python3
"""W1 scorer: preservation, tracking-based physics checks, Q_fid / Q_str and the VLM failure checklist.

Runs on a remote GPU (tracker / SAM 3.1 / DreamSim load in-process; the Qwen3.8-27B judge is an HTTP
endpoint, see metrics/vlm_judge.py). Never run it on the dev host.

    tgpu --ip <ip from ssh_tunnel/nodes.tsv> bash -lc 'cd <repo> && CUDA_VISIBLE_DEVICES=<gpu> UBENCH_VLM_URL=http://<ip>:18300/v1 \
      PYTHONPATH=src python \
      scripts/bench_score_preservation.py --model minimax_h3'

Reads outputs/bench/{sources,requests.jsonl,generations/<model>} and merges only W1 keys
(manyworlds.bench.metrics.W1_KEYS) into outputs/bench/scores/<model>/<source_id>__<request_id>.json,
leaving keys written by other workstreams untouched.

Smoke test (generated video := source video, should score near-perfect):
    ... scripts/bench_score_preservation.py --smoke-video <source.mp4> --smoke-gt <gt.npz> \
        --smoke-family scene --smoke-question "Is this a kitchen?" --out /tmp/w1_smoke.json
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench import metrics as M  # noqa: E402
from manyworlds.bench.metrics import preservation as P  # noqa: E402
from manyworlds.bench.metrics import transformation as X  # noqa: E402
from manyworlds.bench.paths import BENCH_OUT  # noqa: E402
from manyworlds.bench.schema import EditRequest, GenerationRecord, ScoreRecord, SourceRecord, read_jsonl  # noqa: E402

MASK_KEYS = ("robot_mask", "object_mask")


# ----------------------------------------------------------------------------- IO

def read_video(path: str | Path) -> np.ndarray:
    import cv2

    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f[..., ::-1])
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {path}")
    return np.stack(frames)


def video_fps(path: str | Path) -> float:
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return float(fps) if fps and fps > 0 else 20.0


def write_video(frames: np.ndarray, path: Path, fps: float) -> Path:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames.shape[1:3]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    for f in frames:
        vw.write(np.ascontiguousarray(f[..., ::-1]))
    vw.release()
    return path


def align_to_source(gen: np.ndarray, num_frames: int, height: int, width: int) -> tuple[np.ndarray, dict]:
    """Nearest-frame temporal resampling and bilinear resize so generated frames index like the GT."""
    import cv2

    info = {"gen_frames": int(len(gen)), "gen_hw": list(gen.shape[1:3])}
    if len(gen) != num_frames:
        idx = np.round(np.linspace(0, len(gen) - 1, num_frames)).astype(int)
        gen = gen[idx]
    if gen.shape[1:3] != (height, width):
        gen = np.stack([cv2.resize(f, (width, height), interpolation=cv2.INTER_LINEAR) for f in gen])
    return gen, info


def valid_box(gen_dir: Path, height: int, width: int) -> tuple[Path, list[int]] | None:
    """(output_canonical.mp4, [x0, y0, x1, y1]) when the model saw only part of the source frame (e.g. cover_crop)."""
    cj = gen_dir / "canonical.json"
    if not cj.exists():
        return None
    c = json.loads(cj.read_text())
    box = [int(v) for v in c.get("valid_box") or [0, 0, width, height]]
    video = Path(c.get("video") or gen_dir / "output_canonical.mp4")
    if box == [0, 0, width, height] or not video.exists():
        return None
    return video, box


def crop_gt(gt: dict, box: list[int]) -> dict:
    x0, y0, x1, y1 = box
    gt = dict(gt, frame_diag=P.gt_diagonal(gt))
    for k in MASK_KEYS:
        if k in gt:
            gt[k] = gt[k][:, y0:y1, x0:x1]
    off = np.array([x0, y0], np.float32)
    if "keypoints" in gt:
        kp = gt["keypoints"] - off
        inside = (kp[..., 0] >= 0) & (kp[..., 0] < x1 - x0) & (kp[..., 1] >= 0) & (kp[..., 1] < y1 - y0)
        gt["keypoints"], gt["keypoint_visible"] = kp, gt["keypoint_visible"] & inside
    if "object_centroid" in gt:
        gt["object_centroid"] = gt["object_centroid"] - off
    return gt


def load_gt(path: str | Path, height: int, width: int) -> dict:
    d = np.load(path, allow_pickle=True)
    gt = {k: d[k] for k in d.files}
    for k in MASK_KEYS:
        if k in gt and gt[k].dtype == np.uint8 and gt[k].shape[-1] != width:
            gt[k] = np.unpackbits(gt[k], axis=-1, count=width).astype(bool)
        elif k in gt:
            gt[k] = gt[k].astype(bool)
    return gt


# ----------------------------------------------------------------------------- models (lazy, shared)

class Models:
    def __init__(self, args):
        self.args = args
        self._cache: dict[str, object] = {}
        self.skipped: dict[str, str] = {}

    def get(self, name: str):
        if name in self._cache:
            return self._cache[name]
        obj = None
        try:
            if name in ("cowtracker", "tapnextpp"):
                from manyworlds.bench.metrics.trackers import make_tracker

                obj = make_tracker(name)
            elif name == "sam3":
                from manyworlds.bench.metrics.segment import Sam3Segmenter

                obj = Sam3Segmenter()
            elif name == "sam2":
                from manyworlds.bench.metrics.segment import Sam2PromptSegmenter

                obj = Sam2PromptSegmenter()
            elif name == "dreamsim":
                obj = X.DreamSimDistance()
            elif name == "vlm":
                from manyworlds.bench.metrics.vlm_judge import VLMJudge

                obj = VLMJudge(base_url=self.args.vlm_url)
                obj.session.get(obj.base_url + "/models", timeout=10).raise_for_status()
        except Exception as e:  # weights not ready / package missing / endpoint down
            self.skipped[name] = f"{type(e).__name__}: {e}"[:300]
            print(f"[w1] skip {name}: {self.skipped[name]}", flush=True)
            obj = None
        self._cache[name] = obj
        return obj


# ----------------------------------------------------------------------------- scoring

def save_npz(path: Path, **arrays) -> None:
    """Atomic: source caches are shared by concurrent scoring jobs that load them with ``exists()`` checks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def track_video(models: Models, tracker: str, frames: np.ndarray, layout: P.QueryLayout,
                cache: Path | None = None):
    if cache is not None and cache.exists():
        z = np.load(cache)
        return z["tracks"], z["visible"]
    tr = models.get(tracker)
    if tr is None:
        return None
    res = tr.track(frames, layout.all)
    if cache is not None:
        save_npz(cache, tracks=res.tracks, visible=res.visible)
    return res.tracks, res.visible


REQUERY_WINDOW = 4
# records written by an older revision are re-scored on the next run
SCORER_REV = "2026-09-30-kpfirst"


def first_visible_plan(gt: dict) -> tuple[list[tuple[int, list[int]]], np.ndarray]:
    """Query plan for keypoints that are not visible in frame 0 (arms entering the view later): each is
    re-tracked from its first visible in-frame GT frame. Keypoints whose first frames lie within
    REQUERY_WINDOW share one tracker call started at the latest of them; the frames a keypoint loses that
    way are removed from its GT visibility. Returns ([(start_frame, [keypoint index])], evaluated visibility)."""
    kp, vis = gt["keypoints"], gt["keypoint_visible"].astype(bool)
    h, w = gt["robot_mask"].shape[1:]
    ok = vis & np.isfinite(kp).all(-1) & (kp[..., 0] >= 0) & (kp[..., 0] < w) & (kp[..., 1] >= 0) & (kp[..., 1] < h)
    first = {j: int(np.argmax(ok[:, j])) for j in range(kp.shape[1]) if ok[:, j].any() and not ok[0, j]}
    plan, ev = [], vis.copy()
    todo = sorted(first, key=first.get)
    while todo:
        f0 = first[todo[0]]
        grp = [j for j in todo if first[j] <= f0 + REQUERY_WINDOW]
        q = max(first[j] for j in grp)
        grp = [j for j in grp if ok[q, j]] or [todo[0]]
        q = max(first[j] for j in grp)
        plan.append((q, grp))
        for j in grp:
            ev[:q, j] = False
        todo = [j for j in todo if j not in grp]
    return plan, ev


def requery_keypoints(models: Models, tracker: str, frames: np.ndarray, gt: dict, plan, res: tuple,
                      n_kp: int, cache: Path | None = None) -> tuple:
    """Tracker output ``res`` (tracks, visible) with the planned keypoint columns re-tracked from their
    start frame (NaN / not visible before it)."""
    tracks, visible = np.array(res[0], np.float32, copy=True), np.array(res[1], bool, copy=True)
    if not plan:
        return tracks, visible
    if cache is not None and cache.exists():
        z = np.load(cache)
        tracks[:, :n_kp], visible[:, :n_kp] = z["kp"], z["kpv"]
        return tracks, visible
    tr = models.get(tracker)
    for q, js in plan:
        tracks[:q, js], visible[:q, js] = np.nan, False
        if tr is None or len(frames) - q < 2:
            tracks[q:, js], visible[q:, js] = np.nan, False
            continue
        r = tr.track(frames[q:], gt["keypoints"][q, js].astype(np.float32))
        tracks[q:, js], visible[q:, js] = r.tracks, r.visible
    if cache is not None:
        save_npz(cache, kp=tracks[:, :n_kp], kpv=visible[:, :n_kp])
    return tracks, visible


@contextlib.contextmanager
def guard(timings: dict, name: str):
    """A failing component leaves its keys unset instead of dropping the whole generation."""
    try:
        yield
    except Exception as e:
        timings.setdefault("errors", {})[name] = f"{type(e).__name__}: {e}"[:500]
        print(f"[w1] {name} failed\n{traceback.format_exc()}", flush=True)


OBJ_PROMPT_ID = 1


def gt_instance_prompts(gt: dict) -> dict[int, dict]:
    """SAM 2.1 instance prompt from GT: the manipulated object / articulated part from its first
    non-empty projected GT mask (no text). Fingertip prompts are not used: SAM 2.1 finger masks
    failed the gripper-state validation (balanced acc ~0.5, see docs/evaluation_protocol.md)."""
    prompts: dict[int, dict] = {}
    om = gt.get("object_mask")
    if om is not None and om.reshape(len(om), -1).any():
        f0 = int(np.argmax(om.reshape(len(om), -1).any(1)))
        prompts[OBJ_PROMPT_ID] = {"frame": f0, "mask": om[f0].astype(bool)}
    return prompts


SWAP_BOX_EXPAND = 1.2


def expand_box(box: np.ndarray, h: int, w: int, scale: float = SWAP_BOX_EXPAND) -> np.ndarray:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    hw, hh = (box[2] - box[0]) * scale / 2, (box[3] - box[1]) * scale / 2
    return np.array([max(0, cx - hw), max(0, cy - hh), min(w, cx + hw), min(h, cy + hh)], np.float32)


def swap_instance_prompts(seg3, gen_video: Path, gt: dict, object_text: str, t_: int, h: int, w: int,
                          timings: dict) -> dict[int, dict]:
    """Object family / strong: SAM 2.1 prompt for the NEW object on the generated video. SAM 3.1 box + text
    (``object_text``, source object bbox on its first GT frame expanded by 20%, best-IoU instance) gives the
    prompt mask; when that frame is empty, the SAM 3.1 text-only mask inside the expanded box on the first
    frame where it is non-empty. No prompt -> the new object counts as absent."""
    from manyworlds.bench.metrics.segment import mask_to_box_xyxy

    om = gt.get("object_mask")
    if om is None or not om.reshape(len(om), -1).any():
        return {}
    f0 = int(np.argmax(om.reshape(len(om), -1).any(1)))
    box = expand_box(mask_to_box_xyxy(om[f0]), h, w)
    m = seg3.segment_box(str(gen_video), box, t_, h, w, object_text, select="best", frame_idx=f0)
    if m[f0].any():
        timings["obj_swap_prompt"] = {"how": "sam3_box_text", "frame": f0, "text": object_text}
        return {OBJ_PROMPT_ID: {"frame": f0, "mask": m[f0]}}
    txt = seg3.segment_text(str(gen_video), object_text, t_, h, w)
    for t in range(f0, min(t_, len(om))):
        b = mask_to_box_xyxy(om[t])
        if b is None:
            continue
        x0, y0, x1, y1 = np.round(expand_box(b, h, w)).astype(int)
        keep = np.zeros((h, w), bool)
        keep[y0:y1, x0:x1] = True
        if (txt[t] & keep).any():
            timings["obj_swap_prompt"] = {"how": "sam3_text_in_box", "frame": t, "text": object_text}
            return {OBJ_PROMPT_ID: {"frame": t, "mask": txt[t] & keep}}
    timings["obj_swap_prompt"] = {"how": "none", "frame": None, "text": object_text}
    return {}


def sam_instances(seg2, frames: np.ndarray, prompts: dict, cache: Path | None) -> dict[int, np.ndarray]:
    w = frames.shape[2]
    if cache is not None and cache.exists():
        z = np.load(cache)
        return {int(k): np.unpackbits(z[k], axis=-1, count=w).astype(bool) for k in z.files}
    masks = seg2.segment(frames, prompts)
    if cache is not None:
        save_npz(cache, **{str(k): np.packbits(v, axis=-1) for k, v in masks.items()})
    return masks


def silhouette_gripper(gt: dict, source_dir: Path | None, gen_kp: np.ndarray | None, gen_robot: np.ndarray | None,
                       pred_obj_mask, src_obj, timings: dict) -> dict:
    """Gripper keys + contact F1 from the silhouette probe (SAM 3.1 robot mask on the generated video,
    GT robot mask on the source), for embodiments that passed validation; others stay None.
    GT closed is read from finger qpos."""
    from manyworlds.bench.metrics import gripper_state as G

    if source_dir is None or not (source_dir / "source.json").exists() or gen_robot is None or gen_kp is None:
        timings["gripper_null_reason"] = "no source dir / SAM 3.1 robot mask / tracker"
        return {}
    probe = G.SilhouetteProbe.load(Path(os.environ.get("UBENCH_GRIPPER_PROBE", G.SIL_PROBE_PATH)))
    t_ = len(gt["robot_mask"])
    embs = G.arm_embodiments(source_dir.name)
    ap = gt["gripper_aperture_m"].reshape(len(gt["gripper_aperture_m"]), -1)
    closed = np.stack([G.closed_from_aperture(ap[:, c], embs[c]) for c in range(ap.shape[1])], 1)
    n_arm = ap.shape[1]
    gen_o, src_o = [np.full(t_, np.nan)] * n_arm, [np.full(t_, np.nan)] * n_arm
    gen_m, src_m = [np.full((t_, 2), np.nan)] * n_arm, [np.full((t_, 2), np.nan)] * n_arm
    used = []
    for a in G.source_arms(source_dir):
        if a.embodiment not in G.PASSING_EMBODIMENTS:
            continue
        u = G.arm_usable(a)
        c_gen = G.tracked_centers(a, gt["keypoints"], gen_kp)
        gen_o[a.column] = _pad(G.silhouette_openness(probe, gen_robot, c_gen, a.size, u), t_)
        src_o[a.column] = _pad(G.silhouette_openness(probe, gt["robot_mask"], a.center, a.size, u), t_)
        gen_m[a.column], src_m[a.column] = _pad(c_gen, t_), _pad(a.center, t_)
        used.append(f"{a.column}:{a.embodiment}")
    if not used:
        timings["gripper_null_reason"] = f"no validated gripper reader for {sorted(set(embs))}"
        return {}
    fs = P.openness_scores(dict(gt, gripper_closed=closed), gen_o, src_o, gen_m, src_m, pred_obj_mask, src_obj)
    timings["gripper_separability"] = fs.pop("separability")
    timings[P.CONTACT_F1_GRIPPER] = fs.pop(P.CONTACT_F1_GRIPPER)
    timings["gripper_arms"] = used
    return fs


def _pad(x: np.ndarray, t_: int) -> np.ndarray:
    x = np.asarray(x, float)[:t_]
    if len(x) < t_:
        x = np.concatenate([x, np.full((t_ - len(x),) + x.shape[1:], np.nan)])
    return x


def score_one(models: Models, args, gt: dict, gen: np.ndarray, src: np.ndarray, gen_video: Path,
              family: str | None, question: str | None, camera_moving: bool, src_cache: Path | None,
              timings: dict, src_video: Path | None = None, fps: float | None = None,
              gripper_skip: bool = False, object_text: str | None = None) -> dict[str, float | None]:
    """object_text: new object name for the object family / strong (category swap); the generated video's
    object is then segmented from it (swap_instance_prompts) and scored with the swap metrics."""
    t_, h, w = len(src), src.shape[1], src.shape[2]
    out: dict[str, float | None] = {}

    obj_mask_pred = src_obj = robot_box = robot_text = None
    gen_pts = src_pts = gen_kp = None
    if not args.skip_seg and "robot_mask" in gt:
        # the SAM 3.1 robot masks feed report-only keys (robot IoU, gripper silhouette); gate_only skips them
        seg = None if getattr(args, "gate_only", False) else models.get("sam3")
        if seg is not None:
          with guard(timings, "sam3"):
            t0 = time.time()
            from manyworlds.bench.metrics.segment import ROBOT_BOX_TEXT, ROBOT_TEXT, mask_to_box_xyxy

            box = mask_to_box_xyxy(gt["robot_mask"][0])
            if box is not None:
                robot_box = seg.segment_box(str(gen_video), box, t_, h, w, ROBOT_BOX_TEXT, select="union")
            robot_text = seg.segment_text(str(gen_video), args.robot_text or ROBOT_TEXT, t_, h, w)
            timings["sam3"] = round(time.time() - t0, 2)
        prompts = gt_instance_prompts(gt)
        seg2 = models.get("sam2") if prompts else None
        if seg2 is not None:
          with guard(timings, "sam2"):
            t0 = time.time()
            pcache = None if src_cache is None else src_cache.with_name(f"{src_cache.stem}.sam2_inst.npz")
            src_pts = sam_instances(seg2, src, prompts, pcache)
            if object_text:
                seg3 = models.get("sam3")
                gprompts = {} if seg3 is None else swap_instance_prompts(seg3, gen_video, gt, object_text, t_, h, w,
                                                                         timings)
                gen_pts = sam_instances(seg2, gen, gprompts, None) if gprompts else {}
                obj_mask_pred = gen_pts.get(OBJ_PROMPT_ID, np.zeros((t_, h, w), bool))
            else:
                gen_pts = src_pts if gen is src else sam_instances(seg2, gen, prompts, None)
                obj_mask_pred = gen_pts.get(OBJ_PROMPT_ID)
            src_obj = src_pts.get(OBJ_PROMPT_ID)
            timings["sam2"] = round(time.time() - t0, 2)
    if "robot_mask" in gt:
        if object_text:
            out.update(P.segment_scores(gt, robot_box, robot_text, obj_mask_pred, object_swap=True))
        else:
            out.update(P.segment_scores(gt, robot_box, robot_text, obj_mask_pred))

    if "keypoints" in gt and getattr(args, "skip_tracker", False):
        timings["tracker_skipped"] = True
    elif "keypoints" in gt:
        layout = P.build_queries(gt, camera_moving)
        plan, ev = first_visible_plan(gt)
        gt_ev = dict(gt, keypoint_visible=ev)
        n_kp = len(layout.keypoints)
        timings["kp_requery"] = [[q, len(js)] for q, js in plan]
        runs = [(args.tracker, "")] + ([("tapnextpp", M.RETEST_SUFFIX)] if args.retest else [])
        for tracker, suffix in runs:
            with guard(timings, tracker):
                t0 = time.time()
                s = track_video(models, tracker, src, layout,
                                None if src_cache is None else src_cache.with_name(f"{src_cache.stem}.{tracker}.npz"))
                if s is not None:
                    s = requery_keypoints(models, tracker, src, gt, plan, s, n_kp, None if src_cache is None
                                          else src_cache.with_name(f"{src_cache.stem}.{tracker}.kpfirst.npz"))
                g = s if gen is src else track_video(models, tracker, gen, layout)
                if g is not None and gen is not src:
                    g = requery_keypoints(models, tracker, gen, gt, plan, g, n_kp)
                if g is not None and not suffix:
                    gen_kp = layout.split(g[0])[0]
                if g is not None:
                    ckp = layout.split(g[0])[0]
                    sckp = None if s is None else layout.split(s[0])[0]
                    ts = P.tracker_scores(gt_ev, layout, g[0], g[1], None if s is None else s[0], obj_mask_pred,
                                          camera_moving, fps=fps, contact_kp=ckp, src_obj_mask=src_obj,
                                          src_contact_kp=sckp, gripper_skip=gripper_skip)
                    out.update({k + suffix: v for k, v in ts.items()})
                    if s is not None:
                        ceil = P.pck_metrics(layout.split(s[0])[0], gt_ev["keypoints"], gt_ev["keypoint_visible"],
                                             P.gt_diagonal(gt))
                        timings[f"pck_ceiling{suffix}"] = {k: round(v, 4) for k, v in ceil.items() if v is not None}
                    timings[tracker] = round(time.time() - t0, 2)
        timings["gripper_source"] = "tracker"
        if gripper_skip:
            timings["gripper_null_reason"] = "source.extra.gripper_diagnostics_skip"
        with guard(timings, "gripper"):
          if not gripper_skip:
            fs = silhouette_gripper(gt, None if src_video is None else src_video.parent, gen_kp, robot_box,
                                    obj_mask_pred, src_obj, timings)
            if fs.get(M.GRIPPER_PHASE_ACC) is not None:
                timings["gripper_source"] = "silhouette_probe"
            out.update(fs)

    if family and not args.skip_dreamsim and "robot_mask" in gt:
        ds = models.get("dreamsim")
        if ds is not None:
          with guard(timings, "dreamsim"):
            t0 = time.time()
            if family == "object":
                region = X.region_mask(family, gt["robot_mask"], gt.get("object_mask"), gen_object_mask=obj_mask_pred)
                out.update(X.q_str(gen, src, region, ds, max_frames=args.qstr_frames))
                outside = X.q_str(gen, src, ~region, ds, max_frames=args.qstr_frames)[X.Q_STR]
                out[M.Q_STR_OUTSIDE_OBJ] = outside if region.any() else None
            else:
                region = X.region_mask(family, gt["robot_mask"], gt.get("object_mask"))
                out.update(X.q_str(gen, src, region, ds, max_frames=args.qstr_frames))
            timings["dreamsim"] = round(time.time() - t0, 2)

    if not args.skip_vlm:
        vlm = models.get("vlm")
        if vlm is not None:
          with guard(timings, "vlm"):
            t0 = time.time()
            extra_probs = {}
            if question:
                pg, ps = vlm.fidelity(gen, src, question)
                out.update(X.q_fid(pg, ps))
                extra_probs.update({"p_yes_gen": pg, "p_yes_src": ps})
            flags, probs = vlm.failure_flags(gen)
            out.update(flags)
            extra_probs.update({f"p_{k}": v for k, v in probs.items()})
            if object_text:
                from manyworlds.bench.metrics.vlm_judge import FIDELITY_PREFIX, OBJECT_IDENTITY_QUESTION

                p = vlm.p_yes(gen, FIDELITY_PREFIX + OBJECT_IDENTITY_QUESTION)
                out[M.VLM_OBJ_IDENTITY_CHANGE] = None if p is None else int(p > 0.5)
                extra_probs[f"p_{M.VLM_OBJ_IDENTITY_CHANGE}"] = p
            timings["vlm"] = round(time.time() - t0, 2)
            timings["vlm_probs"] = extra_probs
    return out


def merge_score(path: Path, rec: ScoreRecord) -> None:
    # scripts/dataset_verify.py merges its keys into the same file under the same lock
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if path.exists():
            old = json.loads(path.read_text())
            old_metrics = {k: v for k, v in old.get("metrics", {}).items() if k not in M.W1_KEYS}
            rec.metrics = {**old_metrics, **rec.metrics}
            rec.extra = {**old.get("extra", {}), **rec.extra}
            rec.usable = old.get("usable", rec.usable)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(asdict(rec), indent=2, ensure_ascii=False))
        tmp.replace(path)
        fcntl.flock(lk, fcntl.LOCK_UN)


def source_policy(extra: dict) -> dict:
    """How W1 scores one source, from ``SourceRecord.extra`` (W8 pseudo-GT flags on real sources).

    Real (pseudo-GT) sources: per-key acceptance only (the ``good`` quality flag is not used; its precision
    on sim validation is 8%), PCK gated at 0.05 D, object-derived keys (contact, presence, ...) scored
    only when the pseudo-GT object key was accepted."""
    pg = extra.get("pseudo_gt") or {}
    real = pg.get("gt_source") == "pseudo"
    keys = set(pg.get("keys") or [])
    return {"real": real,
            "exclude": extra.get("preservation_exclude") or None,
            "gripper_skip": bool(extra.get("gripper_diagnostics_skip")),
            "object_key_accepted": (not real) or "object_mask" in keys,
            "pck_gate_key": M.PCK_MAIN_REAL if real else M.PCK_MAIN,
            "gate_keys": list(M.gate_keys(real)),
            "pseudo_gt_quality": pg.get("quality") if real else None}


def source_coverage(root: Path) -> dict:
    """Source-level W1 coverage: sources excluded by ``extra.preservation_exclude`` are not covered."""
    per = {}
    for f in sorted((root / "sources").glob("*/source.json")):
        r = json.loads(f.read_text())
        per[r["source_id"]] = (r["domain"], source_policy(r.get("extra") or {}))
    out: dict = {"by_domain": {}}
    for kind in ("real", "sim"):
        sel = {s: v for s, v in per.items() if v[1]["real"] == (kind == "real")}
        cov = [s for s, (_, p) in sel.items() if not p["exclude"]]
        out[kind] = {"sources": len(sel), "covered": len(cov),
                     "not_covered": {s: p["exclude"] for s, (_, p) in sel.items() if p["exclude"]}}
        if kind == "real":
            out[kind].update(
                object_key_accepted=sum(per[s][1]["object_key_accepted"] for s in sel),
                object_key_accepted_covered=sum(per[s][1]["object_key_accepted"] for s in cov),
                gripper_diagnostics_skip=sum(p["gripper_skip"] for _, p in sel.values()),
                pck_gate_key=M.PCK_MAIN_REAL)
    for s, (d, p) in per.items():
        e = out["by_domain"].setdefault(d, {"sources": 0, "covered": 0, "object_key_accepted": 0})
        e["sources"] += 1
        e["covered"] += not p["exclude"]
        e["object_key_accepted"] += p["object_key_accepted"] and not p["exclude"]
    return out


def write_coverage(root: Path, model: str | None, cells: dict | None) -> Path:
    cov = source_coverage(root)
    if cells is not None:
        cov["cells"] = cells
    path = root / "cache" / "w1" / "coverage" / f"{model or '_sources'}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cov, indent=1))
    r = cov["real"]
    print(f"[w1] coverage real {r['covered']}/{r['sources']} (object key accepted {r['object_key_accepted_covered']}/"
          f"{r['covered']}), sim {cov['sim']['covered']}/{cov['sim']['sources']} -> {path}", flush=True)
    return path


def unit_request(g: GenerationRecord, requests: dict) -> EditRequest:
    """Dataset units carry their own (per-source) request in ``extra`` (family, variant, fidelity_question);
    bench units share one global request per ``request_id``."""
    gx = g.extra or {}
    if "family" in gx and "variant" in gx:
        return EditRequest(request_id=g.request_id, family=gx["family"], strength=gx["variant"], text="",
                           fidelity_question=gx.get("fidelity_question", ""))
    return requests[g.request_id]


def fidelity_question(g: GenerationRecord, req: EditRequest) -> str | None:
    # reference videos carry their own question (their edit parameters differ from the request's)
    gx = g.extra or {}
    return gx["fidelity_question"] if "fidelity_question" in gx else req.fidelity_question


def load_pair(root: Path, model: str, key: str, g: GenerationRecord, gpath: Path, srec: SourceRecord, pol: dict):
    src = read_video(srec.video_path)
    gt = load_gt(srec.gt_path, srec.height, srec.width)
    if not pol["object_key_accepted"]:
        gt = {k: v for k, v in gt.items() if k not in M.OBJECT_GT_KEYS}
    vb = valid_box(gpath.parent, srec.height, srec.width)
    src_cache = root / "cache" / "w1" / "sources" / f"{g.source_id}.npz"
    if vb is None:
        gen, info = align_to_source(read_video(g.output_path), len(src), srec.height, srec.width)
        gen_video = Path(g.output_path)
    else:
        (x0, y0, x1, y1) = vb[1]
        src, gt = src[:, y0:y1, x0:x1], crop_gt(gt, vb[1])
        gen, info = align_to_source(read_video(vb[0])[:, y0:y1, x0:x1], len(src), y1 - y0, x1 - x0)
        info.update(valid_box=vb[1], video="output_canonical.mp4")
        src_cache = src_cache.with_name(f"{g.source_id}.box{x0}_{y0}_{x1}_{y1}.npz")
    if vb is not None or info["gen_frames"] != len(src) or tuple(info["gen_hw"]) != (srec.height, srec.width):
        gen_video = write_video(gen, root / "cache" / "w1" / model / key / "aligned.mp4", srec.fps)
    return src, gt, gen, gen_video, info, src_cache, vb


def update_unchanged(models: Models, root: Path, model: str, key: str, g: GenerationRecord, gpath: Path,
                     sdir: Path, pol: dict, requests: dict, old_rec: dict, out_path: Path, cells: dict) -> bool:
    """Bring an older-revision record up to SCORER_REV without the full re-score when its source has no
    late-entering keypoints: only Q_fid is recomputed, and only if the fidelity question changed.
    Returns False when a full re-score is needed."""
    srec = SourceRecord(**json.loads((sdir / "source.json").read_text()))
    if first_visible_plan(load_gt(srec.gt_path, srec.height, srec.width))[0]:
        return False
    req = unit_request(g, requests)
    w1 = old_rec["extra"]["w1"]
    question = fidelity_question(g, req)
    metrics, timings = old_rec["metrics"], w1.setdefault("timings", {})
    if question != w1.get("question", req.fidelity_question):
        probs = timings.setdefault("vlm_probs", {})
        metrics.pop(X.Q_FID, None)
        probs.pop("p_yes_gen", None)
        probs.pop("p_yes_src", None)
        if question:
            vlm = models.get("vlm")
            if vlm is None:
                return False
            src, _, gen, *_ = load_pair(root, model, key, g, gpath, srec, pol)
            pg, ps = vlm.fidelity(gen, src, question)
            metrics.update(X.q_fid(pg, ps))
            probs.update({"p_yes_gen": pg, "p_yes_src": ps})
        cells["qfid_only"] = cells.get("qfid_only", 0) + 1
    else:
        cells["rev_stamped"] = cells.get("rev_stamped", 0) + 1
    w1.update(scorer_rev=SCORER_REV, question=question)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(old_rec, indent=2, ensure_ascii=False))
    tmp.replace(out_path)
    return True


def run_model(args) -> int:
    root = Path(args.bench_root)
    gen_dir = root / "generations" / args.model
    req_file = root / "requests.jsonl"
    requests = {r.request_id: r for r in read_jsonl(req_file, EditRequest)} if req_file.exists() else {}
    models = Models(args)
    if args.units_file:
        want = [x.strip() for x in Path(args.units_file).read_text().splitlines() if x.strip()]
        todo = sorted(p for p in (gen_dir / u / "generation.json" for u in want) if p.exists())
    else:
        todo = sorted(gen_dir.glob("*/generation.json"))
    todo = todo[: args.limit or None][args.shard :: args.nshard]
    if args.reverse:
        todo = todo[::-1]
    n_ok = 0
    cells = {"generations": len(todo), "scored": 0, "not_covered_excluded": 0, "failed": 0, "skipped_existing": 0}
    for gpath in todo:
        g = GenerationRecord(**json.loads(gpath.read_text()))
        key = f"{g.source_id}__{g.request_id}"
        out_path = root / "scores" / args.model / f"{key}.json"
        if g.status != "ok":
            continue
        sdir = root / "sources" / g.source_id
        sjson = json.loads((sdir / "source.json").read_text())
        pol = source_policy(sjson.get("extra") or {})
        if pol["exclude"]:
            cells["not_covered_excluded"] += 1
            continue
        if out_path.exists() and not args.overwrite:
            old_rec = json.loads(out_path.read_text())
            old = old_rec.get("metrics", {})
            w1 = (old_rec.get("extra") or {}).get("w1") or {}
            errs = w1.get("timings", {}).get("errors")
            vb_now = valid_box(gpath.parent, sjson["height"], sjson["width"])
            box_ok = (vb_now[1] if vb_now else None) == w1.get("align", {}).get("valid_box")
            if any(k in old for k in M.W1_KEYS) and not errs and box_ok:
                if w1.get("scorer_rev") == SCORER_REV:
                    cells["skipped_existing"] += 1
                    continue
                if update_unchanged(models, root, args.model, key, g, gpath, sdir, pol, requests, old_rec, out_path, cells):
                    continue
        t_unit = time.time()
        try:
            srec = SourceRecord(**json.loads((sdir / "source.json").read_text()))
            req = unit_request(g, requests)
            src, gt, gen, gen_video, info, src_cache, vb = load_pair(root, args.model, key, g, gpath, srec, pol)
            timings: dict = {}
            # silhouette gripper reads arm centres in full-frame source coordinates, so it is skipped when cropped
            question = fidelity_question(g, req)
            object_text = (g.extra or {}).get("new_object") if (req.family, req.strength) == ("object", "strong") else None
            metrics = score_one(models, args, gt, gen, src, gen_video, req.family, question,
                                srec.camera_moving, src_cache, timings,
                                src_video=Path(srec.video_path) if vb is None else None, fps=srec.fps,
                                gripper_skip=pol["gripper_skip"], object_text=object_text)
            timings["unit_s"] = round(time.time() - t_unit, 2)
            rec = ScoreRecord(args.model, g.source_id, g.request_id, metrics,
                              extra={"w1": {"scorer_rev": SCORER_REV, "question": question,
                                            "align": info, "timings": timings, "skipped": dict(models.skipped),
                                            "tracker": args.tracker,
                                            "source_policy": {**{k: v for k, v in pol.items() if k != "exclude"},
                                                              "gate_keys": list(M.gate_keys(pol["real"], req.family,
                                                                                            req.strength))},
                                            **({"object_text": object_text} if object_text else {})}})
            merge_score(out_path, rec)
            n_ok += 1
            print(f"[w1] {args.model} {key} ok", flush=True)
        except Exception:
            cells["failed"] += 1
            print(f"[w1] {args.model} {key} FAILED\n{traceback.format_exc()}", flush=True)
    cells["scored"] = n_ok
    print(f"[w1] scored {n_ok}/{len(todo)}", flush=True)
    write_coverage(root, args.model if args.nshard == 1 else f"{args.model}.shard{args.shard}of{args.nshard}", cells)
    return 0


def run_smoke(args) -> int:
    src = read_video(args.smoke_video)
    t_, h, w = src.shape[:3]
    gt = load_gt(args.smoke_gt, h, w)
    for k in MASK_KEYS:
        if k in gt and len(gt[k]) != t_:
            idx = np.round(np.linspace(0, len(gt[k]) - 1, t_)).astype(int)
            gt[k] = gt[k][idx]
    models = Models(args)
    timings: dict = {}
    metrics = score_one(models, args, gt, src, src, Path(args.smoke_video), args.smoke_family,
                        args.smoke_question, args.smoke_camera_moving,
                        BENCH_OUT / "cache" / "w1" / "smoke" / f"{Path(args.smoke_gt).parent.name}.npz", timings,
                        src_video=Path(args.smoke_video), fps=video_fps(args.smoke_video))
    report = {"video": args.smoke_video, "gt": args.smoke_gt, "gt_keys": sorted(gt), "frames": t_, "hw": [h, w],
              "metrics": metrics, "timings": timings, "skipped": models.skipped}
    text = json.dumps(report, indent=2, ensure_ascii=False, default=float)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--bench-root", default=str(BENCH_OUT))
    ap.add_argument("--tracker", default="cowtracker", choices=["cowtracker", "tapnextpp"])
    ap.add_argument("--retest", action="store_true", help="also write TAPNext++ keys with the @tapnextpp suffix")
    ap.add_argument("--vlm-url", default=None, help="OpenAI-compatible base URL (default $UBENCH_VLM_URL)")
    ap.add_argument("--robot-text", default=None)
    ap.add_argument("--qstr-frames", type=int, default=None, help="subsample frames for DreamSim (default all)")
    ap.add_argument("--skip-seg", action="store_true")
    ap.add_argument("--gate-only", action="store_true",
                    help="skip the SAM 3.1 robot masks (report-only keys); gate keys and object swaps unchanged")
    ap.add_argument("--skip-tracker", action="store_true",
                    help="no keypoint tracker (pck / contact / gripper keys unset, timings.tracker_skipped): gate v8 "
                         "takes the motion check from motion_v8_track.py; units that fall back to the pck check are "
                         "re-scored with --units-file ... --overwrite")
    ap.add_argument("--units-file", default=None, help="only these units (one <source>__<request> per line)")
    ap.add_argument("--gpu-label", default="", help="unused; makes the GPU index visible to pgrep")
    ap.add_argument("--skip-dreamsim", action="store_true")
    ap.add_argument("--skip-vlm", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--reverse", action="store_true",
                    help="walk the shard back to front: a helper meets the forward worker of the same shard midway")
    ap.add_argument("--smoke-video")
    ap.add_argument("--smoke-gt")
    ap.add_argument("--smoke-family", default=None)
    ap.add_argument("--smoke-question", default=None)
    ap.add_argument("--smoke-camera-moving", action="store_true")
    ap.add_argument("--smoke-object", default=None, help="ignored: objects are prompted from the GT part mask (SAM 2.1)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--coverage-only", action="store_true", help="write source-level coverage (CPU) and exit")
    args = ap.parse_args()
    if args.coverage_only:
        write_coverage(Path(args.bench_root), args.model, None)
        return 0
    if args.smoke_video:
        return run_smoke(args)
    if not args.model:
        ap.error("--model is required unless --smoke-video is given")
    return run_model(args)


if __name__ == "__main__":
    raise SystemExit(main())
