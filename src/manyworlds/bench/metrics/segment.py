"""SAM 3.1 video segmentation (box-prompt propagation and text concept prompts).

    seg = Sam3Segmenter()                                               # needs the ``sam3`` package + GPU
    masks = seg.segment_box("gen.mp4", box_xyxy, T, H, W, text="robot")  # (T, H, W) bool
    masks = seg.segment_text("gen.mp4", "robot arm", T, H, W)

In SAM 3.1 multiplex a box is a concept exemplar for the detector. A box-only prompt segments the prompt
frame but yields empty masks after propagation (verified 2026-09-28 on RoboCasa), and the multiplex model
supports neither ``add_mask`` nor point-only prompts, so the box prompt is always paired with a short
concept text. Look-alike instances are then filtered on the prompt frame: ``select="best"`` keeps the
single instance with the highest box IoU (manipulated object), ``select="union"`` keeps every instance
mostly inside the box (robot, which SAM may split into parts).
"""

from __future__ import annotations

import os
import sys

import numpy as np

CHECKPOINT_NAME = "sam3.1_multiplex.pt"
ROBOT_TEXT = "robot arm"
ROBOT_BOX_TEXT = "robot"
OBJECT_BOX_TEXT = "object"


def mask_to_box_xyxy(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def select_instances(masks: np.ndarray, ids: np.ndarray, box: np.ndarray, select: str,
                     inside_frac: float = 0.5, union_box_iou: float = 0.3) -> list[int]:
    """Pick instance ids on the prompt frame. masks (N, H, W) bool, box xyxy."""
    if len(ids) == 0:
        return []
    if select == "best":
        scores = [box_iou(b, box) if (b := mask_to_box_xyxy(m)) is not None else 0.0 for m in masks]
        k = int(np.argmax(scores))
        return [int(ids[k])] if scores[k] > 0 else []
    x0, y0, x1, y1 = np.round(box).astype(int)
    keep = []
    for m, i in zip(masks, ids):
        area = m.sum()
        if not area:
            continue
        inside = m[max(y0, 0):y1, max(x0, 0):x1].sum() / area
        if inside >= inside_frac or box_iou(mask_to_box_xyxy(m), box) >= union_box_iou:
            keep.append(int(i))
    return keep


def assemble(per_frame: dict[int, dict], num_frames: int, height: int, width: int,
             keep_ids: list[int] | None) -> np.ndarray:
    """Union of the kept instances per frame -> (T, H, W) bool; ``keep_ids=None`` keeps all."""
    out = np.zeros((num_frames, height, width), dtype=bool)
    for t, o in per_frame.items():
        if t >= num_frames:
            continue
        ids = np.asarray(o.get("out_obj_ids", []))
        ms = np.asarray(o.get("out_binary_masks", np.zeros((0, height, width), bool)))
        for i, m in zip(ids, ms):
            if keep_ids is None or int(i) in keep_ids:
                out[t] |= m.astype(bool)[:height, :width]
    return out


def assemble_linked(per_frame: dict[int, dict], num_frames: int, height: int, width: int, frame_idx: int,
                    keep_ids: list[int], min_iou: float = 0.1) -> np.ndarray:
    """Follow the prompt-frame selection through the video by mask overlap rather than object id.

    SAM 3.1 multiplex re-assigns object ids during propagation (observed: the prompt-frame id disappears
    after ~10 frames), so ids are only trusted on the prompt frame. Each later / earlier frame keeps the
    instances whose IoU with the previous selection is >= ``min_iou`` or that lie at least half inside it
    (robot parts); a frame with no match stays empty
    and the last selection remains the reference.
    """
    out = np.zeros((num_frames, height, width), dtype=bool)
    if frame_idx not in per_frame:
        return out
    out[frame_idx] = assemble({0: per_frame[frame_idx]}, 1, height, width, keep_ids)[0]
    for order in (range(frame_idx + 1, num_frames), range(frame_idx - 1, -1, -1)):
        ref = out[frame_idx]
        for t in order:
            o = per_frame.get(t, {})
            ms = np.asarray(o.get("out_binary_masks", np.zeros((0, height, width), bool))).astype(bool)
            for m in ms:
                m = m[:height, :width]
                area, inter = m.sum(), (m & ref).sum()
                if area and (inter / (m | ref).sum() >= min_iou or inter / area >= 0.5):
                    out[t] |= m
            if out[t].any():
                ref = out[t]
    return out


class Sam3Segmenter:
    def __init__(self, checkpoint: str | None = None, **build_kw):
        repo = os.environ.get("SAM3_REPO")
        if repo and repo not in sys.path:
            sys.path.insert(0, repo)
        from sam3.model_builder import build_sam3_multiplex_video_predictor

        if checkpoint is None:
            from ..paths import resolve

            checkpoint = str(resolve("metrics", "sam3_1") / CHECKPOINT_NAME)
        build_kw.setdefault("use_fa3", False)  # flash-attn 3 is not installed in the bench envs
        self.predictor = build_sam3_multiplex_video_predictor(checkpoint_path=checkpoint, **build_kw)
        _drop_unknown_kwargs(self.predictor.model, "init_state")

    def _run(self, video_path: str, prompt: dict, frame_idx: int = 0) -> tuple[dict[int, dict], dict]:
        p = self.predictor
        sid = p.handle_request({"type": "start_session", "resource_path": str(video_path)})["session_id"]
        try:
            first = p.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": frame_idx, **prompt})
            per_frame = {}
            for r in p.handle_stream_request({"type": "propagate_in_video", "session_id": sid}):
                per_frame[int(r["frame_index"])] = _to_numpy(r["outputs"])
        finally:
            p.handle_request({"type": "close_session", "session_id": sid})
        return per_frame, _to_numpy(first["outputs"])

    def segment_box(self, video_path: str, box_xyxy: np.ndarray, num_frames: int, height: int, width: int,
                    text: str, select: str = "union", frame_idx: int = 0) -> np.ndarray:
        x0, y0, x1, y1 = [float(v) for v in box_xyxy]
        rel = [[x0 / width, y0 / height, (x1 - x0) / width, (y1 - y0) / height]]
        prompt = {"text": text, "bounding_boxes": rel, "bounding_box_labels": [1]}
        per_frame, first = self._run(video_path, prompt, frame_idx)
        o = per_frame.get(frame_idx, {})
        if not len(o.get("out_obj_ids", [])) and len(first.get("out_obj_ids", [])):
            # propagation can drop the prompt-frame detections (seen on articulated parts)
            o = per_frame[frame_idx] = first
        keep = select_instances(np.asarray(o.get("out_binary_masks", np.zeros((0, height, width), bool))),
                                np.asarray(o.get("out_obj_ids", [])), np.asarray(box_xyxy, np.float32), select)
        return assemble_linked(per_frame, num_frames, height, width, frame_idx, keep)

    def segment_text(self, video_path: str, text: str, num_frames: int, height: int, width: int) -> np.ndarray:
        per_frame, _ = self._run(video_path, {"text": text})
        return assemble(per_frame, num_frames, height, width, None)


SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
SAM2_CHECKPOINT = os.path.expandvars("${MANYWORLDS_MODELS}/facebook/sam2.1-hiera-large/sam2.1_hiera_large.pt")


class Sam2PromptSegmenter:
    """SAM 2.1 video predictor for GT-derived instance prompts (first-frame part mask, fingertip points),
    which SAM 3.1 multiplex does not accept (point-only sessions return no masks, verified 2026-09-29).
    Checkpoint: ``$UBENCH_SAM2_CKPT`` or SAM2_CHECKPOINT; needs the ``sam2`` package + hydra-core."""

    def __init__(self, checkpoint: str | None = None, device: str = "cuda"):
        from sam2.build_sam import build_sam2_video_predictor

        checkpoint = checkpoint or os.environ.get("UBENCH_SAM2_CKPT", SAM2_CHECKPOINT)
        self.device = device
        self.predictor = build_sam2_video_predictor(SAM2_CONFIG, checkpoint, device=device)

    def segment(self, frames: np.ndarray, prompts: dict[int, dict]) -> dict[int, np.ndarray]:
        """frames (T, H, W, 3) uint8 RGB; prompts {obj_id: {"frame": f, "mask": (H, W) bool} or
        {"frame": f, "points": (N, 2) xy px, "labels": (N,)}}. Returns {obj_id: (T, H, W) bool}."""
        import tempfile

        import cv2
        import torch

        t_, h, w = frames.shape[:3]
        out = {i: np.zeros((t_, h, w), dtype=bool) for i in prompts}
        if not prompts:
            return out
        p = self.predictor
        with tempfile.TemporaryDirectory(prefix="w1_sam2_") as d, torch.inference_mode(), \
                torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device != "cpu"):
            for t, f in enumerate(frames):
                cv2.imwrite(os.path.join(d, f"{t:05d}.jpg"), f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            state = p.init_state(d, offload_video_to_cpu=True)
            for obj_id, q in prompts.items():
                if q.get("mask") is not None:
                    p.add_new_mask(state, int(q["frame"]), int(obj_id), np.asarray(q["mask"], bool))
                else:
                    p.add_new_points_or_box(state, int(q["frame"]), int(obj_id),
                                            points=np.asarray(q["points"], np.float32),
                                            labels=np.asarray(q["labels"], np.int32))
            start = min(int(q["frame"]) for q in prompts.values())
            for reverse in (False, True):
                if reverse and start == 0:
                    break
                for t, ids, logits in p.propagate_in_video(state, start_frame_idx=start, reverse=reverse):
                    for i, lg in zip(ids, logits):
                        if int(i) in out:
                            out[int(i)][t] = (lg[0] > 0).cpu().numpy()[:h, :w]
            p.reset_state(state)
        return out


def _drop_unknown_kwargs(obj, method: str) -> None:
    """sam3 (2026-09 main) start_session passes ``offload_state_to_cpu`` that the multiplex model's
    ``init_state`` does not accept; filter kwargs to the method's signature."""
    import inspect

    fn = getattr(obj, method)
    params = inspect.signature(fn).parameters
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return

    def wrapped(*a, **kw):
        return fn(*a, **{k: v for k, v in kw.items() if k in params})

    setattr(obj, method, wrapped)


def _to_numpy(outputs: dict) -> dict:
    res = {}
    for k, v in (outputs or {}).items():
        if hasattr(v, "detach"):
            v = v.detach().cpu().numpy()
        res[k] = v
    return res
