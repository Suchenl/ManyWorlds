"""Text-prompted robot segmentation (Grounding-DINO box -> SAM2 mask).

Detection is run independently on every generated frame from the text prompt
alone, so the evaluator never sees where the reference robot is.
"""
from __future__ import annotations
import os

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

GDINO_DEFAULT = os.path.expandvars("${MANYWORLDS_MODELS}/grounding-dino-base")
SAM2_DEFAULT = os.path.expandvars("${MANYWORLDS_MODELS}/sam2.1-hiera-large")


@dataclass
class SegmenterConfig:
    # Chosen on real RoboCasa source videos only (scripts/calibrate_robot_segmenter.py);
    # adding a separate "gripper" phrase roughly halves IoU.
    text: str = "robotic arm."
    box_threshold: float = 0.25
    text_threshold: float = 0.20
    max_boxes: int = 6
    batch_size: int = 16


class GroundedSam2:
    def __init__(self, cfg: SegmenterConfig | None = None, *, gdino: str = GDINO_DEFAULT,
                 sam2: str = SAM2_DEFAULT, device: str = "cuda"):
        from transformers import (
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
            Sam2Model,
            Sam2Processor,
        )

        self.cfg = cfg or SegmenterConfig()
        self.device = device
        self.det_proc = AutoProcessor.from_pretrained(gdino)
        self.det = AutoModelForZeroShotObjectDetection.from_pretrained(gdino).to(device).eval()
        self.sam_proc = Sam2Processor.from_pretrained(sam2)
        self.sam = Sam2Model.from_pretrained(sam2, torch_dtype=torch.bfloat16).to(device).eval()

    @torch.inference_mode()
    def _boxes(self, images: list[Image.Image]) -> list[list[list[float]]]:
        c = self.cfg
        inputs = self.det_proc(images=images, text=[c.text] * len(images), return_tensors="pt").to(self.device)
        out = self.det(**inputs)
        res = self.det_proc.post_process_grounded_object_detection(
            out,
            inputs.input_ids,
            threshold=c.box_threshold,
            text_threshold=c.text_threshold,
            target_sizes=[im.size[::-1] for im in images],
        )
        boxes = []
        for r in res:
            order = torch.argsort(r["scores"], descending=True)[: c.max_boxes]
            boxes.append(r["boxes"][order].tolist())
        return boxes

    @torch.inference_mode()
    def _masks(self, image: Image.Image, boxes: list[list[float]]) -> np.ndarray:
        h, w = image.size[1], image.size[0]
        if not boxes:
            return np.zeros((h, w), dtype=bool)
        inputs = self.sam_proc(images=image, input_boxes=[boxes], return_tensors="pt").to(self.device)
        out = self.sam(**{k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in inputs.items()},
                       multimask_output=False)
        masks = self.sam_proc.post_process_masks(out.pred_masks.float().cpu(), inputs["original_sizes"].cpu())[0]
        return masks.reshape(-1, h, w).any(0).numpy()

    def segment(self, frames: list[np.ndarray]) -> tuple[np.ndarray, list[int]]:
        """Return (T,H,W) bool masks and the number of detected boxes per frame."""
        images = [Image.fromarray(np.asarray(f, dtype=np.uint8)).convert("RGB") for f in frames]
        masks, counts = [], []
        for i in range(0, len(images), self.cfg.batch_size):
            chunk = images[i : i + self.cfg.batch_size]
            for im, bx in zip(chunk, self._boxes(chunk)):
                counts.append(len(bx))
                masks.append(self._masks(im, bx))
        return np.stack(masks), counts
