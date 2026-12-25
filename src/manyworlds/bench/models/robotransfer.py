"""RoboTransfer adapter (HorizonRobotics, SVD-based; env ubench-robotransfer).

Public interface: one reference image + per-frame metric depth and surface normal
for 3 views tiled horizontally (384x640 each), 30 frames per independent chunk,
no text. A single-view source is packed by replicating it into all 3 slots and
the middle slot is returned.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from manyworlds.bench.schema import EditRequest, SourceRecord

from .base import Generator, MissingInput, Unsupported, find_control


class RoboTransferGenerator(Generator):
    tracks = ("source_video", "source_video_ref")
    backend = "robotransfer"

    def check(self, source: SourceRecord, request: EditRequest) -> None:
        super().check(source, request)
        if self.cfg.get("reference_image") == "request":
            if self.track == "source_video":
                raise Unsupported("RoboTransfer has no text input; the source_video track is text-only")
            if not request.reference_images:
                raise Unsupported("RoboTransfer has no text input; this request carries no reference image")

    def prepare(self, source: SourceRecord, request: EditRequest, out_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        depth, dprov = find_control(source, "depth_m")
        normal, nprov = find_control(source, "normal")
        if depth is None or normal is None:
            raise MissingInput(f"{source.source_id}: RoboTransfer needs metric depth (controls/depth_m.npz) and normals "
                               "(controls/normal.mp4); estimator path (Video-Depth-Anything + Lotus) not wired in v1")
        ref, rprov = self.reference_image(source, request)
        c = self.cfg
        h, w = c["view_hw"]
        job = {
            "depth_m": depth, "normal": normal, "reference_image": ref, "view_packing": c["view_packing"],
            "view_hw": [h, w], "chunk_len": int(c["chunk_len"]), "steps": int(c["steps"]),
            "min_guidance_scale": float(c["min_guidance_scale"]), "max_guidance_scale": float(c["max_guidance_scale"]),
            "seed": int(c["seed"]), "num_frames": source.num_frames, "fps": source.fps,
            "out": str((out_dir / "output.mp4").resolve()),
        }
        fields = {
            "prompt": "",
            "inputs": {"controls": {"depth_m": {"path": depth, "provenance": dprov}, "normal": {"path": normal, "provenance": nprov}},
                       "reference_image": ref, "reference_image_provenance": rprov, "text": None},
            "extra": {"checkpoint": "HorizonRobotics/RoboTransfer", "resolution": [h, w], "view_packing": c["view_packing"],
                      "frames": source.num_frames, "fps": source.fps, "steps": int(c["steps"]),
                      "frame_indices": list(range(source.num_frames)), "frame_policy": "chunk",
                      "chunk_len": int(c["chunk_len"]), "text_used": False,
                      "geometry": {"mode": "full", "note": "whole source frame stretched to the fixed 640x384 view"}},
        }
        return job, fields


class RoboTransferBackend:
    checkpoint = "HorizonRobotics/RoboTransfer"

    def __init__(self) -> None:
        import torch
        from robotransfer import RoboTransferPipeline

        from manyworlds.bench.paths import resolve

        self.pipe = RoboTransferPipeline.from_pretrained(str(resolve("generators", "robotransfer")),
                                                         torch_dtype=torch.bfloat16, trust_remote_code=True)
        self.pipe.to("cuda")

    def run(self, job: dict[str, Any]) -> dict[str, Any]:
        import numpy as np
        import torch
        from PIL import Image

        from .media import load_image, read_frames, write_video

        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        h, w = job["view_hw"]
        depth = np.load(job["depth_m"])["depth_m"].astype(np.float32)                # (T, H, W) metres
        normal = np.stack([np.asarray(f, dtype=np.float32) / 255.0 for f in read_frames(job["normal"], size=(w, h))])
        depth = np.stack([np.asarray(Image.fromarray(d).resize((w, h), Image.Resampling.NEAREST)) for d in depth])
        n = min(len(depth), len(normal), int(job["num_frames"]))
        ref = load_image(job["reference_image"], (w, h))
        ref3 = Image.new("RGB", (3 * w, h))
        for k in range(3):
            ref3.paste(ref, (k * w, 0))
        gen = torch.Generator(device="cuda").manual_seed(int(job["seed"]))
        L = int(job["chunk_len"])
        out_frames = []
        for s in range(0, n, L):
            e = min(s + L, n)
            idx = list(range(s, e)) + [e - 1] * (L - (e - s))        # pad the tail chunk by repeating the last frame
            d = np.concatenate([depth[idx]] * 3, axis=2)             # replicate3 view packing
            nm = np.concatenate([normal[idx]] * 3, axis=2)
            d_pt = torch.from_numpy(d).unsqueeze(1).clip(min=0.1, max=2.0)
            n_pt = 2 * torch.from_numpy(nm).permute(0, 3, 1, 2) - 1
            frames = self.pipe(image=ref3, depth_guider_images=d_pt, normal_guider_images=n_pt,
                               min_guidance_scale=job["min_guidance_scale"], max_guidance_scale=job["max_guidance_scale"],
                               height=h, width=3 * w, num_frames=L, num_inference_steps=job["steps"],
                               decode_chunk_size=1, generator=gen).frames[0]
            out_frames += [f.crop((w, 0, 2 * w, h)) for f in frames[: e - s]]
        write_video(out_frames, job["out"], job["fps"])
        return {"elapsed_sec": round(time.time() - t0, 1), "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2),
                "checkpoint": self.checkpoint, "frames": len(out_frames), "height": h, "width": w,
                "gpu_name": torch.cuda.get_device_name()}
