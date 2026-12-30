"""In-process MiniMax-H3 Ref2VA editing with the hooks the multi-view schemes need.

One ``EditJob`` = one target video. Conditions:
  <Picture 1..P>   optional reference images (e.g. first frame of the edited anchor view)
  <Video 1>        the target view's own source video (direct-edit condition, as in UniRobo-Bench h3_sv)
  <Video 2..>      optional extra clean reference videos (e.g. the edited anchor view)
Known-region conditioning (warp-and-inpaint), on a latent-resolution mask m (1 = known):
  mode="clean"     H3's native retake path: known tokens enter the DiT as clean (t=1) tokens and the
                   scheduler keeps them on the known trajectory; released after ``until`` of the steps.
  mode="replace"   RePaint-style: every token shares one timestep; after each step known latents are
                   overwritten with the known clip noised to the next sigma, until ``until``.
SDEdit: ``sdedit`` in (0, 1] starts from the init clip noised to that strength.
Jobs expose ``step`` so several views can be denoised in lockstep (latent fusion, scheme 4).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image

FLOW_SHIFT, AUDIO_SHIFT = 12.0, 3.0


def to_pil(frames) -> list[Image.Image]:
    return [f if isinstance(f, Image.Image) else Image.fromarray(np.asarray(f, np.uint8)) for f in frames]


@dataclass
class Known:
    frames: list                     # (T,H,W,3) uint8 composite clip (or, for shots, one clip per shot)
    mask: np.ndarray                 # (latent_t[*n_shots], H/32, W/32) float {0,1}, 1 = known token
    mode: str = "clean"              # clean | replace
    until: float = 1.0               # fraction of steps during which the constraint is applied


@dataclass
class EditJob:
    prompt: str
    source: list                     # target-view source frames (T,H,W,3); T = 17n + 5
    height: int
    width: int
    pictures: list = field(default_factory=list)
    extra_videos: list = field(default_factory=list)
    known: Known | None = None
    sdedit: float | None = None      # strength; init clip = sdedit_init or source
    sdedit_init: list | None = None
    seed: int = 42
    steps: int = 40
    noise: torch.Tensor | None = None   # optional shared initial video noise
    shots: list | None = None        # joint multi-shot: per-view source clips -> <Video 1..V>, target = V shots
    shot_gap: float = 1.0            # extra RoPE-t gap between consecutive target shots
    shot_pair: bool = False          # interleave <Video k>/[Shot k] in RoPE-t instead of refs-then-shots


class H3MV:
    def __init__(self, turbo: bool = False, cpu_offload: bool = False, pipe=None):
        from manyworlds.video_prior.h3_ref2va import TURBO_LORA_DEFAULT, load_pipeline

        self.turbo = turbo
        if pipe is not None:
            self.pipe, self.lora_audit, self.vram = pipe, None, None
        else:
            self.pipe, self.lora_audit, self.vram = load_pipeline(
                cpu_offload=cpu_offload, lora=str(TURBO_LORA_DEFAULT) if turbo else None)

    # ------------------------------------------------------------------ helpers
    @torch.no_grad()
    def encode(self, frames) -> torch.Tensor:
        pipe = self.pipe
        pipe.load_models_to_device(["video_vae"])
        x = pipe.preprocess_video(to_pil(frames), torch_dtype=torch.float32, min_value=0, device=pipe.device)
        return pipe.video_vae.encode_video(x, dtype=pipe.torch_dtype, tiled=True, tile_size=256,
                                           tile_overlap=64).to(device=pipe.device, dtype=pipe.torch_dtype)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> np.ndarray:
        pipe = self.pipe
        pipe.load_models_to_device(["video_vae"])
        out = pipe.video_vae.decode_video(latents, dtype=pipe.torch_dtype, tiled=True, tile_size=256, tile_overlap=64)
        return np.stack([np.asarray(f.convert("RGB")) for f in pipe.vae_output_to_video(out, min_value=0, max_value=1)])

    @staticmethod
    def token_mask_to_latent(mask_tok: np.ndarray, device, dtype) -> torch.Tensor:
        m = torch.as_tensor(mask_tok, dtype=dtype, device=device)
        m = m.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)     # token (32 px) -> latent (16 px)
        return m[None, None]

    # ------------------------------------------------------------------ job lifecycle
    @torch.no_grad()
    def prepare(self, job: EditJob) -> dict:
        pipe = self.pipe
        sources = job.shots if job.shots else [job.source]
        T = len(sources[0])
        assert T % 17 == 5, T
        steps = 4 if self.turbo else job.steps
        strength = job.sdedit if job.sdedit else 1.0
        sched = type(pipe.scheduler)("MiniMax-H3")
        sched.set_timesteps(steps, denoising_strength=strength, shift=FLOW_SHIFT)
        sched_a = type(pipe.scheduler)("MiniMax-H3")
        sched_a.set_timesteps(steps, shift=AUDIO_SHIFT)
        refs = [{"type": "image", "image": p} for p in to_pil(job.pictures)]
        refs += [{"type": "video", "video": to_pil(s)} for s in sources]
        refs += [{"type": "video", "video": to_pil(v)} for v in job.extra_videos]
        short = min(job.height, job.width)
        shared = {
            "cfg_scale": 1.0, "height": job.height, "width": job.width, "num_frames": T,
            "seed": job.seed, "rand_device": "cpu", "tiled": True, "tile_size": 256, "tile_overlap": 64,
            "use_gradient_checkpointing": False, "use_gradient_checkpointing_offload": False,
            "keyframes": None, "keyframe_indices": None, "references": refs,
            "ref_image_short_edge": short, "ref_video_short_edge": short, "ref_video_max_pixels": job.height * job.width,
            "retake_video": None, "frame_regions_to_retake": None, "retake_audio": None,
            "seconds_regions_to_retake": None, "imgvid_cond_noise_aug": pipe.imgvid_cond_noise_aug,
            "audio_cond_noise_aug": pipe.audio_cond_noise_aug, "action_cond": None,
            "action_pad_used_to": None, "action_text_layout_policy": "fixed_capacity",
        }
        posi = {"prompt": job.prompt, "action_script": None}
        nega = {"negative_prompt": " ", "negative_action_script": None}
        shared, posi, nega = pipe._run_unit_chain(shared, posi, nega)
        n_shots = len(sources) if job.shots else 1
        if job.shots:
            self._pack_shots(shared, posi, nega, n_shots, job)
        noise = job.noise.to(shared["video_latents"]) if job.noise is not None else shared["video_latents"].clone()
        state = {"job": job, "shared": shared, "posi": posi, "nega": nega, "sched": sched, "sched_a": sched_a,
                 "noise": noise, "steps": steps, "i": 0, "t0": time.time(), "n_shots": n_shots}
        if job.sdedit and job.shots:
            x0 = torch.cat([self.encode(c) for c in (job.sdedit_init or job.shots)], dim=2)
            shared["video_latents"] = sched.add_noise(x0, noise, sched.timesteps[0])
        elif job.sdedit:
            x0 = self.encode(job.sdedit_init if job.sdedit_init is not None else job.source)
            shared["video_latents"] = sched.add_noise(x0, noise, sched.timesteps[0])
        else:
            shared["video_latents"] = noise.clone()
        if job.known is not None:
            if job.shots:
                state["x0_known"] = torch.cat([self.encode(c) for c in job.known.frames], dim=2)
            else:
                state["x0_known"] = self.encode(job.known.frames)
            state["m_known"] = self.token_mask_to_latent(job.known.mask, pipe.device, pipe.torch_dtype)
            if job.known.mode == "clean":
                shared["input_latents_video"] = state["x0_known"]
                shared["denoise_mask_video"] = 1.0 - state["m_known"]
            else:
                m = state["m_known"]
                x = shared["video_latents"]
                shared["video_latents"] = m * sched.add_noise(state["x0_known"], noise, sched.timesteps[0]) + (1 - m) * x
        return state

    @torch.no_grad()
    def _pack_shots(self, shared: dict, posi: dict, nega: dict, n: int, job: EditJob) -> None:
        """Target = n shots concatenated along latent time; each shot keeps its own RoPE-t grid."""
        from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Unit_PackedSequenceBuilder as PSB

        base = shared["video_latents"]
        _, C, L, h, w = base.shape
        gen = torch.Generator("cpu").manual_seed(job.seed)
        shared["video_latents"] = torch.randn((1, C, n * L, h, w), generator=gen).to(base)
        packer = next(u for u in self.pipe.units if isinstance(u, PSB))
        packed = packer.process(self.pipe, prompt_embeds=posi["prompt_embeds"], video_latents=shared["video_latents"],
                                audio_latents=shared["audio_latents"], text_token_tags=posi.get("text_token_tags"),
                                ref_blocks=shared["ref_blocks"])["packed"]
        rows = (h // 2) * (w // 2)
        tpos = packed["img_pos"][-n * L * rows:]
        g = packed["img_position_ids"]
        t0 = float(g[0, tpos[0], 0])
        S = packer._video_t_span(L)
        tgrid = packer._video_t_grid(L, 0.0).to(g)
        if job.shot_pair:
            # interleave in RoPE-t: <Video k> then [Shot k], so each shot sits at the single-edit offset from its source
            assert not job.pictures and not job.extra_videos
            rpos = packed["img_pos"][:n * L * rows]
            base = float(g[0, rpos[0], 0])
            for k in range(n):
                o = base + k * (2 * S + job.shot_gap)
                g[0, rpos[k * L * rows:(k + 1) * L * rows], 0] = (o + tgrid).repeat_interleave(rows)
                g[0, tpos[k * L * rows:(k + 1) * L * rows], 0] = (o + S + tgrid).repeat_interleave(rows)
        else:
            for k in range(n):
                sl = tpos[k * L * rows:(k + 1) * L * rows]
                g[0, sl, 0] = (t0 + k * (S + job.shot_gap) + tgrid).repeat_interleave(rows)
        posi["packed"] = packed
        nega["packed"] = packed

    def active(self, st: dict) -> bool:
        k = st["job"].known
        return k is not None and st["i"] < int(round(k.until * st["steps"]))

    @torch.no_grad()
    def step(self, st: dict) -> None:
        pipe, shared, sched, i = self.pipe, st["shared"], st["sched"], st["i"]
        k = st["job"].known
        if k is not None and k.mode == "clean" and not self.active(st):
            shared.pop("input_latents_video", None)
            shared.pop("denoise_mask_video", None)
        pipe.load_models_to_device(pipe.in_iteration_models)
        pipe._advance_joint_scheduler(inputs_shared=shared, inputs_posi=st["posi"], inputs_nega=st["nega"],
                                      video_scheduler=sched, audio_scheduler=st["sched_a"], progress_id=i, cfg_scale=1.0)
        if k is not None and k.mode == "replace" and self.active(st):
            m = st["m_known"]
            nxt = sched.sigmas[i + 1] if i + 1 < len(sched.sigmas) else 0.0
            target = (1 - nxt) * st["x0_known"] + nxt * st["noise"]
            shared["video_latents"] = m * target + (1 - m) * shared["video_latents"]
        st["i"] = i + 1

    def sigma(self, st: dict) -> float:
        s = st["sched"].sigmas
        return float(s[st["i"]]) if st["i"] < len(s) else 0.0

    def done(self, st: dict) -> bool:
        return st["i"] >= st["steps"]

    @torch.no_grad()
    def finish(self, st: dict):
        """Returns (frames, seconds); for multi-shot jobs frames is a list with one clip per shot."""
        lat = st["shared"]["video_latents"]
        if st["n_shots"] > 1 or st["job"].shots:
            frames = [self.decode(c) for c in lat.chunk(st["n_shots"], dim=2)]
        else:
            frames = self.decode(lat)
        return frames, round(time.time() - st["t0"], 1)

    def run(self, job: EditJob) -> tuple[np.ndarray, float]:
        st = self.prepare(job)
        while not self.done(st):
            self.step(st)
        return self.finish(st)
