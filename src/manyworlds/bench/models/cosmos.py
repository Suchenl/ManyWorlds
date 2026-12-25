"""Cosmos-family adapters: Cosmos-Transfer2.5-2B, AnchorDream (RoboCasa LoRA), Cosmos-Predict2-2B base.

GPU backends run in their own conda envs (see scripts/bench_serve_model.sh):
  cosmos_transfer        ubench-cosmos-transfer   code thrid_party/baselines/cosmos-transfer2.5
  anchordream            ubench-cosmos-predict2   code thrid_party/baselines/AnchorDream
  cosmos_predict2_base   ubench-cosmos-predict2   code thrid_party/baselines/AnchorDream (official video2world)
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from manyworlds.bench.schema import EditRequest, SourceRecord

from .base import SHARED_ROOT, Generator, MissingInput, Unsupported, find_control, find_robot_only, linspace_indices, text_prompt

BASELINES = Path(os.path.expandvars("${MANYWORLDS_THIRD_PARTY}/baselines"))
PUBLIC = Path(os.path.expandvars("${MANYWORLDS_MODELS}"))
ANCHORDREAM_CAMS = ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]


class CosmosTransferGenerator(Generator):
    tracks = ("source_video", "source_video_ref")
    backend = "cosmos_transfer"

    def prepare(self, source: SourceRecord, request: EditRequest, out_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        prompt = text_prompt(self.prompts[self.cfg["prompt"]], source, request)
        spec: dict[str, Any] = {
            "name": "output", "prompt": prompt, "video_path": str(Path(source.video_path).resolve()),
            "guidance": int(self.cfg["guidance"]), "num_steps": int(self.cfg["num_steps"]), "seed": int(self.cfg["seed"]),
            "resolution": str(self.cfg["resolution"]), "num_video_frames_per_chunk": int(self.cfg["num_video_frames_per_chunk"]),
            "num_conditional_frames": int(self.cfg["num_conditional_frames"]),
        }
        controls: dict[str, Any] = {}
        for key, params in self.cfg["controls"].items():
            entry = dict(params)
            path, prov = find_control(source, key) if key in ("depth", "seg") else (None, "on_the_fly")
            if path is not None:
                entry["control_path"] = str(Path(path).resolve())
            elif key in ("depth", "seg"):
                # official on-the-fly depth/seg needs Video-Depth-Anything / SAM2 weights the offline cluster lacks
                raise MissingInput(f"{source.source_id}: no {key} control (sim GT not exported, estimator weights offline)")
            else:
                prov = {"edge": "on_the_fly_canny", "vis": "on_the_fly_bilateral_blur"}[key]
            spec[key] = entry
            controls[key] = {"path": path, "provenance": prov, "control_weight": entry.get("control_weight", 1.0)}
        refs: list[str] = []
        if self.track == "source_video_ref":
            refs = list(request.reference_images[:1])
            spec["image_context_path"] = str(Path(refs[0]).resolve())
        job = {"spec": spec, "out": str((out_dir / "output.mp4").resolve()), "fps": source.fps}
        fields = {
            "prompt": prompt,
            "inputs": {"source_video": source.video_path, "controls": controls, "reference_images": refs,
                       "image_context": "reference_image" if refs else "official_default(random input frame)"},
            "extra": {"checkpoint": "nvidia/Cosmos-Transfer2.5-2B general multicontrol (edge/vis/depth/seg)",
                      "resolution": str(self.cfg["resolution"]), "keep_input_resolution": True,
                      "frames": source.num_frames, "fps": source.fps, "steps": int(self.cfg["num_steps"]),
                      "guidance": int(self.cfg["guidance"]), "frame_indices": list(range(source.num_frames)),
                      "frame_policy": "chunk", "guardrails": "disabled"},
        }
        return job, fields


class AnchorDreamGenerator(Generator):
    tracks = ("action_only",)
    backend = "anchordream"

    def check(self, source: SourceRecord, request: EditRequest) -> None:
        super().check(source, request)
        if self.camera(source) not in ANCHORDREAM_CAMS:
            raise Unsupported(f"AnchorDream generates cameras {ANCHORDREAM_CAMS}; source camera is {source.camera}")

    @staticmethod
    def episode(source: SourceRecord) -> tuple[str, str]:
        """(hdf5, demo): the source's own AnchorDream HDF5, else the W4 episode export (anchordream_episode.py)."""
        if source.extra.get("hdf5") and source.extra.get("demo"):
            return str(source.extra["hdf5"]), str(source.extra["demo"])
        if source.extra.get("anchordream_episode"):
            return str(source.extra["anchordream_episode"]), "demo_0"
        from .anchordream_episode import episode_key

        p = SHARED_ROOT / "anchordream_episodes" / f"{episode_key(source.source_id)}.hdf5"
        if not p.exists():
            raise MissingInput(f"{source.source_id}: no AnchorDream episode; run models.anchordream_episode on it ({p})")
        return str(p), "demo_0"

    @staticmethod
    def camera(source: SourceRecord) -> str:
        cam = str(source.extra.get("camera") or source.camera).replace("_image", "")
        return cam if cam.startswith("robot0_") else f"robot0_{cam}"

    def prepare(self, source: SourceRecord, request: EditRequest, out_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        prompt = text_prompt(self.prompts[self.cfg["prompt"]], source, request)
        ep_idx = source.extra.get("frame_indices") or list(range(source.num_frames))
        c = self.cfg
        hdf5, demo = self.episode(source)
        job = {
            "hdf5": hdf5, "demo": demo, "camera": self.camera(source), "prompt": prompt,
            "episode_frame_indices": ep_idx, "resolution": c["resolution"], "aspect_ratio": c["aspect_ratio"],
            "num_sampling_step": int(c["num_sampling_step"]), "guidance": float(c["guidance"]), "seed": int(c["seed"]),
            "num_conditional_frames": int(c["num_conditional_frames"]), "traj_embedder_type": c["traj_embedder_type"],
            "fps": source.fps, "out": str((out_dir / "output.mp4").resolve()),
        }
        fields = {
            "prompt": prompt,
            "inputs": {"hdf5": hdf5, "demo": demo,
                       "robot_only_video": "official: 4-camera segmentation-masked replay from the HDF5 (128 px)",
                       "trajectory": "robot0_base_to_eef_pos/quat + robot0_gripper_qpos"},
            "extra": {"checkpoint": "Jay-Ye/AnchorDream-RoboCasa model.pt (+config.yaml); base nvidia/Cosmos-Predict2-2B-Video2World",
                      "resolution": [128, 128], "grid": "2x2 @ 256", "frames": len(ep_idx), "fps": source.fps,
                      "steps": int(c["num_sampling_step"]), "guidance": float(c["guidance"]),
                      "frame_indices": list(range(len(ep_idx))), "frame_policy": "chunk"},
        }
        return job, fields


class CosmosPredict2BaseGenerator(Generator):
    tracks = ("action_only",)
    backend = "cosmos_predict2_base"

    def prepare(self, source: SourceRecord, request: EditRequest, out_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        image, prov = self.reference_image(source, request)
        prompt = text_prompt(self.prompts[self.cfg["prompt"]], source, request)
        c = self.cfg
        n_out = 61 if int(c["fps"]) == 10 else 93
        job = {
            "input_path": image, "prompt": prompt, "resolution": c["resolution"], "aspect_ratio": c["aspect_ratio"],
            "fps": int(c["fps"]), "guidance": float(c["guidance"]), "seed": int(c["seed"]),
            "num_conditional_frames": int(c["num_conditional_frames"]), "out": str((out_dir / "output.mp4").resolve()),
        }
        fields = {
            "prompt": prompt,
            "inputs": {"conditioning_image": image, "conditioning_image_provenance": prov,
                       "robot_only_video": None, "trajectory": None},
            "extra": {"checkpoint": "nvidia/Cosmos-Predict2-2B-Video2World model-480p-10fps.pt",
                      "resolution": c["resolution"], "frames": n_out, "fps": int(c["fps"]),
                      "steps": int(c["num_sampling_step"]), "guidance": float(c["guidance"]),
                      "frame_indices": linspace_indices(source.num_frames, n_out), "frame_policy": "single_subsampled",
                      # video2world.read_and_process_image: resize to cover 768x432 ("9,16" is hard-coded), center crop
                      "geometry": {"mode": "cover_crop", "canvas_wh": [768, 432]},
                      "note": "base model has no robot-motion input; its output is not expected to follow the trajectory"},
        }
        return job, fields


class CosmosPredict25Generator(Generator):
    """Cosmos-Predict2.5-2B pair (appendix cross-embodiment negative): cfg mode 'action' = robot/action-cond
    (Bridge/WidowX, 256x320, ~5 Hz, empty text; RoboCasa EE states -> Bridge actions), 'base' = base/post-trained
    (edited first frame + text, 93 frames 16 fps). Both condition on the same edited first frame."""

    tracks = ("action_only",)
    backend = "cosmos_predict25"

    def check(self, source: SourceRecord, request: EditRequest) -> None:
        super().check(source, request)
        cams = self.cfg.get("cameras")
        if cams and source.source_id.rsplit("-", 1)[-1] not in cams:
            raise Unsupported(f"{self.run} runs cameras {cams}; source camera is {source.camera}")
        if self.cfg["mode"] == "action" and not source.extra.get("states_file"):
            raise Unsupported(f"{source.source_id}: no RoboCasa states (EE pose) for action conditioning")

    def prepare(self, source: SourceRecord, request: EditRequest, out_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        image, prov = self.reference_image(source, request)
        c = self.cfg
        out = str((out_dir / "output.mp4").resolve())
        job: dict[str, Any] = {"mode": c["mode"], "input_path": image, "seed": int(c["seed"]), "out": out,
                               "guidance": float(c["guidance"]), "num_steps": int(c["num_sampling_step"])}
        if c["mode"] == "action":
            sf = Path(source.extra["states_file"])
            stride = max(1, round(source.fps / float(c["control_hz"])))
            n_states = (source.num_frames + stride - 1) // stride
            chunk = int(c["chunk_size"])
            n_out = 1 + chunk * ((n_states - 1) // chunk)
            job.update(states_parquet=str(sf.parent / f"{sf.parent.name}.parquet"), stride=stride, chunk_size=chunk,
                       resolution=c["resolution"], action_scaler=float(c["action_scaler"]))
            prompt, fps = "", source.fps / stride
            frame_indices = [i * stride for i in range(n_out)]
            inputs = {"conditioning_image": image, "conditioning_image_provenance": prov, "robot_only_video": None,
                      "trajectory": f"{job['states_parquet']} observation.state: eef pos/quat rel. base [7:14] + "
                                    "finger qpos [14:16] -> Bridge 7-d (rel xyz/rpy in prev EE frame x20, gripper 1=closed)"}
            note = ("Bridge/WidowX-trained action model on Franka RoboCasa: out-of-embodiment by design; official "
                    "prompt is empty, so the edit enters only through the edited first frame; incomplete last chunk skipped")
        else:
            prompt = text_prompt(self.prompts[c["prompt"]], source, request)
            job.update(prompt=prompt, resolution=c["resolution"], num_frames=int(c["num_frames"]))
            n_out, fps = int(c["num_frames"]), float(c["fps"])
            frame_indices = linspace_indices(source.num_frames, n_out)
            inputs = {"conditioning_image": image, "conditioning_image_provenance": prov,
                      "robot_only_video": None, "trajectory": None}
            note = "base model has no robot-motion input; its output is not expected to follow the trajectory"
        job["fps"] = fps
        fields = {
            "prompt": prompt, "inputs": inputs,
            "extra": {"checkpoint": c["checkpoint"], "resolution": c["resolution"], "frames": n_out, "fps": fps,
                      "steps": int(c["num_sampling_step"]), "guidance": float(c["guidance"]),
                      "frame_indices": frame_indices,
                      "frame_policy": "chunk" if c["mode"] == "action" else "single_subsampled",
                      # both resize the square source to the model canvas without cropping
                      "geometry": {"mode": "full"}, "note": note},
        }
        return job, fields


# ---------------------------------------------------------------- GPU side


def _peak_gb() -> float:
    import torch

    return round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)


def install_offline_hf_shim(roots: list[Path]) -> None:
    """Resolve cosmos 'hf download' calls to local copies under ``roots`` (cluster is offline).

    Missing files raise FileNotFoundError naming the repo/file so the user knows what to fetch.
    """
    from cosmos_transfer2._src.imaginaire.utils import checkpoint_db

    def _local(cmd_args: list[str]) -> str:
        # File form: [repo, --repo-type, model, --revision, rev, filename]; dir form adds --include/--exclude.
        repo = cmd_args[0]
        filename = cmd_args[5] if len(cmd_args) == 6 and not cmd_args[5].startswith("--") else None
        for root in roots:
            base = root / repo
            if filename:
                if (base / filename).exists():
                    return str(base / filename)
            elif base.exists():
                return str(base)
        raise FileNotFoundError(f"offline: {repo}/{filename or ''} not found under {[str(r) for r in roots]}")

    checkpoint_db._hf_download = _local


class CosmosTransferBackend:
    checkpoint = "nvidia/Cosmos-Transfer2.5-2B general multicontrol"

    def __init__(self, hint_keys: str = "edge,vis,depth,seg", work_root: str | None = None) -> None:
        from cosmos_oss.init import init_environment

        init_environment()
        install_offline_hf_shim([PUBLIC, Path(os.environ.get("UBENCH_EXTRA_WEIGHTS", str(PUBLIC)))])
        from cosmos_transfer2.config import SetupArguments
        from cosmos_transfer2.inference import Control2WorldInference

        self.work = Path(work_root or "/tmp/ubench_cosmos_transfer")
        self.work.mkdir(parents=True, exist_ok=True)
        # tyro fills model="edge" (DEFAULT_MODEL_KEY) on the official CLI; >1 hint key selects the multicontrol net
        setup = SetupArguments(output_dir=self.work, model="edge", disable_guardrails=True)
        self.inference = Control2WorldInference(setup, batch_hint_keys=hint_keys.split(","))

    def run(self, job: dict[str, Any]) -> dict[str, Any]:
        import torch
        from cosmos_transfer2.config import InferenceArguments

        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        out = Path(job["out"])
        tmp_dir = out.parent / "_cosmos_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        sample = InferenceArguments(**job["spec"])
        paths = self.inference.generate([sample], output_dir=tmp_dir)
        produced = Path(paths[0]) if paths else next(iter(sorted(tmp_dir.glob("*.mp4"))), None)
        if produced is None or not produced.exists():
            raise RuntimeError(f"Cosmos-Transfer produced no video in {tmp_dir}")
        shutil.move(str(produced), out)
        (out.parent / "cosmos_spec.json").write_text(json.dumps(job["spec"], indent=2, ensure_ascii=False))
        return {"elapsed_sec": round(time.time() - t0, 1), "peak_mem_gb": _peak_gb(), "checkpoint": self.checkpoint,
                "gpu_name": torch.cuda.get_device_name()}


def _anchordream_workdir() -> Path:
    """cwd with checkpoints/ symlinks in the layout AnchorDream hard-codes."""
    from manyworlds.bench.paths import resolve

    work = Path(os.environ.get("ANCHORDREAM_DATA_ROOT", "/tmp/ubench_anchordream"))
    (work / "checkpoints" / "nvidia").mkdir(parents=True, exist_ok=True)
    (work / "checkpoints" / "google-t5").mkdir(parents=True, exist_ok=True)
    t5 = os.environ.get("UBENCH_T5_11B")
    if not t5:
        try:   # encoder-only T5-11B (config + weights + tokenizer in one dir) is all T5EncoderModel loads
            t5 = str(resolve("generators", "t5_11b"))
        except Exception:
            t5 = str(PUBLIC / "google-t5" / "t5-11b")
    links = {
        work / "checkpoints" / "nvidia" / "Cosmos-Predict2-2B-Video2World": resolve("generators", "cosmos_predict2_base"),
        work / "checkpoints" / "google-t5" / "t5-11b": Path(t5),
        # examples/video2world.setup_pipeline hard-codes load_prompt_refiner=True (refiner itself stays disabled)
        work / "checkpoints" / "nvidia" / "Cosmos-Reason1-7B": PUBLIC / "nvidia" / "Cosmos-Reason1-7B",
    }
    for link, target in links.items():
        if not target.exists():
            raise FileNotFoundError(f"AnchorDream needs {target}")
        if not os.path.lexists(link):
            try:
                link.symlink_to(target)
            except FileExistsError:
                pass
        if Path(os.path.realpath(link)) != Path(os.path.realpath(target)):
            raise FileExistsError(f"{link} exists but does not point to {target}")
    os.environ["ANCHORDREAM_DATA_ROOT"] = str(work)
    os.chdir(work)
    _alias_cosmos_predict2_datasets()
    return work


def _alias_cosmos_predict2_datasets() -> None:
    """The AnchorDream release .gitignores ``datasets/``, so ``cosmos_predict2.datasets.utils`` (imported by the
    inference pipelines) is missing; the same resolution tables ship as ``cosmos_predict2.data.dataset_utils``."""
    import sys
    import types

    sys.path.insert(0, str(BASELINES / "AnchorDream"))
    try:
        import cosmos_predict2.datasets.utils  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    from cosmos_predict2.data import dataset_utils

    pkg = types.ModuleType("cosmos_predict2.datasets")
    pkg.__path__ = []
    pkg.utils = dataset_utils
    sys.modules["cosmos_predict2.datasets"] = pkg
    sys.modules["cosmos_predict2.datasets.utils"] = dataset_utils


class AnchorDreamBackend:
    checkpoint = "Jay-Ye/AnchorDream-RoboCasa"

    def __init__(self) -> None:
        import sys

        from manyworlds.bench.paths import resolve

        _anchordream_workdir()
        sys.path.insert(0, str(BASELINES / "AnchorDream"))
        from examples import traj_video2world_robocasa as ad

        self.ad = ad
        weights = resolve("generators", "anchordream_robocasa")
        args = SimpleNamespace(model_size="2B", traj_embedder_type="vanilla", progress_emb_enabled=False,
                               resolution="256", aspect_ratio="1,1", fps=10, num_gpus=1,
                               dit_path=str(weights / "model.pt"), s3_folder="", is_lora_trained=True,
                               training_config_path=str(weights / "config.yaml"), seed=0,
                               disable_guardrail=True, disable_prompt_refiner=True)
        self.pipe = ad.setup_pipeline(args)

    def run(self, job: dict[str, Any]) -> dict[str, Any]:
        import tempfile

        import h5py
        import numpy as np
        import torch
        from einops import rearrange

        from .media import write_video

        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        ad = self.ad
        with h5py.File(job["hdf5"], "r") as f, tempfile.TemporaryDirectory() as tmp:
            episode = f["data"][job["demo"]]
            traj, traj_mask, control_path, gt_path, _task_prompt = ad.parse_data_from_robocasa(episode, 0, tmp)
            # Same call as the official loop; the HDF5 is opened read-only and never written.
            video = ad.process_single_generation(
                pipe=self.pipe, input_video=control_path, video_path=gt_path, prompt=job["prompt"],
                output_path=os.path.join(tmp, "grid.mp4"), negative_prompt=ad._DEFAULT_NEGATIVE_PROMPT,
                num_conditional_frames=job["num_conditional_frames"], num_sampling_step=job["num_sampling_step"],
                guidance=job["guidance"], seed=job["seed"], trajectory=traj, trajectory_padding_mask=traj_mask,
            )
            target_hw = episode["obs"][f"{ad.ALL_CAMS_ROBOCASA[0]}_image"].shape[1:3]
            grid_mp4 = Path(tmp) / "grid.mp4"
            if grid_mp4.exists():
                shutil.copy(grid_mp4, Path(job["out"]).with_name("anchordream_grid.mp4"))
        if video is None:
            raise RuntimeError("AnchorDream returned no video")
        if video.ndim == 5:
            video = video.squeeze(0)
        video = ((video.float().clamp(-1, 1) + 1) / 2).cpu().numpy()
        video = (rearrange(video * 255, "c t h w -> t h w c") + 0.5).astype(np.uint8)
        w = video.shape[2]
        video = video[:, :, w // 3: 2 * w // 3]
        views = ad.split_video_to_views(video, target_hw)
        view = views[ad.ALL_CAMS_ROBOCASA.index(job["camera"].replace("_image", ""))]
        idx = job["episode_frame_indices"]
        frames = [view[min(i, len(view) - 1)] for i in idx]
        write_video(frames, job["out"], job["fps"])
        return {"elapsed_sec": round(time.time() - t0, 1), "peak_mem_gb": _peak_gb(), "checkpoint": self.checkpoint,
                "frames": len(frames), "height": int(target_hw[0]), "width": int(target_hw[1]),
                "gpu_name": torch.cuda.get_device_name()}


class CosmosPredict2BaseBackend:
    checkpoint = "nvidia/Cosmos-Predict2-2B-Video2World model-480p-10fps.pt"

    def __init__(self) -> None:
        import sys

        _anchordream_workdir()
        sys.path.insert(0, str(BASELINES / "AnchorDream"))
        from examples import video2world as v2w

        self.v2w = v2w
        args = SimpleNamespace(model_size="2B", resolution="480", fps=10, dit_path="", is_lora_trained=False,
                               training_config_path="", num_gpus=1, seed=0, disable_guardrail=True,
                               offload_guardrail=False, disable_prompt_refiner=True, offload_prompt_refiner=False,
                               aspect_ratio="1,1", load_ema=False, s3_folder="")
        self.pipe = v2w.setup_pipeline(args)

    def run(self, job: dict[str, Any]) -> dict[str, Any]:
        import torch

        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        ok = self.v2w.process_single_generation(
            self.pipe, job["input_path"], job["prompt"], job["out"], self.v2w._DEFAULT_NEGATIVE_PROMPT,
            job["num_conditional_frames"], job["guidance"], job["seed"],
        )
        if not ok:
            raise RuntimeError("Cosmos-Predict2 video2world returned no video")
        return {"elapsed_sec": round(time.time() - t0, 1), "peak_mem_gb": _peak_gb(), "checkpoint": self.checkpoint,
                "gpu_name": torch.cuda.get_device_name()}


P25 = PUBLIC / "nvidia" / "Cosmos-Predict2.5-2B"
P25_EXPERIMENTS = {
    "action": ("cosmos_predict2p5_2B_reason_embeddings_action_conditioned_rectified_flow_bridge_13frame_256x320",
               "robot/action-cond", "38c6c645-7d41-4560-8eeb-6f4ddc0e6574_ema_bf16.pt"),
    "base": ("Stage-c_pt_4-Index-2-Size-2B-Res-720-Fps-16-Note-rf_with_edm_ckpt",
             "base/post-trained", "81edfebe-bd6a-4039-8c1d-737df1a790bf_ema_bf16.pt"),
}


def robocasa_bridge_actions(parquet: str, stride: int, scaler: float):
    """RoboCasa365 observation.state -> Bridge 7-d actions as in the official action-cond inference
    (_get_actions): relative EE xyz/rpy in the previous EE frame x scaler, gripper 0=open 1=closed."""
    import numpy as np
    import pandas as pd
    from cosmos_transfer2._src.predict2.action.datasets.dataset_utils import rotm2euler
    from cosmos_transfer2._src.predict2.action.inference.inference import _get_actions
    from scipy.spatial.transform import Rotation

    s = np.stack(pd.read_parquet(parquet)["observation.state"].to_numpy())[::stride]
    rpy = np.stack([rotm2euler(m) for m in Rotation.from_quat(s[:, 10:14]).as_matrix()])   # quat xyzw
    grip = 1.0 - np.clip((s[:, 14] - s[:, 15]) / 0.08, 0, 1)                             # Panda max aperture 8 cm
    act = _get_actions(np.concatenate([s[:, 7:10], rpy], 1), grip, len(s))
    return act * np.array([scaler] * 6 + [1.0])


class CosmosPredict25Backend:
    """Both Predict2.5 models on one GPU (~22 + 29 GB); job['mode'] picks one. Runs in ubench-cosmos-transfer:
    the predict2 code ships inside the Cosmos-Transfer2.5 tree, the cosmos-predict2.5 repo itself is not local."""

    checkpoint = "nvidia/Cosmos-Predict2.5-2B robot/action-cond + base/post-trained"

    def __init__(self, modes: str = "action,base") -> None:
        import sys
        import types

        from cosmos_oss.init import init_environment

        init_environment()
        install_offline_hf_shim([PUBLIC])
        # the predict2 config makers import cosmos-predict2.5's own experiments package; ours live in the transfer tree
        for name in ("cosmos_predict2", "cosmos_predict2.experiments", "cosmos_predict2.config"):
            stub = types.ModuleType(name)
            stub.__path__ = []
            sys.modules.setdefault(name, stub)
        from cosmos_oss.checkpoints_predict2 import register_checkpoints

        register_checkpoints()
        base_exp, base_dir, base_file = P25_EXPERIMENTS["base"]
        cfg = sys.modules["cosmos_predict2.config"]   # read only by the (unused) GR00T experiment module
        cfg.ModelKey = lambda *a, **k: "2B/post-trained"
        cfg.MODEL_CHECKPOINTS = {"2B/post-trained": SimpleNamespace(
            experiment=base_exp, s3=SimpleNamespace(uri=str(P25 / base_dir / base_file)))}
        import torch

        torch.enable_grad(False)
        os.chdir(BASELINES / "cosmos-transfer2.5")   # config_file paths are repo-relative
        self.pipes: dict[str, Any] = {}
        for mode in modes.split(","):
            exp, sub, fname = P25_EXPERIMENTS[mode]
            ckpt = str(P25 / sub / fname)
            if mode == "action":
                from cosmos_transfer2._src.predict2.action.inference.inference_pipeline import ActionVideo2WorldInference

                self.pipes[mode] = ActionVideo2WorldInference(exp, ckpt, "", context_parallel_size=1)
            else:
                from cosmos_transfer2._src.predict2.inference.video2world import Video2WorldInference

                self.pipes[mode] = Video2WorldInference(exp, ckpt, "")

    def run(self, job: dict[str, Any]) -> dict[str, Any]:
        import numpy as np
        import torch
        from PIL import Image

        from .media import write_video

        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        mode, pipe = job["mode"], self.pipes[job["mode"]]
        h, w = map(int, str(job["resolution"]).split(","))
        if mode == "action":
            act = robocasa_bridge_actions(job["states_parquet"], int(job["stride"]), float(job["action_scaler"]))
            img = np.asarray(Image.open(job["input_path"]).convert("RGB").resize((w, h), Image.Resampling.BICUBIC))
            k, chunks = int(job["chunk_size"]), []
            for i in range(0, len(act) - k + 1, k):          # official loop: incomplete last chunk is skipped
                img, vid = pipe.step_inference(img_array=img, action=act[i:i + k], guidance=job["guidance"], seed=i)
                chunks.append(vid if not chunks else vid[1:])
            if not chunks:
                raise RuntimeError(f"fewer than {k} actions ({len(act)})")
            video = np.concatenate(chunks, 0)
        else:
            v = pipe.generate_vid2world(prompt=job["prompt"], input_path=job["input_path"], guidance=job["guidance"],
                                        num_video_frames=int(job["num_frames"]), num_latent_conditional_frames=1,
                                        resolution=job["resolution"], seed=job["seed"], num_steps=job["num_steps"])
            video = ((v[0].float().clamp(-1, 1) + 1) / 2 * 255).byte().permute(1, 2, 3, 0).cpu().numpy()
        write_video(list(video), job["out"], float(job["fps"]))
        return {"elapsed_sec": round(time.time() - t0, 1), "peak_mem_gb": _peak_gb(), "checkpoint": self.checkpoint,
                "frames": int(video.shape[0]), "height": int(video.shape[1]), "width": int(video.shape[2]),
                "gpu_name": torch.cuda.get_device_name()}


__all__ = ["AnchorDreamGenerator", "CosmosPredict25Generator", "CosmosPredict2BaseGenerator", "CosmosTransferGenerator",
           "MissingInput", "find_robot_only"]
