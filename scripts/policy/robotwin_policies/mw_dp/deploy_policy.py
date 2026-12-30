"""RoboTwin eval adapter for our DP checkpoints: policy/DP/deploy_policy.py with an explicit ``ckpt_file`` (absolute
path under <W_POL>/dp_runs) instead of policy/DP/checkpoints/<task>-<setting>-<num>-<seed>/<epoch>.ckpt, so nothing
is written into the RoboTwin checkout except eval_policy.py's own eval_result/ folder.

Loaded by script/eval_policy.py as ``policy_name: mw_dp`` with scripts/policy/robotwin_policies on PYTHONPATH."""

import os
import sys

import numpy as np
import yaml

from DP.dp_model import DP  # RoboTwin/policy is on sys.path (eval_policy.py appends ./policy)


def encode_obs(observation):
    # upstream dp_runner.get_action always reads left_cam / right_cam; robot_dp_14 itself only uses head_cam + agent_pos
    cam = {k: np.moveaxis(observation["observation"][f"{k}_camera"]["rgb"], -1, 0) / 255 for k in ("head", "left", "right")}
    return {"head_cam": cam["head"], "left_cam": cam["left"], "right_cam": cam["right"],
            "agent_pos": observation["joint_action"]["vector"]}


def get_model(usr_args):
    action_dim = usr_args["left_arm_dim"] + usr_args["right_arm_dim"] + 2
    with open(f"./policy/DP/diffusion_policy/config/robot_dp_{action_dim}.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # flow-matching checkpoints (scripts/policy/train_fm.sh) carry <run>/fm.json next to checkpoints/<name>/<E>.ckpt
    if os.path.exists(os.path.join(os.path.dirname(usr_args["ckpt_file"]), "..", "..", "fm.json")):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
        import fm_patch
        fm_patch.apply()
        os.environ.pop("MW_DDIM_STEPS", None)
    elif os.environ.get("MW_FM") == "1":
        raise RuntimeError(f"MW_FM=1 but no fm.json for {usr_args['ckpt_file']}")
    model = DP(usr_args["ckpt_file"], n_obs_steps=cfg["n_obs_steps"], n_action_steps=cfg["n_action_steps"])
    # MW_DDIM_STEPS=k: sample with DDIM (k steps) on the trained DDPM noise schedule instead of 100 DDPM steps
    k = int(os.environ.get("MW_DDIM_STEPS", "0"))
    if k > 0:
        from diffusers.schedulers.scheduling_ddim import DDIMScheduler
        c = model.policy.noise_scheduler.config
        model.policy.noise_scheduler = DDIMScheduler(
            num_train_timesteps=c.num_train_timesteps, beta_start=c.beta_start, beta_end=c.beta_end,
            beta_schedule=c.beta_schedule, clip_sample=c.clip_sample, set_alpha_to_one=True, steps_offset=0,
            prediction_type=c.prediction_type)
        model.policy.num_inference_steps = k
        print(f"[mw_dp] DDIM sampler, {k} steps")
    return model


def eval(TASK_ENV, model, observation):
    obs = encode_obs(observation)
    for action in model.get_action(obs):
        TASK_ENV.take_action(action)
        observation = TASK_ENV.get_obs()
        model.update_obs(encode_obs(observation))


def reset_model(model):
    model.reset_obs()
