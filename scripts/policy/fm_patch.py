"""Flow matching for RoboTwin's DiffusionUnetImagePolicy (same UNet, encoder, data and optimizer; only the objective
and the sampler change). Rectified-flow path x_t = (1 - t) * noise + t * action, the UNet predicts the velocity
action - noise with t in [0, 1) fed as t * num_train_timesteps (its sinusoidal step embedding is unchanged), and
sampling is Euler integration from noise over MW_FM_STEPS (default 10) uniform steps.

apply() patches the class; train_dp.sh (MW_FM=1, via amp_train_shim.py / cpu_train_shim.py) and the eval adapter
(mw_dp/deploy_policy.py, when the checkpoint's run.json has "fm": 1) call it."""

import os

import torch
import torch.nn.functional as F
from einops import reduce

from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy


def _scale(self):
    return float(self.noise_scheduler.config.num_train_timesteps)


def compute_loss(self, batch):
    assert "valid_mask" not in batch
    nobs = self.normalizer.normalize(batch["obs"])
    nactions = self.normalizer["action"].normalize(batch["action"])
    bsz, horizon = nactions.shape[:2]
    local_cond = global_cond = None
    trajectory = cond_data = nactions
    if self.obs_as_global_cond:
        this_nobs = dict_apply(nobs, lambda x: x[:, :self.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
        global_cond = self.obs_encoder(this_nobs).reshape(bsz, -1)
    else:
        this_nobs = dict_apply(nobs, lambda x: x.reshape(-1, *x.shape[2:]))
        nobs_features = self.obs_encoder(this_nobs).reshape(bsz, horizon, -1)
        cond_data = torch.cat([nactions, nobs_features], dim=-1)
        trajectory = cond_data.detach()
    condition_mask = self.mask_generator(trajectory.shape)
    noise = torch.randn(trajectory.shape, device=trajectory.device)
    t = torch.rand(bsz, device=trajectory.device)
    tb = t.view(-1, *([1] * (trajectory.ndim - 1)))
    x_t = (1 - tb) * noise + tb * trajectory
    x_t[condition_mask] = cond_data[condition_mask]
    pred = self.model(x_t, t * _scale(self), local_cond=local_cond, global_cond=global_cond)
    loss = F.mse_loss(pred, trajectory - noise, reduction="none")
    loss = loss * (~condition_mask).type(loss.dtype)
    return reduce(loss, "b ... -> b (...)", "mean").mean()


def conditional_sample(self, condition_data, condition_mask, local_cond=None, global_cond=None, generator=None,
                       **kwargs):
    n = int(os.environ.get("MW_FM_STEPS", "10"))
    # MW_FM_CLAMP=1: clip the predicted clean sample to [-1, 1] at every step (the counterpart of DDPM clip_sample)
    clamp = os.environ.get("MW_FM_CLAMP") == "1"
    x = torch.randn(size=condition_data.shape, dtype=condition_data.dtype, device=condition_data.device,
                    generator=generator)
    for i in range(n):
        x[condition_mask] = condition_data[condition_mask]
        t = torch.full((x.shape[0],), i / n, device=x.device, dtype=x.dtype)
        v = self.model(x, t * _scale(self), local_cond=local_cond, global_cond=global_cond)
        if clamp:
            v = ((x + (1 - i / n) * v).clamp(-1, 1) - x) / (1 - i / n)
        x = x + v / n
    x[condition_mask] = condition_data[condition_mask]
    return x


def apply():
    DiffusionUnetImagePolicy.compute_loss = compute_loss
    DiffusionUnetImagePolicy.conditional_sample = conditional_sample
    print(f"[fm_patch] flow matching, {os.environ.get('MW_FM_STEPS', '10')} Euler steps at inference", flush=True)
