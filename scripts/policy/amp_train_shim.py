"""Run RoboTwin's policy/DP/train.py with the training loss under bf16 autocast (weights, optimizer, EMA and the
eval-time predict_action stay fp32; bf16 needs no grad scaler). ~2x faster ResNet / UNet on A800 / B200 and the
same recipe otherwise. Usage: python amp_train_shim.py <DP>/train.py <hydra args...> (train_dp.sh, AMP=1)."""

import os
import runpy
import sys

import torch

sys.path.insert(0, sys.argv[1].rsplit("/", 1)[0])
from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy  # noqa: E402

if os.environ.get("MW_FM") == "1":
    import fm_patch
    fm_patch.apply()

_loss = DiffusionUnetImagePolicy.compute_loss


def compute_loss(self, batch):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = _loss(self, batch)
    return loss.float()


DiffusionUnetImagePolicy.compute_loss = compute_loss
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
