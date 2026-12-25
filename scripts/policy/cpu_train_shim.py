"""Run RoboTwin's policy/DP/train.py on a host without a visible GPU (smoke tests only): RobotImageDataset pins its
batch buffers unconditionally, which needs CUDA. Usage: python cpu_train_shim.py <DP>/train.py <hydra args...>"""

import os
import runpy
import sys

import torch

if not torch.cuda.is_available():
    torch.Tensor.pin_memory = lambda self, *a, **k: self

if os.environ.get("MW_FM") == "1":
    sys.path.insert(0, sys.argv[1].rsplit("/", 1)[0])
    import fm_patch
    fm_patch.apply()

sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
