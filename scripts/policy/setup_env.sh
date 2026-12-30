#!/usr/bin/env bash
# Create the DP training / RoboTwin eval env WITHOUT touching existing envs: a venv layered (--system-site-packages)
# over robotwin-collection-rt13c3c47 (torch 2.4.1, SAPIEN 3.0.0b1, cuRobo, mplib, h5py, cv2) + the DP-only packages.
# Run on a remote node (pip downloads + builds), e.g.
#   ${MANYWORLDS_CLUSTER_TOOLS}/tgpu --ip <ip> bash -lc 'nice -n 15 bash <repo>/scripts/policy/setup_env.sh'
set -eu
BASE=${MANYWORLDS_HOME}/miniconda3/envs/robotwin-collection-rt13c3c47
ENV=${MW_DP_ENV:-${MANYWORLDS_HOME}/miniconda3/envs/mw-robotwin-dp}
export https_proxy=${https_proxy:-http://proxy.example:11080} http_proxy=${http_proxy:-http://proxy.example:11080}
if [ ! -x "$ENV/bin/python" ]; then
  "$BASE/bin/python" -m venv --system-site-packages "$ENV"
fi
CONS=$(mktemp)
# keep the base env's numpy / torch stack; pip must not upgrade them
cat > "$CONS" <<EOF
numpy==1.26.4
torch==2.4.1
torchvision==0.19.1
EOF
"$ENV/bin/pip" install -q -c "$CONS" \
  zarr==2.18.3 numcodecs==0.12.1 hydra-core==1.2.0 omegaconf==2.2.3 diffusers==0.11.1 huggingface_hub==0.25.0 \
  dill einops numba==0.60.0 wandb termcolor pandas scipy
source ${MANYWORLDS_HOME}/MODELS/Robotics/env/setup_env.sh   # Vulkan / EGL ICDs for SAPIEN
PYTHONPATH=${MANYWORLDS_THIRD_PARTY}/benchmark/RoboTwin/policy/DP "$ENV/bin/python" - <<'EOF'
import torch, zarr, hydra, diffusers, dill, numba, sapien, h5py, cv2
import diffusion_policy.workspace.robotworkspace, diffusion_policy.dataset.robot_image_dataset
import diffusion_policy.policy.diffusion_unet_image_policy
print("ENV_OK torch", torch.__version__, "cuda", torch.version.cuda, "zarr", zarr.__version__, "hydra", hydra.__version__,
      "diffusers", diffusers.__version__, "sapien", sapien.__version__)
EOF
