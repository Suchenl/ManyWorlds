#!/usr/bin/env bash
# DeepSeek-V4.1-Flash local serve. Mirrored from the current Open-Robot-Harness
# recipe, with ManyWorlds environment-variable names.
set -euo pipefail

MODEL_PATH="${UNIROBO_DEEPSEEK_MODEL_PATH:-${MANYWORLDS_MODELS}/deepseek-ai/DeepSeek-V4.1-Flash}"
MODEL_NAME="${UNIROBO_SEMANTIC_MODEL_NAME:-unirobo-deepseek-v41-flash}"
PORT="${UNIROBO_DEEPSEEK_PORT:-8002}"
TP="${UNIROBO_DEEPSEEK_TP:-4}"
MAX_LEN="${UNIROBO_DEEPSEEK_MAX_MODEL_LEN:-32768}"
VLLM_BIN="${UNIROBO_VLLM_BIN:-${HOME}/venvs/vllm-nightly/bin/vllm}"
if [ ! -x "$VLLM_BIN" ]; then
  VLLM_BIN="vllm"
fi
VENV_ROOT="$(cd "$(dirname "$VLLM_BIN")/.." && pwd)"

NVIDIA_LIBS=""
NVIDIA_INCS=""
for _pkgdir in "$VENV_ROOT"/lib/python*/site-packages/nvidia/*; do
  [ -d "$_pkgdir/lib" ] && NVIDIA_LIBS="${NVIDIA_LIBS:+$NVIDIA_LIBS:}$_pkgdir/lib"
  [ -d "$_pkgdir/include" ] && NVIDIA_INCS="${NVIDIA_INCS:+$NVIDIA_INCS:}$_pkgdir/include"
done
[ -n "$NVIDIA_LIBS" ] && export LD_LIBRARY_PATH="${NVIDIA_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -n "$NVIDIA_LIBS" ] && export LIBRARY_PATH="${NVIDIA_LIBS}${LIBRARY_PATH:+:$LIBRARY_PATH}"
[ -n "$NVIDIA_INCS" ] && export CPATH="${NVIDIA_INCS}${CPATH:+:$CPATH}"
[ -n "$NVIDIA_INCS" ] && export CPLUS_INCLUDE_PATH="${NVIDIA_INCS}${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"

if [ -z "${CUDA_HOME:-}" ]; then
  for _cudahome in "$VENV_ROOT"/lib/python*/site-packages/nvidia/cu13; do
    if [ -x "$_cudahome/bin/nvcc" ]; then
      export CUDA_HOME="$_cudahome"
      break
    fi
  done
fi

if [ -n "${CUDA_HOME:-}" ] && { [ ! -f "$CUDA_HOME/include/cublasLt.h" ] || [ ! -f "$CUDA_HOME/include/curand_kernel.h" ] || [ ! -e "$CUDA_HOME/lib64/libcudart.so" ]; }; then
  OVERLAY="${UNIROBO_CUDA_HOME_OVERLAY:-/tmp/unirobo-serve/cuda-home}"
  mkdir -p "$OVERLAY/include" "$OVERLAY/lib64/stubs"
  ln -sfn "$CUDA_HOME/bin" "$OVERLAY/bin"
  [ -d "$CUDA_HOME/nvvm" ] && ln -sfn "$CUDA_HOME/nvvm" "$OVERLAY/nvvm"
  for _pkgdir in "$VENV_ROOT"/lib/python*/site-packages/nvidia/*; do
    if [ -d "$_pkgdir/include" ]; then
      for _f in "$_pkgdir/include"/*; do
        [ -e "$_f" ] || continue
        _name="$(basename "$_f")"
        [ -e "$OVERLAY/include/$_name" ] || ln -sfn "$_f" "$OVERLAY/include/$_name"
      done
    fi
    if [ -d "$_pkgdir/lib" ]; then
      for _f in "$_pkgdir/lib"/*; do
        [ -e "$_f" ] || continue
        _name="$(basename "$_f")"
        [ -e "$OVERLAY/lib64/$_name" ] || ln -sfn "$_f" "$OVERLAY/lib64/$_name"
      done
    fi
  done
  if [ -d /usr/local/cuda/include ]; then
    for _f in /usr/local/cuda/include/*; do
      [ -e "$_f" ] || continue
      _name="$(basename "$_f")"
      [ -e "$OVERLAY/include/$_name" ] || ln -sfn "$_f" "$OVERLAY/include/$_name"
    done
  fi
  [ -e "$OVERLAY/lib64/libcudart.so.13" ] && ln -sfn libcudart.so.13 "$OVERLAY/lib64/libcudart.so"
  [ -e "$OVERLAY/lib64/libcudart.so.12" ] && [ ! -e "$OVERLAY/lib64/libcudart.so" ] && ln -sfn libcudart.so.12 "$OVERLAY/lib64/libcudart.so"
  [ -e "$OVERLAY/lib64/libcublas.so.12" ] && [ ! -e "$OVERLAY/lib64/libcublas.so" ] && ln -sfn libcublas.so.12 "$OVERLAY/lib64/libcublas.so"
  [ -e "$OVERLAY/lib64/libcublasLt.so.12" ] && [ ! -e "$OVERLAY/lib64/libcublasLt.so" ] && ln -sfn libcublasLt.so.12 "$OVERLAY/lib64/libcublasLt.so"
  for _stubdir in /usr/local/cuda/lib64/stubs /usr/local/cuda/lib/stubs; do
    if [ -d "$_stubdir" ]; then
      for _f in "$_stubdir"/*; do
        [ -e "$_f" ] || continue
        ln -sfn "$_f" "$OVERLAY/lib64/stubs/$(basename "$_f")"
      done
      break
    fi
  done
  ln -sfn "$OVERLAY/lib64" "$OVERLAY/lib"
  export CUDA_HOME="$OVERLAY"
  export LIBRARY_PATH="${OVERLAY}/lib64${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi

export PATH="${VENV_ROOT}/bin${CUDA_HOME:+:${CUDA_HOME}/bin}:$PATH"
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
if [ -z "${http_proxy:-}${HTTP_PROXY:-}" ]; then
  export http_proxy="${UNIROBO_HTTP_PROXY:-http://proxy.example:11080}"
  export https_proxy="${https_proxy:-${UNIROBO_HTTPS_PROXY:-$http_proxy}}"
fi
export FLASHINFER_CUBIN_DIR="${FLASHINFER_CUBIN_DIR:-$VENV_ROOT/flashinfer-cubins}"

exec "$VLLM_BIN" serve "$MODEL_PATH" \
  --served-model-name "$MODEL_NAME" \
  --port "$PORT" \
  --tensor-parallel-size "$TP" \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --max-model-len "$MAX_LEN" \
  --trust-remote-code
