#!/usr/bin/env bash
# Runtime bootstrap for OCCN: Observable-Conditioned Complementary Normality.
OCCN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OCCN_ROOT="${OCCN_ROOT:-${OCCN_DIR}}"
export OCCN_CODE_ROOT="${OCCN_CODE_ROOT:-${OCCN_ROOT}/code}"
export MAD_ROOT="${MAD_ROOT:-${OCCN_DIR}}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

# Honor an explicit environment override and otherwise reuse the active environment.
occn_target_env="${CONDA_ENV:-${CONDA_DEFAULT_ENV:-${CONDA_PREFIX:-occn}}}"
if [ "$occn_target_env" != "${CONDA_DEFAULT_ENV:-}" ] &&
   [ "$occn_target_env" != "${CONDA_PREFIX:-}" ]; then
  occn_conda_root="${CONDA_ROOT:-$(conda info --base 2>/dev/null || printf '%s' "$HOME/miniconda3")}"
  occn_conda_init="$occn_conda_root/etc/profile.d/conda.sh"
  if [ ! -f "$occn_conda_init" ]; then
    echo "OCCN could not find Conda at $occn_conda_root. Follow the setup in README.md or set CONDA_ROOT." >&2
    return 1 2>/dev/null || exit 1
  fi
  if ! . "$occn_conda_init" || ! conda activate "$occn_target_env"; then
    echo "OCCN could not activate '$occn_target_env'. Create the environment as described in README.md." >&2
    return 1 2>/dev/null || exit 1
  fi
fi
unset occn_target_env occn_conda_root occn_conda_init

if [ -d "${CUDA_HOME}/bin" ]; then
  export PATH="${CUDA_HOME}/bin:${PATH}"
fi
export DINO_CKPT="${DINO_CKPT:-${OCCN_ROOT}/pretrained/dino_vitbase8_pretrain.pth}"
export POINTMAE_CKPT="${POINTMAE_CKPT:-${OCCN_ROOT}/pretrained/pointmae_pretrain.pth}"
export DISABLE_POINTNET2_EXT="${DISABLE_POINTNET2_EXT:-0}"
export PYTHONPATH="${OCCN_CODE_ROOT}:${OCCN_CODE_ROOT}/Pointnet2_PyTorch/pointnet2_ops_lib${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
