#!/usr/bin/env bash
# Runtime bootstrap for OCCN: Observable-Conditioned Complementary Normality.
OCCN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OCCN_ROOT="${OCCN_ROOT:-${OCCN_DIR}}"
export OCCN_CODE_ROOT="${OCCN_CODE_ROOT:-${OCCN_ROOT}/code}"
export MAD_ROOT="${MAD_ROOT:-${OCCN_DIR}}"
export CONDA_ROOT="${CONDA_ROOT:-/root/miniconda3}"
export CONDA_ENV="${CONDA_ENV:-base}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [ -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]; then
  . "${CONDA_ROOT}/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
elif command -v conda >/dev/null 2>&1; then
  conda activate "${CONDA_ENV}"
fi
if [ -d "${CUDA_HOME}/bin" ]; then
  export PATH="${CUDA_HOME}/bin:${PATH}"
fi
export DINO_CKPT="${DINO_CKPT:-${OCCN_ROOT}/pretrained/dino_vitbase8_pretrain.pth}"
export POINTMAE_CKPT="${POINTMAE_CKPT:-${OCCN_ROOT}/pretrained/pointmae_pretrain.pth}"
export DISABLE_POINTNET2_EXT="${DISABLE_POINTNET2_EXT:-0}"
export PYTHONPATH="${OCCN_CODE_ROOT}:${OCCN_CODE_ROOT}/Pointnet2_PyTorch/pointnet2_ops_lib${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
