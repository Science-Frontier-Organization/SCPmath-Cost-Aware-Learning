#!/usr/bin/env bash
# Source this from the package root. Do not inherit mixed precision flags.
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 STORY_THREADS=1
export NVIDIA_TF32_OVERRIDE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID
unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE PYTHONOPTIMIZE PYTHONPATH
if [[ -x .venv/bin/python ]]; then
  PY=.venv/bin/python
elif command -v python3.12 >/dev/null 2>&1; then
  PY=python3.12
else
  PY=python3
fi
