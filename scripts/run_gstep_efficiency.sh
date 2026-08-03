#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Configuration used for the LLaVA-OV-7B LongVideoBench efficiency table.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
export NUM_PROCESSES="${NUM_PROCESSES:-6}"
# The published efficiency setup uses A100 GPUs. Override this on other architectures.
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"
export GSTEP_FPS_BACKEND=cuda
export GSTEP_SIGMA_T=1.0
export GSTEP_ALPHA=0.5
export DISABLE_P2P=1
export NCCL_SAFE_MODE=1
export CUDA_MODULE_LOADING="${CUDA_MODULE_LOADING:-LAZY}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export DECORD_EOF_RETRY_MAX="${DECORD_EOF_RETRY_MAX:-20480}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-backend:cudaMallocAsync,expandable_segments:True,max_split_size_mb:256,garbage_collection_threshold:0.9}"

for ratio in 0.25 0.15; do
  if [[ "${ratio}" == "0.25" ]]; then
    export OMP_NUM_THREADS=12
  else
    export OMP_NUM_THREADS=8
  fi
  bash "${SCRIPT_DIR}/run_gstep_single.sh" longvideobench_val_v "${ratio}"
done
