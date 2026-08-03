#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TASKS_RAW="${TASKS:-videomme,mlvu_dev,longvideobench_val_v,mvbench,egoschema}"
RATIOS_RAW="${R_RATIO_LIST:-0.25,0.20,0.15,0.10}"

export RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
export GSTEP_SIGMA_T="${GSTEP_SIGMA_T:-1.0}"
export GSTEP_ALPHA="${GSTEP_ALPHA:-0.5}"
export GSTEP_FPS_BACKEND="${GSTEP_FPS_BACKEND:-torch}"

IFS=',' read -r -a tasks <<< "${TASKS_RAW}"
IFS=',' read -r -a ratios <<< "${RATIOS_RAW}"

for ratio in "${ratios[@]}"; do
  for task in "${tasks[@]}"; do
    bash "${SCRIPT_DIR}/run_gstep_qwen3_single.sh" "${task}" "${ratio}"
  done
done
