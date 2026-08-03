#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"
  set +a
fi

TASK="${1:-${TASK:-longvideobench_val_v}}"
R_RATIO="${2:-${R_RATIO:-0.25}}"
PYTHON_BIN="${PYTHON_BIN:-python}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-flash_attention_2}"
MODEL_ARGS="${MODEL_ARGS:-pretrained=lmms-lab/llava-onevision-qwen2-7b-ov,conv_template=qwen_1_5,model_name=llava_qwen,attn_implementation=${ATTN_IMPLEMENTATION}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/logs/gstep}"
GSTEP_SIGMA_T="${GSTEP_SIGMA_T:-1.0}"
GSTEP_ALPHA="${GSTEP_ALPHA:-0.5}"
GSTEP_EPS="${GSTEP_EPS:-1e-6}"
GSTEP_FPS_BACKEND="${GSTEP_FPS_BACKEND:-torch}"
DISABLE_P2P="${DISABLE_P2P:-0}"
NCCL_SAFE_MODE="${NCCL_SAFE_MODE:-0}"

export PYTHONPATH="${REPO_ROOT}/lmms-eval:${REPO_ROOT}:${PYTHONPATH:-}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

if [[ "${DISABLE_P2P}" == "1" ]]; then
  export NCCL_P2P_DISABLE=1
fi

if [[ "${NCCL_SAFE_MODE}" == "1" ]]; then
  export NCCL_P2P_LEVEL=LOC
  export NCCL_IB_DISABLE=1
  export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
  export TORCH_NCCL_BLOCKING_WAIT=1
  export NCCL_TIMEOUT=1800
  export CUDA_DEVICE_MAX_CONNECTIONS=1
fi

ratio_tag="${R_RATIO//./p}"
timestamp="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
run_name="${RUN_NAME:-gstep_${TASK}_rratio${ratio_tag}}"
run_root="${OUTPUT_ROOT}/${timestamp}"
output_dir="${run_root}/${run_name}"
log_dir="${run_root}/console_logs"
log_file="${log_dir}/${run_name}.log"
mkdir -p "${output_dir}" "${log_dir}"

limit_args=()
if [[ -n "${LIMIT:-}" ]]; then
  limit_args+=(--limit "${LIMIT}")
fi

echo "[GSTEP] task=${TASK} R_RATIO=${R_RATIO} sigma_t=${GSTEP_SIGMA_T} alpha=${GSTEP_ALPHA} fps_backend=${GSTEP_FPS_BACKEND}" | tee "${log_file}"
echo "[GSTEP] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} NUM_PROCESSES=${NUM_PROCESSES}" | tee -a "${log_file}"

cd "${REPO_ROOT}"
env \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  COMPRESSOR=gstep \
  R_RATIO="${R_RATIO}" \
  GSTEP_SIGMA_T="${GSTEP_SIGMA_T}" \
  GSTEP_ALPHA="${GSTEP_ALPHA}" \
  GSTEP_EPS="${GSTEP_EPS}" \
  GSTEP_FPS_BACKEND="${GSTEP_FPS_BACKEND}" \
  "${PYTHON_BIN}" -m accelerate.commands.launch \
    --num_processes="${NUM_PROCESSES}" \
    -m lmms_eval \
    --model llava_onevision \
    --model_args "${MODEL_ARGS}" \
    --tasks "${TASK}" \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix "${run_name}" \
    --output_path "${output_dir}" \
    "${limit_args[@]}" \
    2>&1 | tee -a "${log_file}"

if grep -q "Error during evaluation:" "${log_file}"; then
  echo "[GSTEP] evaluation failed; inspect ${log_file}" | tee -a "${log_file}" >&2
  exit 1
fi

echo "[GSTEP] completed: ${output_dir}" | tee -a "${log_file}"
