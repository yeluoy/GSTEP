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

TASK="${1:-${TASK:-videomme}}"
R_RATIO="${2:-${R_RATIO:-0.25}}"

case "${TASK}" in
  videomme|mlvu_dev|longvideobench_val_v|mvbench|egoschema) ;;
  *)
    echo "Unsupported task: ${TASK}" >&2
    exit 2
    ;;
esac

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"
PRETRAINED="${PRETRAINED:-Qwen/Qwen2.5-VL-7B-Instruct}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-flash_attention_2}"
MAX_NUM_FRAMES="${MAX_NUM_FRAMES:-32}"
MIN_PIXELS="${MIN_PIXELS:-200704}"
MAX_PIXELS="${MAX_PIXELS:-1605632}"
MODEL_ARGS="${MODEL_ARGS:-pretrained=${PRETRAINED},attn_implementation=${ATTN_IMPLEMENTATION},max_num_frames=${MAX_NUM_FRAMES},min_pixels=${MIN_PIXELS},max_pixels=${MAX_PIXELS}}"

GSTEP_SIGMA_T="${GSTEP_SIGMA_T:-1.0}"
GSTEP_ALPHA="${GSTEP_ALPHA:-0.5}"
GSTEP_EPS="${GSTEP_EPS:-1e-6}"
GSTEP_FPS_BACKEND="${GSTEP_FPS_BACKEND:-torch}"
GSTEP_DEBUG="${GSTEP_DEBUG:-0}"

DISABLE_DDP_EVAL="${DISABLE_DDP_EVAL:-1}"
DISABLE_P2P="${DISABLE_P2P:-1}"
NCCL_SAFE_MODE="${NCCL_SAFE_MODE:-1}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-0}"

export PYTHONPATH="${REPO_ROOT}/lmms-eval:${REPO_ROOT}:${PYTHONPATH:-}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export DISABLE_DDP_EVAL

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
run_name="${RUN_NAME:-gstep_qwen25_${TASK}_rratio${ratio_tag}}"
output_root="${OUTPUT_ROOT:-${REPO_ROOT}/logs/gstep_qwen25}"
run_root="${output_root}/${timestamp}"
output_dir="${run_root}/${run_name}"
log_dir="${run_root}/console_logs"
log_file="${log_dir}/${run_name}.log"
mkdir -p "${output_dir}" "${log_dir}"

limit_args=()
if [[ -n "${LIMIT:-}" ]]; then
  limit_args+=(--limit "${LIMIT}")
fi

echo "[GSTEP/Qwen2.5-VL] task=${TASK} R_RATIO=${R_RATIO} sigma_t=${GSTEP_SIGMA_T} alpha=${GSTEP_ALPHA} fps_backend=${GSTEP_FPS_BACKEND}" | tee "${log_file}"
echo "[GSTEP/Qwen2.5-VL] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} NUM_PROCESSES=${NUM_PROCESSES}" | tee -a "${log_file}"

cd "${REPO_ROOT}"
env \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  COMPRESSOR=gstep \
  R_RATIO="${R_RATIO}" \
  GSTEP_SIGMA_T="${GSTEP_SIGMA_T}" \
  GSTEP_ALPHA="${GSTEP_ALPHA}" \
  GSTEP_EPS="${GSTEP_EPS}" \
  GSTEP_FPS_BACKEND="${GSTEP_FPS_BACKEND}" \
  GSTEP_DEBUG="${GSTEP_DEBUG}" \
  "${PYTHON_BIN}" -m accelerate.commands.launch \
    --num_processes="${NUM_PROCESSES}" \
    --num_machines=1 \
    --main_process_port="${MAIN_PROCESS_PORT}" \
    -m lmms_eval \
    --model qwen2_5_vl \
    --model_args "${MODEL_ARGS}" \
    --tasks "${TASK}" \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix "${run_name}" \
    --output_path "${output_dir}" \
    "${limit_args[@]}" \
    2>&1 | tee -a "${log_file}"

if grep -q "Error during evaluation:" "${log_file}"; then
  echo "[GSTEP/Qwen2.5-VL] evaluation failed; inspect ${log_file}" | tee -a "${log_file}" >&2
  exit 1
fi

echo "[GSTEP/Qwen2.5-VL] completed: ${output_dir}" | tee -a "${log_file}"
