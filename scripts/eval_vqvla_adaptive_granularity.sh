#!/bin/bash
set -euo pipefail

# Evaluate VQ-VLA with uncertainty-driven adaptive residual-VQ granularity.
#
# Quick sanity default:
#   MAX_TASKS=20 NUM_TRIALS_PER_TASK=1
#
# Formal LIBERO-90 setting:
#   MAX_TASKS=-1 NUM_TRIALS_PER_TASK=3 bash scripts/eval_vqvla_adaptive_granularity.sh ...
#
# Usage:
#   bash scripts/eval_vqvla_adaptive_granularity.sh [VLA_CKPT_DIR] [VQVAE_CKPT] [RUN_NOTE]

PROJECT_ROOT=${PROJECT_ROOT:-/home/fh/VQ-VLA-main}
VLA_CKPT=${1:-}
VQVAE_CKPT=${2:-}
RUN_NOTE=${3:-adaptive_granularity_$(date +%Y%m%d_%H%M%S)}

TASK_SUITE=${TASK_SUITE:-libero_90}
NUM_TRIALS_PER_TASK=${NUM_TRIALS_PER_TASK:-1}
MAX_TASKS=${MAX_TASKS:-20}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
LOCAL_LOG_DIR=${LOCAL_LOG_DIR:-${PROJECT_ROOT}/experiments/logs/adaptive_granularity}
PYTHON_BIN=${PYTHON_BIN:-python}

USE_ADAPTIVE_GRANULARITY=${USE_ADAPTIVE_GRANULARITY:-true}
ADAPTIVE_MIN_VQ_GROUPS=${ADAPTIVE_MIN_VQ_GROUPS:-2}
ADAPTIVE_MAX_VQ_GROUPS=${ADAPTIVE_MAX_VQ_GROUPS:--1}
ADAPTIVE_ENTROPY_LOW=${ADAPTIVE_ENTROPY_LOW:-0.2}
ADAPTIVE_ENTROPY_HIGH=${ADAPTIVE_ENTROPY_HIGH:-0.8}
ZERO_ANCHOR_STATE_CONDITION=${ZERO_ANCHOR_STATE_CONDITION:-true}
VQVLA_LOG_ADAPTIVE_GROUPS=${VQVLA_LOG_ADAPTIVE_GROUPS:-true}
VQVLA_LOG_ADAPTIVE_GROUPS_LIMIT=${VQVLA_LOG_ADAPTIVE_GROUPS_LIMIT:-20}

if [[ -z "${VLA_CKPT}" || ! -d "${VLA_CKPT}" ]]; then
  echo "[ERROR] VLA checkpoint directory not found: ${VLA_CKPT}" >&2
  exit 1
fi

if [[ -z "${VQVAE_CKPT}" || ! -f "${VQVAE_CKPT}" ]]; then
  echo "[ERROR] VQVAE checkpoint not found: ${VQVAE_CKPT}" >&2
  exit 1
fi

cd "${PROJECT_ROOT}"
mkdir -p "${LOCAL_LOG_DIR}"

export CUDA_VISIBLE_DEVICES
export VQVLA_LOG_ADAPTIVE_GROUPS
export VQVLA_LOG_ADAPTIVE_GROUPS_LIMIT
export TOKENIZERS_PARALLELISM=false
export PYTHONBREAKPOINT=${PYTHONBREAKPOINT:-0}

echo "[INFO] Starting adaptive-granularity evaluation"
echo "[INFO] VLA_CKPT=${VLA_CKPT}"
echo "[INFO] VQVAE_CKPT=${VQVAE_CKPT}"
echo "[INFO] TASK_SUITE=${TASK_SUITE}, MAX_TASKS=${MAX_TASKS}, NUM_TRIALS_PER_TASK=${NUM_TRIALS_PER_TASK}"
echo "[INFO] USE_ADAPTIVE_GRANULARITY=${USE_ADAPTIVE_GRANULARITY}"
echo "[INFO] ACTIVE_GROUPS min=${ADAPTIVE_MIN_VQ_GROUPS}, max=${ADAPTIVE_MAX_VQ_GROUPS}"
echo "[INFO] ENTROPY low=${ADAPTIVE_ENTROPY_LOW}, high=${ADAPTIVE_ENTROPY_HIGH}"

"${PYTHON_BIN}" experiments/robot/libero/run_libero_eval_vq_vla.py \
  --model_family vqvla \
  --pretrained_checkpoint "${VLA_CKPT}" \
  --vqvae_ckpt "${VQVAE_CKPT}" \
  --task_suite_name "${TASK_SUITE}" \
  --num_trials_per_task "${NUM_TRIALS_PER_TASK}" \
  --max_tasks "${MAX_TASKS}" \
  --center_crop True \
  --run_id_note "${RUN_NOTE}" \
  --local_log_dir "${LOCAL_LOG_DIR}" \
  --zero_anchor_state_condition "${ZERO_ANCHOR_STATE_CONDITION}" \
  --use_adaptive_granularity "${USE_ADAPTIVE_GRANULARITY}" \
  --adaptive_min_vq_groups "${ADAPTIVE_MIN_VQ_GROUPS}" \
  --adaptive_max_vq_groups "${ADAPTIVE_MAX_VQ_GROUPS}" \
  --adaptive_entropy_low "${ADAPTIVE_ENTROPY_LOW}" \
  --adaptive_entropy_high "${ADAPTIVE_ENTROPY_HIGH}"
