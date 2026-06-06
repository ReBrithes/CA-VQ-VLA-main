#!/bin/bash
set -euo pipefail

# Quick Innovation-2 budget sweep for E4 adaptive granularity.
#
# It evaluates the same VLA/tokenizer checkpoints under fixed coarse budgets
# and entropy-driven adaptive budgets, then logs both success rate and the
# average number of active residual-VQ groups.
#
# Usage:
#   bash scripts/sweep_e4_adaptive_granularity_eval.sh [VLA_CKPT_DIR] [VQVAE_CKPT] [RUN_PREFIX]

PROJECT_ROOT=${PROJECT_ROOT:-/home/fh/VQ-VLA-main}
VLA_CKPT=${1:-}
VQVAE_CKPT=${2:-}
RUN_PREFIX=${3:-e4_adaptive_budget_sweep_$(date +%Y%m%d_%H%M%S)}

MAX_TASKS=${MAX_TASKS:-20}
NUM_TRIALS_PER_TASK=${NUM_TRIALS_PER_TASK:-1}
TASK_SUITE=${TASK_SUITE:-libero_90}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

if [[ -z "${VLA_CKPT}" || ! -d "${VLA_CKPT}" ]]; then
  echo "[ERROR] VLA checkpoint directory not found: ${VLA_CKPT}" >&2
  exit 1
fi

if [[ -z "${VQVAE_CKPT}" || ! -f "${VQVAE_CKPT}" ]]; then
  echo "[ERROR] VQVAE checkpoint not found: ${VQVAE_CKPT}" >&2
  exit 1
fi

cd "${PROJECT_ROOT}"

run_eval() {
  local note="$1"
  local min_groups="$2"
  local max_groups="$3"
  local entropy_low="$4"
  local entropy_high="$5"

  echo "[INFO] Running ${note}: min=${min_groups}, max=${max_groups}, low=${entropy_low}, high=${entropy_high}"
  TASK_SUITE="${TASK_SUITE}" \
  MAX_TASKS="${MAX_TASKS}" \
  NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK}" \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  USE_ADAPTIVE_GRANULARITY=true \
  ADAPTIVE_MIN_VQ_GROUPS="${min_groups}" \
  ADAPTIVE_MAX_VQ_GROUPS="${max_groups}" \
  ADAPTIVE_ENTROPY_LOW="${entropy_low}" \
  ADAPTIVE_ENTROPY_HIGH="${entropy_high}" \
  bash scripts/eval_vqvla_adaptive_granularity.sh \
    "${VLA_CKPT}" \
    "${VQVAE_CKPT}" \
    "${RUN_PREFIX}_${note}"
}

run_eval "fixed2" 2 2 0.0 1.0
run_eval "fixed3" 3 3 0.0 1.0
run_eval "fixed4" 4 4 0.0 1.0
run_eval "adaptive2to4" 2 4 "${ADAPTIVE_ENTROPY_LOW:-0.2}" "${ADAPTIVE_ENTROPY_HIGH:-0.8}"
