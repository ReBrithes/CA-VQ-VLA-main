#!/bin/bash
set -euo pipefail

# E4 / Innovation-2 tokenizer calibration:
# E3 state-conditioned tokenizer + uncertainty/adaptive VQ granularity.
#
# Default mode is decoder-only calibration. It keeps the E3 token assignment
# stable, enables structured residual-VQ dropout, and trains the decoder to
# reconstruct action chunks from a variable number of active VQ groups.
#
# Usage:
#   bash scripts/train_e4_adaptive_statecond_action_vqvae.sh [DATA_ROOT_DIR] [INIT_CHECKPOINT] [RUN_NAME]

PROJECT_ROOT=${PROJECT_ROOT:-/home/fh/VQ-VLA-main}
DATA_ROOT_DIR=${1:-${PROJECT_ROOT}/datasets/open-x-embodiment}
INIT_CHECKPOINT=${2:-${PROJECT_ROOT}/outputs/libero_90_no_noops/e3_statecond_anchor_stateonly_10k_20260512_153253/checkpoint-10000.pth}
RUN_NAME=${3:-e4_adaptive_statecond_libero90_$(date +%Y%m%d_%H%M%S)}
DATASET_NAME=${DATASET_NAME:-libero_90_no_noops}

export BATCH_SIZE=${BATCH_SIZE:-1024}
export STEPS=${STEPS:-100000}
export LR=${LR:-2e-5}
export ZERO_INIT_STATE_CONDITION=${ZERO_INIT_STATE_CONDITION:-false}
export ZERO_ANCHOR_STATE_CONDITION=${ZERO_ANCHOR_STATE_CONDITION:-true}
export TRAIN_STATE_CONDITION_ONLY=${TRAIN_STATE_CONDITION_ONLY:-false}
export USE_ADAPTIVE_TOKEN_GRANULARITY=${USE_ADAPTIVE_TOKEN_GRANULARITY:-true}
export ADAPTIVE_MIN_VQ_GROUPS=${ADAPTIVE_MIN_VQ_GROUPS:-2}
export ADAPTIVE_DROPOUT_MULTIPLE_OF=${ADAPTIVE_DROPOUT_MULTIPLE_OF:-1}
export TRAIN_ADAPTIVE_DECODER_ONLY=${TRAIN_ADAPTIVE_DECODER_ONLY:-true}

cd "${PROJECT_ROOT}"

if [[ ! -d "${DATA_ROOT_DIR}" ]]; then
  echo "[ERROR] Data root directory not found: ${DATA_ROOT_DIR}" >&2
  exit 1
fi

if [[ ! -f "${INIT_CHECKPOINT}" ]]; then
  echo "[ERROR] Init tokenizer checkpoint not found: ${INIT_CHECKPOINT}" >&2
  exit 1
fi

echo "[INFO] Starting E4 adaptive-granularity tokenizer calibration"
echo "[INFO] DATASET_NAME=${DATASET_NAME}"
echo "[INFO] DATA_ROOT_DIR=${DATA_ROOT_DIR}"
echo "[INFO] INIT_CHECKPOINT=${INIT_CHECKPOINT}"
echo "[INFO] RUN_NAME=${RUN_NAME}"
echo "[INFO] STEPS=${STEPS}, LR=${LR}, BATCH_SIZE=${BATCH_SIZE}"
echo "[INFO] ADAPTIVE_MIN_VQ_GROUPS=${ADAPTIVE_MIN_VQ_GROUPS}"
echo "[INFO] TRAIN_ADAPTIVE_DECODER_ONLY=${TRAIN_ADAPTIVE_DECODER_ONLY}"

bash scripts/train_state_conditioned_action_vqvae.sh \
  "${DATASET_NAME}" \
  "${RUN_NAME}" \
  "${DATA_ROOT_DIR}" \
  "${INIT_CHECKPOINT}"
