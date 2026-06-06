#!/bin/bash
set -euo pipefail

# E5 / Innovation-3 stage 2:
# Calibrate the state-conditioned tokenizer with a frozen forward dynamics
# consistency loss. The default is the lightweight alignment-preserving setting:
# train only the state-conditioning branch, keep dynamics weight small, and add
# an anchor loss to keep the branch close to the E3 warm-start behavior.
#
# Usage:
#   bash scripts/train_e5_dynamics_consistency_action_vqvae.sh [DATA_ROOT_DIR] [DYNAMICS_CKPT] [INIT_CHECKPOINT] [RUN_NAME]

PROJECT_ROOT=${PROJECT_ROOT:-/home/fh/VQ-VLA-main}
DATA_ROOT_DIR=${1:-${PROJECT_ROOT}/datasets/open-x-embodiment}
DYNAMICS_CKPT=${2:-${DYNAMICS_MODEL_PATH:-}}
INIT_CHECKPOINT=${3:-${PROJECT_ROOT}/outputs/libero_90_no_noops/e3_statecond_anchor_stateonly_10k_20260512_153253/checkpoint-10000.pth}
RUN_NAME=${4:-e5_light_dyn_anchor_stateonly_lam0005_5k_$(date +%Y%m%d_%H%M%S)}
DATASET_NAME=${DATASET_NAME:-libero_90_no_noops}

export BATCH_SIZE=${BATCH_SIZE:-1024}
export STEPS=${STEPS:-5000}
export LR=${LR:-1e-5}
export SHUFFLE_BUFFER_SIZE=${SHUFFLE_BUFFER_SIZE:-5000}
export PRINT_FREQ=${PRINT_FREQ:-100}
export SAVE_CKPT_FREQ=${SAVE_CKPT_FREQ:-5000}
export ZERO_INIT_STATE_CONDITION=${ZERO_INIT_STATE_CONDITION:-false}
export ZERO_ANCHOR_STATE_CONDITION=${ZERO_ANCHOR_STATE_CONDITION:-true}
export TRAIN_STATE_CONDITION_ONLY=${TRAIN_STATE_CONDITION_ONLY:-true}
export USE_ADAPTIVE_TOKEN_GRANULARITY=${USE_ADAPTIVE_TOKEN_GRANULARITY:-false}
export TRAIN_ADAPTIVE_DECODER_ONLY=${TRAIN_ADAPTIVE_DECODER_ONLY:-false}
export USE_DYNAMICS_CONSISTENCY=true
export DYNAMICS_MODEL_PATH="${DYNAMICS_CKPT}"
export DYNAMICS_LOSS_WEIGHT=${DYNAMICS_LOSS_WEIGHT:-0.005}
export DYNAMICS_TARGET_OFFSET=${DYNAMICS_TARGET_OFFSET:--1}
export DYNAMICS_HIDDEN_DIM=${DYNAMICS_HIDDEN_DIM:-256}
export DYNAMICS_NUM_LAYERS=${DYNAMICS_NUM_LAYERS:-3}
export DYNAMICS_PREDICT_DELTA=${DYNAMICS_PREDICT_DELTA:-true}
export DYNAMICS_STATE_LOSS_MASK=${DYNAMICS_STATE_LOSS_MASK:-}
export STATE_CONDITION_REG_WEIGHT=${STATE_CONDITION_REG_WEIGHT:-0.0}
export STATE_CONDITION_ANCHOR_WEIGHT=${STATE_CONDITION_ANCHOR_WEIGHT:-0.01}

cd "${PROJECT_ROOT}"

if [[ ! -d "${DATA_ROOT_DIR}" ]]; then
  echo "[ERROR] Data root directory not found: ${DATA_ROOT_DIR}" >&2
  exit 1
fi

if [[ -z "${DYNAMICS_CKPT}" || ! -f "${DYNAMICS_CKPT}" ]]; then
  echo "[ERROR] Forward dynamics checkpoint not found: ${DYNAMICS_CKPT}" >&2
  exit 1
fi

if [[ ! -f "${INIT_CHECKPOINT}" ]]; then
  echo "[ERROR] Init tokenizer checkpoint not found: ${INIT_CHECKPOINT}" >&2
  exit 1
fi

echo "[INFO] Starting E5 dynamics-consistency tokenizer calibration"
echo "[INFO] DATASET_NAME=${DATASET_NAME}"
echo "[INFO] DATA_ROOT_DIR=${DATA_ROOT_DIR}"
echo "[INFO] DYNAMICS_CKPT=${DYNAMICS_CKPT}"
echo "[INFO] INIT_CHECKPOINT=${INIT_CHECKPOINT}"
echo "[INFO] RUN_NAME=${RUN_NAME}"
echo "[INFO] STEPS=${STEPS}, LR=${LR}, BATCH_SIZE=${BATCH_SIZE}"
echo "[INFO] SHUFFLE_BUFFER_SIZE=${SHUFFLE_BUFFER_SIZE}"
echo "[INFO] TRAIN_STATE_CONDITION_ONLY=${TRAIN_STATE_CONDITION_ONLY}"
echo "[INFO] DYNAMICS_LOSS_WEIGHT=${DYNAMICS_LOSS_WEIGHT}"
echo "[INFO] DYNAMICS_STATE_LOSS_MASK=${DYNAMICS_STATE_LOSS_MASK}"
echo "[INFO] STATE_CONDITION_REG_WEIGHT=${STATE_CONDITION_REG_WEIGHT}"
echo "[INFO] STATE_CONDITION_ANCHOR_WEIGHT=${STATE_CONDITION_ANCHOR_WEIGHT}"

bash scripts/train_state_conditioned_action_vqvae.sh \
  "${DATASET_NAME}" \
  "${RUN_NAME}" \
  "${DATA_ROOT_DIR}" \
  "${INIT_CHECKPOINT}"
