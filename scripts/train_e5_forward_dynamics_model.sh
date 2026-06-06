#!/bin/bash
set -euo pipefail

# E5 / Innovation-3 stage 1:
# Train the frozen forward dynamics model used for dynamics-consistency
# tokenizer calibration.
#
# Usage:
#   bash scripts/train_e5_forward_dynamics_model.sh [DATA_ROOT_DIR] [RUN_NAME]

PROJECT_ROOT=${PROJECT_ROOT:-/home/fh/VQ-VLA-main}
DATA_ROOT_DIR=${1:-${PROJECT_ROOT}/datasets/open-x-embodiment}
RUN_NAME=${2:-e5_forward_dynamics_libero90_$(date +%Y%m%d_%H%M%S)}
DATASET_NAME=${DATASET_NAME:-libero_90_no_noops}

BATCH_SIZE=${BATCH_SIZE:-1024}
STEPS=${STEPS:-50000}
LR=${LR:-1e-3}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-4}
HIDDEN_DIM=${HIDDEN_DIM:-256}
NUM_LAYERS=${NUM_LAYERS:-3}
SHUFFLE_BUFFER_SIZE=${SHUFFLE_BUFFER_SIZE:-200000}
PRINT_FREQ=${PRINT_FREQ:-100}
SAVE_FREQ=${SAVE_FREQ:-5000}
DYNAMICS_TARGET_OFFSET=${DYNAMICS_TARGET_OFFSET:--1}
STATE_LOSS_MASK=${STATE_LOSS_MASK:-}
PREDICT_DELTA=${PREDICT_DELTA:-true}
PYTHON_BIN=${PYTHON_BIN:-python}
DEVICE=${DEVICE:-cuda}

cd "${PROJECT_ROOT}"

if [[ ! -d "${DATA_ROOT_DIR}" ]]; then
  echo "[ERROR] Data root directory not found: ${DATA_ROOT_DIR}" >&2
  exit 1
fi

PREDICT_DELTA_ARGS=()
if [[ "${PREDICT_DELTA}" == "true" || "${PREDICT_DELTA}" == "1" ]]; then
  PREDICT_DELTA_ARGS+=(--predict_delta)
else
  PREDICT_DELTA_ARGS+=(--no_predict_delta)
fi

echo "[INFO] Starting E5 forward dynamics training"
echo "[INFO] DATASET_NAME=${DATASET_NAME}"
echo "[INFO] DATA_ROOT_DIR=${DATA_ROOT_DIR}"
echo "[INFO] RUN_NAME=${RUN_NAME}"
echo "[INFO] STEPS=${STEPS}, LR=${LR}, BATCH_SIZE=${BATCH_SIZE}"
echo "[INFO] SHUFFLE_BUFFER_SIZE=${SHUFFLE_BUFFER_SIZE}, PRINT_FREQ=${PRINT_FREQ}, SAVE_FREQ=${SAVE_FREQ}"
echo "[INFO] DEVICE=${DEVICE}"

"${PYTHON_BIN}" -u train_vae/scripts/train_dynamics_model.py \
  --data_root_dir "${DATA_ROOT_DIR}" \
  --train_dataset_name "${DATASET_NAME}" \
  --output_dir outputs \
  --run_name "${RUN_NAME}" \
  --batch_size "${BATCH_SIZE}" \
  --total_steps "${STEPS}" \
  --shuffle_buffer_size "${SHUFFLE_BUFFER_SIZE}" \
  --device "${DEVICE}" \
  --lr "${LR}" \
  --weight_decay "${WEIGHT_DECAY}" \
  --print_freq "${PRINT_FREQ}" \
  --save_freq "${SAVE_FREQ}" \
  --hidden_dim "${HIDDEN_DIM}" \
  --num_layers "${NUM_LAYERS}" \
  --dynamics_target_offset "${DYNAMICS_TARGET_OFFSET}" \
  --state_loss_mask "${STATE_LOSS_MASK}" \
  "${PREDICT_DELTA_ARGS[@]}"
