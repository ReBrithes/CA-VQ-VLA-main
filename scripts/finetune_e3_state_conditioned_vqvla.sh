#!/bin/bash
set -euo pipefail

# E3 Ours-Cond: fine-tune VQ-VLA with the state-conditioned action tokenizer.
#
# Usage:
#   bash scripts/finetune_e3_state_conditioned_vqvla.sh [DATA_ROOT_DIR] [VQVAE_CKPT] [RUN_NAME]
#
# Example:
#   bash scripts/finetune_e3_state_conditioned_vqvla.sh \
#     /home/fh/VQ-VLA-main/datasets/open-x-embodiment \
#     /home/fh/VQ-VLA-main/outputs/libero_90_no_noops/e3_statecond_libero90_20260507_122225/checkpoint.pth \
#     e3_statecond_vla_ft

PROJECT_ROOT=${PROJECT_ROOT:-/home/fh/VQ-VLA-main}
DATA_ROOT_DIR=${1:-${PROJECT_ROOT}/datasets/open-x-embodiment}
VQVAE_CKPT=${2:-${PROJECT_ROOT}/outputs/libero_90_no_noops/e3_statecond_libero90_20260507_122225/checkpoint.pth}
RUN_NAME=${3:-e3_statecond_vla_ft_$(date +%Y%m%d_%H%M%S)}

VLA_PATH=${VLA_PATH:-openvla/openvla-7b}
DATASET_NAME=${DATASET_NAME:-libero_90_no_noops}
RUN_ROOT_DIR=${RUN_ROOT_DIR:-${PROJECT_ROOT}/runs/${RUN_NAME}}
ADAPTER_TMP_DIR=${ADAPTER_TMP_DIR:-${PROJECT_ROOT}/adapter-tmp/${RUN_NAME}}
LOG_DIR=${LOG_DIR:-${PROJECT_ROOT}/logs}
LOG_FILE=${LOG_DIR}/${RUN_NAME}.log

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
BATCH_SIZE=${BATCH_SIZE:-16}
GRAD_ACCUMULATION_STEPS=${GRAD_ACCUMULATION_STEPS:-1}
LEARNING_RATE=${LEARNING_RATE:-5e-4}
MAX_STEPS=${MAX_STEPS:-400000}
SAVE_STEPS=${SAVE_STEPS:-25000}
LORA_RANK=${LORA_RANK:-32}
STATE_CONDITION_DIM=${STATE_CONDITION_DIM:-9}
ZERO_ANCHOR_STATE_CONDITION=${ZERO_ANCHOR_STATE_CONDITION:-true}
TORCHRUN_BIN=${TORCHRUN_BIN:-torchrun}

mkdir -p "${LOG_DIR}" "${RUN_ROOT_DIR}" "${ADAPTER_TMP_DIR}"

if [[ ! -f "${VQVAE_CKPT}" ]]; then
  echo "[ERROR] VQVAE checkpoint not found: ${VQVAE_CKPT}" >&2
  echo "        Pass the checkpoint path as the second argument." >&2
  exit 1
fi

if [[ ! -d "${DATA_ROOT_DIR}" ]]; then
  echo "[ERROR] Data root directory not found: ${DATA_ROOT_DIR}" >&2
  echo "        Pass the RLDS data root as the first argument." >&2
  exit 1
fi

cd "${PROJECT_ROOT}"

echo "[INFO] Starting E3 state-conditioned VQ-VLA fine-tuning"
echo "[INFO] PROJECT_ROOT=${PROJECT_ROOT}"
echo "[INFO] DATA_ROOT_DIR=${DATA_ROOT_DIR}"
echo "[INFO] DATASET_NAME=${DATASET_NAME}"
echo "[INFO] VQVAE_CKPT=${VQVAE_CKPT}"
echo "[INFO] VLA_PATH=${VLA_PATH}"
echo "[INFO] RUN_ROOT_DIR=${RUN_ROOT_DIR}"
echo "[INFO] LOG_FILE=${LOG_FILE}"

export CUDA_VISIBLE_DEVICES
export WANDB_MODE=${WANDB_MODE:-offline}
export TOKENIZERS_PARALLELISM=false
export PYTHONBREAKPOINT=${PYTHONBREAKPOINT:-0}

"${TORCHRUN_BIN}" --standalone --nnodes 1 --nproc-per-node 1 \
  vla-scripts/finetune_vqvla.py \
  --vla_path "${VLA_PATH}" \
  --data_root_dir "${DATA_ROOT_DIR}" \
  --dataset_name "${DATASET_NAME}" \
  --run_root_dir "${RUN_ROOT_DIR}" \
  --adapter_tmp_dir "${ADAPTER_TMP_DIR}" \
  --lora_rank "${LORA_RANK}" \
  --batch_size "${BATCH_SIZE}" \
  --grad_accumulation_steps "${GRAD_ACCUMULATION_STEPS}" \
  --learning_rate "${LEARNING_RATE}" \
  --image_aug True \
  --max_steps "${MAX_STEPS}" \
  --save_steps "${SAVE_STEPS}" \
  --checkpoint_path "${VQVAE_CKPT}" \
  --use_state_conditioned_tokenizer True \
  --state_condition_dim "${STATE_CONDITION_DIM}" \
  --zero_anchor_state_condition "${ZERO_ANCHOR_STATE_CONDITION}" \
  --run_id_note "${RUN_NAME}" \
  2>&1 | tee "${LOG_FILE}"
