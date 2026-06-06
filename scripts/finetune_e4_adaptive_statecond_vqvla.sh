#!/bin/bash
set -euo pipefail

# Fine-tune VQ-VLA with an E4 adaptive-granularity state-conditioned tokenizer.
# The VLA target remains the full 4-token sequence; adaptive group selection is
# activated during evaluation/inference.
#
# Usage:
#   bash scripts/finetune_e4_adaptive_statecond_vqvla.sh [DATA_ROOT_DIR] [VQVAE_CKPT] [RUN_NAME]

PROJECT_ROOT=${PROJECT_ROOT:-/home/fh/VQ-VLA-main}
DATA_ROOT_DIR=${1:-${PROJECT_ROOT}/datasets/open-x-embodiment}
VQVAE_CKPT=${2:-}
RUN_NAME=${3:-e4_adaptive_statecond_vla_ft_$(date +%Y%m%d_%H%M%S)}

if [[ -z "${VQVAE_CKPT}" ]]; then
  echo "[ERROR] Pass the E4 tokenizer checkpoint path as the second argument." >&2
  echo "        Example: outputs/libero_90_no_noops/<e4_run>/checkpoint-100000.pth" >&2
  exit 1
fi

cd "${PROJECT_ROOT}"

bash scripts/finetune_e3_state_conditioned_vqvla.sh \
  "${DATA_ROOT_DIR}" \
  "${VQVAE_CKPT}" \
  "${RUN_NAME}"
