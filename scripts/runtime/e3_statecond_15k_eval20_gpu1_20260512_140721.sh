#!/usr/bin/env bash
set -uo pipefail
cd /home/fh/VQ-VLA-main
source /home/fh/anaconda3/etc/profile.d/conda.sh
conda activate vqvla_paperstack
export CUDA_VISIBLE_DEVICES=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=offline
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "SESSION=e3_statecond_15k_eval20_gpu1_20260512_140721"
echo "START_TIME=$(date '+%F %T %Z')"
echo "MODEL_DIR=/home/fh/VQ-VLA-main/runs_e3_statecond_15k/openvla-7b+libero_90_no_noops+b16+lr-0.0001+lora-r8+dropout-0.0+q-4bit+statecond--e3_statecond_15k--image_aug--as5--test"
echo "VQVAE_CKPT=/home/fh/VQ-VLA-main/outputs/libero_90_no_noops/e3_statecond_libero90_20260507_122225/checkpoint-400000.pth"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
python experiments/robot/libero/run_libero_eval_vq_vla.py \
  --model_family vqvla \
  --pretrained_checkpoint "/home/fh/VQ-VLA-main/runs_e3_statecond_15k/openvla-7b+libero_90_no_noops+b16+lr-0.0001+lora-r8+dropout-0.0+q-4bit+statecond--e3_statecond_15k--image_aug--as5--test" \
  --task_suite_name libero_90 \
  --num_trials_per_task 1 \
  --max_tasks 20 \
  --center_crop True \
  --use_wandb False \
  --local_log_dir "/home/fh/VQ-VLA-main/experiments/logs/libero90_e3_statecond_15k_20tasks_20260512_140721" \
  --vqvae_ckpt "/home/fh/VQ-VLA-main/outputs/libero_90_no_noops/e3_statecond_libero90_20260507_122225/checkpoint-400000.pth" \
  --run_id_note e3_statecond_15k_20tasks
CODE=$?
echo "END_TIME=$(date '+%F %T %Z')"
echo "EXIT_CODE:$CODE"
exit $CODE
