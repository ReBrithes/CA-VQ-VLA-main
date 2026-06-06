#!/usr/bin/env bash
set -u
cd /home/fh/VQ-VLA-main
source /home/fh/anaconda3/etc/profile.d/conda.sh
conda activate vqvla_paperstack
export CUDA_VISIBLE_DEVICES=0
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
{
  echo START_TIME=$(date "+%F %T %Z")
  echo SESSION=e3_statecond_vla_15k_20260510_025900
  echo LOG=/home/fh/VQ-VLA-main/logs/e3_statecond_vla_15k_20260510_025900.log
  echo CHECKPOINT=/home/fh/VQ-VLA-main/outputs/libero_90_no_noops/e3_statecond_libero90_20260507_122225/checkpoint-400000.pth
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader
} >> "/home/fh/VQ-VLA-main/logs/e3_statecond_vla_15k_20260510_025900.log" 2>&1

torchrun --standalone --nnodes 1 --nproc-per-node 1 vla-scripts/finetune_vqvla.py   --vla_path /home/fh/weights/openvla-7b   --data_root_dir /home/fh/datasets/libero_90_rlds   --dataset_name libero_90_no_noops   --run_root_dir /home/fh/VQ-VLA-main/runs_e3_statecond_15k   --adapter_tmp_dir /home/fh/VQ-VLA-main/adapter_e3_statecond_15k   --use_quantization True   --lora_rank 8   --batch_size 1   --grad_accumulation_steps 16   --learning_rate 1e-4   --max_steps 15000   --save_steps 2500   --image_aug True   --checkpoint_path "/home/fh/VQ-VLA-main/outputs/libero_90_no_noops/e3_statecond_libero90_20260507_122225/checkpoint-400000.pth"   --use_state_conditioned_tokenizer True   --state_condition_dim 9   --run_id_note e3_statecond_15k   >> "/home/fh/VQ-VLA-main/logs/e3_statecond_vla_15k_20260510_025900.log" 2>&1
CODE=$?
echo END_TIME=$(date "+%F %T %Z") >> "/home/fh/VQ-VLA-main/logs/e3_statecond_vla_15k_20260510_025900.log"
echo EXIT_CODE:$CODE >> "/home/fh/VQ-VLA-main/logs/e3_statecond_vla_15k_20260510_025900.log"
