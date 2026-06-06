
#!/usr/bin/env bash
set -euo pipefail
cd /home/fh/VQ-VLA-main
source /home/fh/anaconda3/etc/profile.d/conda.sh
conda activate vqvla_paperstack

WATCH_SESSION=watch_5090_autostart
WATCH_LOG=/home/fh/VQ-VLA-main/logs/${WATCH_SESSION}.log
mkdir -p /home/fh/VQ-VLA-main/logs

CURRENT_RUN=/home/fh/VQ-VLA-main/runs_e2_baseline/openvla-7b+libero_90_no_noops+b16+lr-0.0005+lora-r8+dropout-0.0+q-4bit--e2_baseline--image_aug--as5--test
VQ_CKPT=/home/fh/VQ-VLA-main/outputs/libero_90_no_noops/vq_scratch_libero90_20260412_133251/checkpoint-400000.pth

prev_free=""
while true; do
  TS=$(date '+%F %T')
  GPU_INFO=$(nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null || true)
  APP_INFO=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null || true)
  echo "[$TS] GPU_INFO" >> "$WATCH_LOG"
  echo "$GPU_INFO" >> "$WATCH_LOG"
  echo "[$TS] APP_INFO" >> "$WATCH_LOG"
  echo "$APP_INFO" >> "$WATCH_LOG"

  free_gpu=""
  for idx in 0 1; do
    used=$(echo "$GPU_INFO" | awk -F',' -v idx="$idx" '$1+0==idx {gsub(/ /, "", $3); print $3}')
    # Treat as free only if no compute process is bound to this GPU and used memory stays very low.
    has_proc=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory,gpu_uuid --format=csv,noheader,nounits 2>/dev/null | wc -l)
    # simpler explicit per-gpu process check via pmon
    proc_count=$(nvidia-smi pmon -c 1 | awk -v idx="$idx" '$1==idx && $2!="-" {count++} END{print count+0}')
    if [ -z "$used" ]; then used=999999; fi
    if [ "$proc_count" -eq 0 ] && [ "$used" -lt 3000 ]; then
      free_gpu="$idx"
      break
    fi
  done

  if [ -n "$free_gpu" ] && [ "$prev_free" = "$free_gpu" ]; then
    TRAIN_SESSION="e2_continue_5090_auto_gpu${free_gpu}"
    if tmux ls 2>/dev/null | grep -F "$TRAIN_SESSION" >/dev/null; then
      echo "[$TS] Train session $TRAIN_SESSION already exists; watcher exiting." | tee -a "$WATCH_LOG"
      exit 0
    fi
    RUN_TS=$(date +%Y%m%d_%H%M%S)
    TRAIN_LOG=/home/fh/VQ-VLA-main/logs/${TRAIN_SESSION}_${RUN_TS}.log
    echo "[$TS] Launching training on GPU ${free_gpu}; log=$TRAIN_LOG" | tee -a "$WATCH_LOG"
    tmux new-session -d -s "$TRAIN_SESSION" "bash -lc '
cd /home/fh/VQ-VLA-main
source /home/fh/anaconda3/etc/profile.d/conda.sh
conda activate vqvla_paperstack
export CUDA_VISIBLE_DEVICES=${free_gpu}
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
unset WANDB_DISABLED
unset WANDB_MODE
if [ -f ~/.netrc ]; then export WANDB_API_KEY=$(grep -m1 password ~/.netrc | awk '{print $2}'); fi

torchrun --standalone --nnodes 1 --nproc-per-node 1 vla-scripts/finetune_vqvla.py \
  --vla_path \"$CURRENT_RUN\" \
  --data_root_dir /home/fh/datasets/libero_90_rlds \
  --dataset_name libero_90_no_noops \
  --run_root_dir /home/fh/VQ-VLA-main/runs_e2_baseline \
  --adapter_tmp_dir /home/fh/VQ-VLA-main/adapter_e2_baseline \
  --use_quantization True \
  --lora_rank 8 \
  --batch_size 1 \
  --grad_accumulation_steps 16 \
  --learning_rate 5e-4 \
  --max_steps 5000 \
  --save_steps 500 \
  --image_aug True \
  --checkpoint_path \"$VQ_CKPT\" \
  --run_id_note e2_baseline_continue_auto5090 \
  2>&1 | tee \"$TRAIN_LOG\"
'"
    echo "[$TS] Started session $TRAIN_SESSION" | tee -a "$WATCH_LOG"
    exit 0
  fi

  prev_free="$free_gpu"
  sleep 60
done

