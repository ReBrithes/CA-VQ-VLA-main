# !/bin/bash

TRAIN_DATASET_NAME=$1 # for example: libero_90_no_noops
WANDB_NAME=$2
DATA_ROOT_DIR=$3
VAE_MODEL_PATH=train_vae/scripts/action_vqvae_config
OUTPUT_DIR=outputs/$TRAIN_DATASET_NAME/$WANDB_NAME
BATCH_SIZE=1024
STEPS=400000
STATE_CONDITION_DIM=9

torchrun --nproc_per_node 1 \
    train_vae/scripts/train_action_vqvae.py \
    --vqvae_config_path $VAE_MODEL_PATH \
    --model_dtype bf16 \
    --output_dir $OUTPUT_DIR \
    --batch_size $BATCH_SIZE \
    --opt adamw \
    --opt_betas 0.9 0.95 \
    --seed 42 \
    --weight_decay 2e-4 \
    --clip_grad 1.0 \
    --lr 5e-5 \
    --print_freq 10000 \
    --save_ckpt_freq 100000 \
    --data_root_dir "$DATA_ROOT_DIR" \
    --train_dataset_name $TRAIN_DATASET_NAME \
    --total_steps $STEPS \
    --wandb_name $WANDB_NAME-$TRAIN_DATASET_NAME-statecond \
    --use_action_type_pe \
    --use_time_pe \
    --use_state_conditioned_tokenizer \
    --state_condition_dim $STATE_CONDITION_DIM
