# !/bin/bash

TRAIN_DATASET_NAME=$1 # for example: libero_90_no_noops
WANDB_NAME=$2
DATA_ROOT_DIR=$3
INIT_CHECKPOINT_PATH=${4:-${INIT_CHECKPOINT_PATH:-}}
VAE_MODEL_PATH=train_vae/scripts/action_vqvae_config
OUTPUT_DIR=outputs/$TRAIN_DATASET_NAME/$WANDB_NAME
BATCH_SIZE=${BATCH_SIZE:-1024}
STEPS=${STEPS:-400000}
LR=${LR:-5e-5}
SHUFFLE_BUFFER_SIZE=${SHUFFLE_BUFFER_SIZE:-200000}
PRINT_FREQ=${PRINT_FREQ:-10000}
SAVE_CKPT_FREQ=${SAVE_CKPT_FREQ:-100000}
STATE_CONDITION_DIM=${STATE_CONDITION_DIM:-9}
ZERO_INIT_STATE_CONDITION=${ZERO_INIT_STATE_CONDITION:-true}
ZERO_ANCHOR_STATE_CONDITION=${ZERO_ANCHOR_STATE_CONDITION:-true}
TRAIN_STATE_CONDITION_ONLY=${TRAIN_STATE_CONDITION_ONLY:-false}
USE_ADAPTIVE_TOKEN_GRANULARITY=${USE_ADAPTIVE_TOKEN_GRANULARITY:-false}
ADAPTIVE_MIN_VQ_GROUPS=${ADAPTIVE_MIN_VQ_GROUPS:-1}
ADAPTIVE_DROPOUT_MULTIPLE_OF=${ADAPTIVE_DROPOUT_MULTIPLE_OF:-1}
TRAIN_ADAPTIVE_DECODER_ONLY=${TRAIN_ADAPTIVE_DECODER_ONLY:-false}
USE_DYNAMICS_CONSISTENCY=${USE_DYNAMICS_CONSISTENCY:-false}
DYNAMICS_MODEL_PATH=${DYNAMICS_MODEL_PATH:-}
DYNAMICS_LOSS_WEIGHT=${DYNAMICS_LOSS_WEIGHT:-0.05}
DYNAMICS_STATE_DIM=${DYNAMICS_STATE_DIM:-9}
DYNAMICS_ACTION_DIM=${DYNAMICS_ACTION_DIM:-7}
DYNAMICS_ACTION_CHUNK_SIZE=${DYNAMICS_ACTION_CHUNK_SIZE:-5}
DYNAMICS_HIDDEN_DIM=${DYNAMICS_HIDDEN_DIM:-256}
DYNAMICS_NUM_LAYERS=${DYNAMICS_NUM_LAYERS:-3}
DYNAMICS_PREDICT_DELTA=${DYNAMICS_PREDICT_DELTA:-true}
DYNAMICS_TARGET_OFFSET=${DYNAMICS_TARGET_OFFSET:--1}
DYNAMICS_STATE_LOSS_MASK=${DYNAMICS_STATE_LOSS_MASK:-}
STATE_CONDITION_REG_WEIGHT=${STATE_CONDITION_REG_WEIGHT:-0.0}
STATE_CONDITION_ANCHOR_WEIGHT=${STATE_CONDITION_ANCHOR_WEIGHT:-0.0}
TORCHRUN_BIN=${TORCHRUN_BIN:-torchrun}

INIT_ARGS=()
if [[ -n "$INIT_CHECKPOINT_PATH" ]]; then
    INIT_ARGS+=(--init_from_checkpoint_path "$INIT_CHECKPOINT_PATH")
fi
if [[ "$ZERO_INIT_STATE_CONDITION" == "true" || "$ZERO_INIT_STATE_CONDITION" == "1" ]]; then
    INIT_ARGS+=(--zero_init_state_condition)
fi
if [[ "$ZERO_ANCHOR_STATE_CONDITION" == "true" || "$ZERO_ANCHOR_STATE_CONDITION" == "1" ]]; then
    INIT_ARGS+=(--zero_anchor_state_condition)
fi
if [[ "$TRAIN_STATE_CONDITION_ONLY" == "true" || "$TRAIN_STATE_CONDITION_ONLY" == "1" ]]; then
    INIT_ARGS+=(--train_state_condition_only)
fi
if [[ "$USE_ADAPTIVE_TOKEN_GRANULARITY" == "true" || "$USE_ADAPTIVE_TOKEN_GRANULARITY" == "1" ]]; then
    INIT_ARGS+=(
        --use_adaptive_token_granularity
        --adaptive_min_vq_groups "$ADAPTIVE_MIN_VQ_GROUPS"
        --adaptive_dropout_multiple_of "$ADAPTIVE_DROPOUT_MULTIPLE_OF"
    )
fi
if [[ "$TRAIN_ADAPTIVE_DECODER_ONLY" == "true" || "$TRAIN_ADAPTIVE_DECODER_ONLY" == "1" ]]; then
    INIT_ARGS+=(--train_adaptive_decoder_only)
fi
if [[ "$USE_DYNAMICS_CONSISTENCY" == "true" || "$USE_DYNAMICS_CONSISTENCY" == "1" ]]; then
    if [[ -z "$DYNAMICS_MODEL_PATH" ]]; then
        echo "USE_DYNAMICS_CONSISTENCY=true requires DYNAMICS_MODEL_PATH." >&2
        exit 1
    fi
    INIT_ARGS+=(
        --use_dynamics_consistency
        --dynamics_model_path "$DYNAMICS_MODEL_PATH"
        --dynamics_loss_weight "$DYNAMICS_LOSS_WEIGHT"
        --dynamics_state_dim "$DYNAMICS_STATE_DIM"
        --dynamics_action_dim "$DYNAMICS_ACTION_DIM"
        --dynamics_action_chunk_size "$DYNAMICS_ACTION_CHUNK_SIZE"
        --dynamics_hidden_dim "$DYNAMICS_HIDDEN_DIM"
        --dynamics_num_layers "$DYNAMICS_NUM_LAYERS"
        --dynamics_target_offset "$DYNAMICS_TARGET_OFFSET"
        --dynamics_state_loss_mask "$DYNAMICS_STATE_LOSS_MASK"
        --state_condition_reg_weight "$STATE_CONDITION_REG_WEIGHT"
        --state_condition_anchor_weight "$STATE_CONDITION_ANCHOR_WEIGHT"
    )
    if [[ "$DYNAMICS_PREDICT_DELTA" == "true" || "$DYNAMICS_PREDICT_DELTA" == "1" ]]; then
        INIT_ARGS+=(--dynamics_predict_delta)
    else
        INIT_ARGS+=(--no_dynamics_predict_delta)
    fi
fi

export PYTHONBREAKPOINT=${PYTHONBREAKPOINT:-0}

"${TORCHRUN_BIN}" --nproc_per_node 1 \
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
    --lr $LR \
    --print_freq $PRINT_FREQ \
    --save_ckpt_freq $SAVE_CKPT_FREQ \
    --shuffle_buffer_size $SHUFFLE_BUFFER_SIZE \
    --data_root_dir "$DATA_ROOT_DIR" \
    --train_dataset_name $TRAIN_DATASET_NAME \
    --total_steps $STEPS \
    --wandb_name $WANDB_NAME-$TRAIN_DATASET_NAME-statecond \
    --use_action_type_pe \
    --use_time_pe \
    --use_state_conditioned_tokenizer \
    --state_condition_dim $STATE_CONDITION_DIM \
    "${INIT_ARGS[@]}"
