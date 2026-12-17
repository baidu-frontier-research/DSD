#!/bin/bash
set -x

TRAINING_MODE=${TRAINING_MODE:-dsd} # dsd | vanilla

# Make the in-repo verl package importable without installing it.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${REPO_ROOT}/verl${PYTHONPATH:+:${PYTHONPATH}}"

export RAY_memory_usage_threshold=0.99
export PYTHONUNBUFFERED=1
PROJECT_NAME=${PROJECT_NAME:-dsd}
export TORCH_NCCL_BLOCKING_WAIT=1
export NCCL_TIMEOUT=7200
export TORCH_DISTRIBUTED_DEBUG=INFO
export ADV_ESTIMATOR=token_reward_direct


export MAX_PROMPT_LENGTH=2048
export MAX_RESP_LENGTH=8192
export MAX_VAL_RESP_LENGTH=8192
export MAX_MODEL_LEN=$(( MAX_RESP_LENGTH + MAX_PROMPT_LENGTH > MAX_VAL_RESP_LENGTH + MAX_PROMPT_LENGTH ? MAX_RESP_LENGTH + MAX_PROMPT_LENGTH : MAX_VAL_RESP_LENGTH + MAX_PROMPT_LENGTH ))
export MINI_BATCH_SIZE=${MINI_BATCH_SIZE:-64}
export TEMPERATURE=${TEMPERATURE:-1.0}
export TEACHER_TEMPERATURE=${TEACHER_TEMPERATURE:-1.0}
export REPETITION_PENALTY=${REPETITION_PENALTY:-1.0}
export N_RESPONSES=1
export USE_KL=${USE_KL:-False}
export ENABLE_FORMAT_REWARD=${ENABLE_FORMAT_REWARD:-False}
export MODEL_DTYPE=${MODEL_DTYPE:-fp32}
export IS_PLOT=${IS_PLOT:-True}
export LOSS_AGG_MODE=${LOSS_AGG_MODE:-"token-mean"}
export REWARD_MODEL_ENABLE=True
export ACTOR_ROLLOUT_GPU_UTIL=${ACTOR_ROLLOUT_GPU_UTIL:-0.65}
CHECKPOINT_SAVE_CONTENTS=${CHECKPOINT_SAVE_CONTENTS:-'[model,optimizer,extra]'}

MODEL_USE_REMOVE_PADDING=True
REWARD_MODEL_MICRO_BATCH_SIZE_PER_GPU=24

export TRAIN_DATASET=${TRAIN_DATASET:-"$REPO_ROOT/datasets/dapo-math-17k.parquet"}  # dapo-math-17k.parquet | eurus-2-rl-code.parquet
export TRAIN_DATASET_NAME=${TRAIN_DATASET_NAME:-DAPO-Math-17K} # DAPO-Math-17K | Eurus-2-RL-Code

export TEST_DATA_DIR=${TEST_DATA_DIR:-"$REPO_ROOT/datasets/test_data"}
TEST_DATASET=${TEST_FILE:-["$TEST_DATA_DIR/AIME25/test.parquet", "$TEST_DATA_DIR/AMC23/test.parquet", "$TEST_DATA_DIR/AIME24/test.parquet"]}

export ACTOR_MODEL_PATH=${ACTOR_MODEL_PATH:-Qwen/Qwen3-4B-Base}
export ACTOR_MODEL_NAME=$(basename "$ACTOR_MODEL_PATH")
export REWARD_MODEL_PATH=${REWARD_MODEL_PATH:-Qwen/Qwen3-Coder-30B-A3B-Instruct}
export REWARD_MODEL_NAME=$(basename "$REWARD_MODEL_PATH")

# Absolute path: Ray workers on each node resolve relative paths against their own cwd.
export PROJECT_PATH=${REPO_ROOT}/checkpoints
export PARALLEL_SIZE=1
export EXPERIMENT_NAME=${ADV_ESTIMATOR}_${TRAIN_DATASET_NAME}_${ACTOR_MODEL_NAME}_${REWARD_MODEL_NAME}_${MAX_RESP_LENGTH}_${LOSS_AGG_MODE}-mode_${TRAINING_MODE}-T_${TEMPERATURE}-n_${N_RESPONSES}-mbs_${MINI_BATCH_SIZE}-Tch_${TEACHER_TEMPERATURE}
export CKPT_PATH=${PROJECT_PATH}/${EXPERIMENT_NAME}
export NCCL_DEBUG=WARN

export TOKENIZERS_PARALLELISM=true
export HYDRA_FULL_ERROR=1

EXPERIMENT_NAME_BYTES=$(LC_ALL=C; printf '%s' "${#EXPERIMENT_NAME}")
if [ "$EXPERIMENT_NAME_BYTES" -gt 255 ]; then
    echo "Experiment name exceeds the 255-byte filesystem limit ($EXPERIMENT_NAME_BYTES): $EXPERIMENT_NAME" >&2
    exit 1
fi

ROLLOUT_SAMPLING_ARGS="actor_rollout_ref.rollout.temperature=$TEMPERATURE \
    actor_rollout_ref.rollout.repetition_penalty=$REPETITION_PENALTY"

PPO_MAX_TOKEN_LEN_PER_GPU=$(( ((2048 + MAX_RESP_LENGTH) > 16384) ? (2048 + MAX_RESP_LENGTH) : 16384))

KL_ARGS=""
if [ "$USE_KL" = "True" ]; then
    KL_ARGS="actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.005 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl"
else
    KL_ARGS="actor_rollout_ref.actor.use_kl_loss=False"
fi

LR_ARGS=""
if [ "$LR_SCHEDULER" = "cosine" ]; then
    LR_ARGS="actor_rollout_ref.actor.optim.warmup_style=cosine \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.03"
fi

echo "PPO_MAX_TOKEN_LEN_PER_GPU: $PPO_MAX_TOKEN_LEN_PER_GPU"


python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=$ADV_ESTIMATOR \
    data.shuffle=False \
    data.train_files="$TRAIN_DATASET" \
    data.val_files="$TEST_DATASET" \
    data.train_batch_size=$((${MINI_BATCH_SIZE}*${PARALLEL_SIZE})) \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.max_response_length=$MAX_RESP_LENGTH \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    actor_rollout_ref.model.path="$ACTOR_MODEL_PATH" \
    actor_rollout_ref.model.use_remove_padding=$MODEL_USE_REMOVE_PADDING \
    actor_rollout_ref.model.enable_activation_offload=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    $LR_ARGS \
    actor_rollout_ref.actor.ppo_mini_batch_size=$((${MINI_BATCH_SIZE}*${PARALLEL_SIZE})) \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$PPO_MAX_TOKEN_LEN_PER_GPU \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=$PARALLEL_SIZE \
    $KL_ARGS \
    actor_rollout_ref.actor.loss_agg_mode=$LOSS_AGG_MODE \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.fsdp_config.forward_prefetch=True \
    actor_rollout_ref.actor.fsdp_config.model_dtype=$MODEL_DTYPE \
    actor_rollout_ref.actor.checkpoint.save_contents="$CHECKPOINT_SAVE_CONTENTS" \
    actor_rollout_ref.rollout.max_num_batched_tokens=$PPO_MAX_TOKEN_LEN_PER_GPU \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.fsdp_config.model_dtype=$MODEL_DTYPE \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.name=vllm \
    $ROLLOUT_SAMPLING_ARGS \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    +actor_rollout_ref.rollout.log_prob_top_k=0 \
    +actor_rollout_ref.rollout.teacher_temperature=$TEACHER_TEMPERATURE \
    +actor_rollout_ref.rollout.training_mode=$TRAINING_MODE \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$PARALLEL_SIZE \
    actor_rollout_ref.rollout.gpu_memory_utilization=$ACTOR_ROLLOUT_GPU_UTIL \
    actor_rollout_ref.rollout.max_model_len=$MAX_MODEL_LEN \
    actor_rollout_ref.rollout.n=$N_RESPONSES \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    +actor_rollout_ref.rollout.val_kwargs.max_tokens=$MAX_VAL_RESP_LENGTH \
    actor_rollout_ref.rollout.val_kwargs.n=16 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.7 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    reward_model.enable=$REWARD_MODEL_ENABLE \
    +reward_model.reward_kwargs.enable_format_reward=$ENABLE_FORMAT_REWARD \
    reward_model.model.path="$REWARD_MODEL_PATH" \
    reward_model.model.input_tokenizer=null \
    reward_model.model.use_remove_padding=$MODEL_USE_REMOVE_PADDING \
    reward_model.model.fsdp_config.param_offload=False \
    +reward_model.model.dtype=$MODEL_DTYPE \
    reward_model.micro_batch_size_per_gpu=$REWARD_MODEL_MICRO_BATCH_SIZE_PER_GPU \
    custom_reward_function.path="$REPO_ROOT/verl/verl/utils/reward_score/ttrl_math/__init__.py" \
    custom_reward_function.name=reward_func \
    trainer.val_before_train=False \
    trainer.log_val_generations=2 \
    trainer.logger=['console','swanlab'] \
    trainer.project_name="$PROJECT_NAME" \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.validation_data_dir="validation_log/$EXPERIMENT_NAME" \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=25 \
    trainer.test_freq=-1 \
    trainer.total_epochs=1 \
    trainer.default_local_dir="$CKPT_PATH" \
    trainer.is_plot=$IS_PLOT \
    "$@"
