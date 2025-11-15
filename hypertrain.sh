#!/bin/bash

# i have tested the code with 128 batch size, i.e 4 gpus x 8 batch size x 4 gradient accumulation steps, however you can change the batch size 


# Hyperparameter options
LEARNING_RATES=(0.0003)
BACKPROP_STRATEGIES=("fixed")
REWARD_FN='caption'
NUM_EXPERIMENTS=1 # Number of experiments to run

for ((i=1; i<=NUM_EXPERIMENTS; i++))
do
    # Random selection of hyperparameters
    LR=${LEARNING_RATES[$RANDOM % ${#LEARNING_RATES[@]}]}
    STRATEGY=${BACKPROP_STRATEGIES[$RANDOM % ${#BACKPROP_STRATEGIES[@]}]}
    
    # Generate a unique run name
    RUN_NAME="exp_lr${LR}_strat${STRATEGY}_run${i}"
    
    echo "Running experiment $i with learning_rate=$LR and backprop_strategy=$STRATEGY"
    wandb_run_name="mousecat_${STRATEGY}_lr${LR}_caption_all"
    
    CUDA_VISIBLE_DEVICES=0 accelerate launch main.py \
        --num_epochs=60 \
        --train_learning_rate=$LR \
        --train_gradient_accumulation_steps=8 \
        --backprop_strategy=$STRATEGY \
        --sample_num_steps=50 \
        --reward_fn=$REWARD_FN \
        --prompt_fn='hps_v2_all' \
        --train_batch_size=1 \
        --tracker_project_name="stable_diffusion_training" \
        --run_name="$RUN_NAME" \
        --log_with="wandb" \
        --wandb_run_name="${wandb_run_name}"
done
