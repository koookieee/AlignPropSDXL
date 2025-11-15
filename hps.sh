#!/bin/bash

# i have tested the code with 128 batch size, i.e 4 gpus x 8 batch size x 4 gradient accumulation steps, however you can change the batch size 

# Set variables
backprop_strategy='gaussian'
train_learning_rate='0.0003'
reward_fn='multimodal_alignment'
prompt_fn='hps_v2_all'

# Create run name
wandb_run_name="Multiobj_${backprop_strategy}_lr${train_learning_rate}_${reward_fn}_${prompt_fn}"

# Run command
CUDA_VISIBLE_DEVICES=0 accelerate launch main.py \
    --num_epochs=200 \
    --train_gradient_accumulation_steps=8 \
    --backprop_strategy="${backprop_strategy}" \
    --train_learning_rate="${train_learning_rate}" \
    --sample_num_steps=50 \
    --reward_fn="${reward_fn}" \
    --prompt_fn="${prompt_fn}" \
    --train_batch_size=1 \
    --tracker_project_name="stable_diffusion_training" \
    --log_with="wandb" \
    --wandb_run_name="${wandb_run_name}"