#!/bin/bash
export WANDB_MODE=offline
export CUDA_VISIBLE_DEVICES=0,2,3,7
torchrun --nproc_per_node=4 train.py \
    --model vit_small_patch16_224 \
    --data-dir /data2/cifar100/ \
    --dataset torch/CIFAR100 \
    --output checkpoints \
    --batch-size 128 \
    --epochs 400 \
    --opt adamw \
    --warmup-epochs 3 \
    --warmup-lr 1e-5 \
    --lr 5e-4 \
    --weight-decay 0.1 \
    --sched cosine \
    --aa rand-m9-mstd0.5-inc1 \
    --amp \
    --recovery-interval 40 \
    --ternary_weights true 