#!/bin/bash
set -e
cd "$(dirname "$0")"

export HF_HOME=/data/.rootcache/huggingface      # ← 必须
export HF_HUB_OFFLINE=1                          # ← 下完后加这个
export WANDB_MODE=offline
export CUDA_VISIBLE_DEVICES=0
# 不要设 HF_ENDPOINT（离线了用不上，留着反而干扰）

python -u train_splitlora.py \
    -d imagenet_r \
    -m vit_base_patch16_224.augreg2_in21k_ft_in1k \
    --head_dim_type task_classes \
    --logit_type head_out \
    --data_root ./data/imagenet_r \
    --num_tasks 10 --seed 0 \
    --rank 10 --alpha 20 \
    --lr 0.001 --temperature 30 \
    --batch_size 256 --epochs 10 --expand_times 10 \
    --workers 16 --show_bar \
    2>&1 | tee /data/coding/SegLoRA/logs/imagenet_r_run.log