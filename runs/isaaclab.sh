#!/bin/bash

# ==== Settings ====
GPU_ID=0
DATE=$(date +%Y%m%d_%H%M%S)
SEED_START=0
SEED_END=400
SEED_STEP=100
MODAL=vision  # proprio/vision

for seed in $(seq "$SEED_START" "$SEED_STEP" "$SEED_END"); do
    CUDA_VISIBLE_DEVICES="$GPU_ID" python train.py \
        env="isaaclab_${MODAL}" \
        logdir="logdir/${DATE}_dreamer_isaaclab_${MODAL}_$seed" \
        model.compile=True \
        device=cuda:0 \
        buffer.storage_device=cuda:0 \
        seed="$seed"
done
