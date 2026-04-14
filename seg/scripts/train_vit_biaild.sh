#!/bin/bash
# Train ViT on b-IAILD dataset (single GPU)
set -e

# Change into the segmentation directory
cd "$(dirname "$0")/.."

# Set PYTHONPATH to include current and parent (for model imports)
export PYTHONPATH=$PYTHONPATH:$(pwd):$(dirname "$(pwd)")/vim

echo "Starting ViT training on b-IAILD..."
../venv_vim/bin/python train.py \
    configs/vit/upernet_vit-b16_patch16_512_biaild.py \
    --gpus 1 \
    --work-dir work_dirs/vit_b16_biaild \
    --seed 0
