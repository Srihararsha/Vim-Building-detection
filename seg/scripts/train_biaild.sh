#!/bin/bash
# Train VIM-Small on b-IAILD dataset (single GPU)
set -e

# Change into the segmentation directory
cd "$(dirname "$0")/.."

# Set PYTHONPATH to include current and parent (for model imports)
export PYTHONPATH=$PYTHONPATH:$(pwd):$(dirname "$(pwd)")/vim

# Add torch library path to LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$(pwd)/../venv_vim/lib/python3.10/site-packages/torch/lib

# Run training 
echo "Starting VIM training on b-IAILD..."
../venv_vim/bin/python train.py \
    configs/vim/upernet/upernet_vim_small_patch16_512_biaild.py \
    --gpus 1 \
    --work-dir work_dirs/vim_small_biaild \
    --seed 0
