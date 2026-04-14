#!/bin/bash
# Train VIM-Small on b-IAILD dataset (Blackwell Optimized)
set -e

# Change into the segmentation directory
cd "$(dirname "$0")/.."

# Environment Paths
CUDA_PATH="/home/janani/Harsha_projects/vim/Vim/local_cuda_12.8"
VENV_PATH="/home/janani/Harsha_projects/vim/Vim/venv_blackwell"

# Set CUDA Environment
export CUDA_HOME=$CUDA_PATH
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$VENV_PATH/lib/python3.12/site-packages/torch/lib:$CUDA_PATH/lib64:$LD_LIBRARY_PATH

# Set PYTHONPATH
export PYTHONPATH=$PYTHONPATH:$(pwd):$(dirname "$(pwd)")/vim

# Run training
echo "Starting VIM training on Blackwell GPU (b-IAILD)..."
$VENV_PATH/bin/python train.py \
    configs/vim/upernet/upernet_vim_small_patch16_512_biaild.py \
    --gpus 1 \
    --work-dir work_dirs/vim_small_biaild_blackwell \
    --seed 0
