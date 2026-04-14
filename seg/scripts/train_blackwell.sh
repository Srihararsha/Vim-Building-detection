#!/bin/bash
# Train Vision Mamba on Blackwell GPU (sm_120)
set -e

# Change into the segmentation directory
cd "$(dirname "$0")/.."

# Set Blackwell Environment Paths
export LOCAL_CUDA_PATH=/home/janani/Harsha_projects/vim/Vim/local_cuda_12.8
export PATH=$LOCAL_CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$LOCAL_CUDA_PATH/lib64:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/janani/Harsha_projects/vim/Vim/venv_blackwell/lib/python3.12/site-packages/torch/lib

# Set PYTHONPATH to include project directories
export PYTHONPATH=$PYTHONPATH:$(pwd):$(dirname "$(pwd)")/vim

# Run training
echo "Starting Vision Mamba training on Blackwell GPU (sm_120)..."
../venv_blackwell/bin/python train.py \
    configs/vim/upernet/upernet_vim_small_patch16_512_biaild.py \
    --gpus 1 \
    --work-dir work_dirs/vim_small_biaild_blackwell \
    --seed 0
