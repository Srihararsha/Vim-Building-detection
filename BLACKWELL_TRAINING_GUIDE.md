# Blackwell GPU Training Guide

This guide explains how to initiate training for Vision Mamba (Vim) on the NVIDIA Blackwell architecture using the specialized local CUDA 12.8 environment.

## 1. Environment Setup
Always activate the `venv_blackwell` environment and export the local CUDA paths before starting.

```bash
# From the root /home/janani/Harsha_projects/vim/Vim/
source venv_blackwell/bin/activate

# Export local CUDA 12.8 paths
export CUDA_HOME=/home/janani/Harsha_projects/vim/Vim/local_cuda_12.8
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=/home/janani/Harsha_projects/vim/Vim/venv_blackwell/lib/python3.12/site-packages/torch/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

## 2. Launching Training
An optimized script has been created to handle all path exports and environment activation automatically.

### Option A: Using the Optimized script (Recommended)
```bash
# Navigate to the segmentation directory
cd /home/janani/Harsha_projects/vim/Vim/seg

# Run the Blackwell-specific launcher
./scripts/train_blackwell_biaild.sh
```

### Option B: Manual Launch (for customization)
If you need to change config files or parameters:
```bash
cd /home/janani/Harsha_projects/vim/Vim/seg
export PYTHONPATH=$PYTHONPATH:$(pwd):$(dirname "$(pwd)")/vim

# Run with custom parameters
python train.py configs/vim/upernet/upernet_vim_small_patch16_512_biaild.py \
    --gpus 1 \
    --work-dir work_dirs/your_experiment_name \
    --seed 0
```

## 3. Monitoring Progress
Training logs and checkpoints are saved in the `work-dir` specified. 

*   **Logs**: `seg/work_dirs/vim_small_biaild_blackwell/<timestamp>.log`
*   **GPU Usage**: Run `nvidia-smi` to monitor VRAM and Utility.

> [!IMPORTANT]
> **Blackwell Compatibility**: This environment uses a patched version of `mmcv` and PyTorch Nightly to support Compute Capability 12.0. Standard `pip` installs in other environments may fail on this hardware.
