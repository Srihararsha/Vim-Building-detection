# Vision Mamba (Vim) for Building Change Detection

[![Blackwell SM 12.0 Support](https://img.shields.io/badge/Optimized-NVIDIA_Blackwell-green)](https://github.com/Srihararsha/Vim-Building-detection)
[![PyTorch 2.7+ Nightly](https://img.shields.io/badge/PyTorch-2.7_Nightly-red)](https://pytorch.org/)

Efficient Building Change Detection using the **Vision Mamba (Vim)** backbone, specifically optimized for **NVIDIA Blackwell (SM 12.0)** and newer architectures. This project leverages bidirectional State Space Models (SSMs) to achieve high-resolution segmentation with superior memory efficiency compared to traditional Vision Transformers.

## 🚀 Key Features
*   **Blackwell Optimization**: Unique source-built kernels for `mamba_ssm` and `causal-conv1d` targeting compute capability `12.0`.
*   **Advanced Change Detection**: Supports multi-temporal 6-channel fusion for high-precision building detection in the B-IAILD dataset.
*   **Real-time Prediction UI**: Integrated Gradio interface for visualizing change detection results.

---

## 🛠️ Environment Setup

This project requires a specific environment alignment due to the Blackwell GPU architecture.

### Prerequisites
*   Ubuntu Linux
*   NVIDIA Driver supporting CUDA 12.0+

### Step-by-Step Installation
1.  **Local CUDA Setup**:
    It is recommended to use an isolated CUDA 12.8 installation.
    ```bash
    export LOCAL_CUDA_PATH=/home/janani/Harsha_projects/vim/Vim/local_cuda_12.8
    export PATH=$LOCAL_CUDA_PATH/bin:$PATH
    export LD_LIBRARY_PATH=$LOCAL_CUDA_PATH/lib64:$LD_LIBRARY_PATH
    ```

2.  **Virtual Environment**:
    ```bash
    python3.12 -m venv venv_blackwell
    source venv_blackwell/bin/activate
    ```

3.  **Core Dependencies**:
    Standard PyTorch versions may not support SM 12.0 natively yet. Use the Nightly builds:
    ```bash
    pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
    ```

4.  **Source Compilation**:
    Recompile core kernels targeting `sm_120`:
    ```bash
    # Install mmcv from source
    git clone https://github.com/open-mmlab/mmcv.git
    cd mmcv && MMCV_WITH_OPS=1 TORCH_CUDA_ARCH_LIST="12.0" pip install -e .

    # Install mamba and causal-conv1d
    export TORCH_CUDA_ARCH_LIST="12.0"
    pip install -e causal-conv1d/
    pip install -e mamba-1p1p1/
    ```

---

## 📂 Dataset: B-IAILD

The **B-IAILD** dataset consists of bi-temporal satellite imagery for building change detection.

### Storage Structure
Place the dataset in `seg/data/b-IAILD/`:
```text
seg/data/b-IAILD/
├── train/
│   ├── t1/      # Before images
│   ├── t2/      # After images
│   ├── labels/  # Ground truth masks
│   └── images/  # Pointer .txt files (6-channel fuse logic)
└── val/
```

Training uses `.txt` files in `train/images/` that index the corresponding T1, T2, and Label images.

---

## 🏋️ Training

Launched optimized training with the Blackwell-compatible script:
```bash
bash seg/scripts/train_blackwell.sh
```

**Training Status**: Current stable training is leveraging `vim_small` on the Blackwell GPU with stable convergence across 10,000+ iterations.

---

## 📊 Prediction & Visualization

We provide a Gradio-based web interface for inference using the best model checkpoint.

### Start the UI
```bash
python seg/prediction_ui.py
```
Access the interface at `http://localhost:7860`.

---

## 📑 Acknowledgence
This project is based on the original [Vision Mamba (Vim)](https://github.com/hustvl/Vim) repository. Special optimizations for Blackwell (SM 12.0) were developed as part of this fork.

## 🌟 Citation
If you find this project useful, please consider starring the repository!
