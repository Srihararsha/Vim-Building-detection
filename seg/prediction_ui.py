import os
import os.path as osp
import sys
import torch
import numpy as np
import mmcv
import gradio as gr
from mmseg.apis import init_segmentor, inference_segmentor
from mmseg.datasets.builder import PIPELINES
import cv2

try:
    # Forcefully bypass PyTorch 2.6+ serialisation restrictions for this UI session
    # We are loading our own trusted checkpoints generated during training.
    import torch
    original_load = torch.load
    def patched_load(*args, **kwargs):
        if 'weights_only' not in kwargs:
            kwargs['weights_only'] = False
        return original_load(*args, **kwargs)
    torch.load = patched_load
except Exception as e:
    print(f"Warning: Could not patch torch.load: {e}")

# Set Blackwell Environment Paths (IMPORTANT for sm_120 support)
LOCAL_CUDA_PATH = "/home/janani/Harsha_projects/vim/Vim/local_cuda_12.8"
os.environ['PATH'] = f"{LOCAL_CUDA_PATH}/bin:{os.environ['PATH']}"
os.environ['LD_LIBRARY_PATH'] = f"{LOCAL_CUDA_PATH}/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}"
os.environ['LD_LIBRARY_PATH'] = f"{os.environ['LD_LIBRARY_PATH']}:/home/janani/Harsha_projects/vim/Vim/venv_blackwell/lib/python3.12/site-packages/torch/lib"

# Model paths
script_dir = osp.dirname(osp.abspath(__file__)) # .../Vim/seg
project_root = osp.dirname(script_dir) # .../Vim

CONFIG_PATH = osp.join(project_root, "seg/configs/vim/upernet/upernet_vim_small_patch16_512_biaild.py")
CHECKPOINT_PATH = osp.join(project_root, "seg/work_dirs/vim_small_biaild_blackwell/best_mIoU_iter_8500.pth")

# Ensure we are in the project root
script_dir = osp.dirname(osp.abspath(__file__))
project_root = osp.dirname(script_dir)
sys.path.append(project_root)
sys.path.append(osp.join(project_root, 'vim'))

from seg.datasets.biaild import BIAILDDataset, LoadBinaryCDImage, NormalizeBinaryLabel
from seg.backbone.vim import VisionMambaSeg

def init_segmentor_patched(config, checkpoint=None, device='cuda:0'):
    if isinstance(config, str):
        config = mmcv.Config.fromfile(config)
    config.model.pretrained = None
    config.model.train_cfg = None
    from mmseg.models import build_segmentor
    model = build_segmentor(config.model, test_cfg=config.get('test_cfg'))
    if checkpoint is not None:
        from mmcv.runner import load_checkpoint
        checkpoint = load_checkpoint(model, checkpoint, map_location='cpu')
        model.CLASSES = checkpoint['meta'].get('CLASSES', BIAILDDataset.CLASSES)
        model.PALETTE = checkpoint['meta'].get('PALETTE', BIAILDDataset.PALETTE)
    model.cfg = config
    model.to(device)
    model.eval()
    return model

print("Initializing Vision Mamba Model on Blackwell GPU...")
model = init_segmentor_patched(CONFIG_PATH, CHECKPOINT_PATH, device='cuda:0')

def predict(img_t1, img_t2):
    """
    img_t1, img_t2: numpy arrays from Gradio (H, W, 3)
    """
    if img_t1 is None or img_t2 is None:
        return None
    
    # Pre-process for 6-channel input
    # 1. Resize to target (512, 512)
    img_t1 = mmcv.imresize(img_t1, (512, 512))
    img_t2 = mmcv.imresize(img_t2, (512, 512))
    
    # 2. Concatenate (6-ch)
    # The model expects [mean]*6 and [std]*6 normalization, so we just cat them.
    fused = np.concatenate([img_t1, img_t2], axis=-1)
    
    # 3. Perform Inference
    # Since we are bypassing the standard 'LoadBinaryCDImage' pipeline in the UI,
    # we can pass the fused image directly if we carefully manipulate the input.
    # However, inference_segmentor usually expects a filename or a list.
    # We'll use the model directly to be safe.
    
    result = inference_segmentor(model, fused)
    
    # result is a list of segmented images (arrays)
    seg_map = result[0].astype(np.uint8)
    
    # 4. Visualization
    # Overlay seg_map on After image (t2)
    # Map 'change' (1) to Red
    palette = [[0, 0, 0], [255, 0, 0]]
    color_seg = np.zeros((512, 512, 3), dtype=np.uint8)
    for label, color in enumerate(palette):
        color_seg[seg_map == label, :] = color
    
    # Blend
    alpha = 0.5
    blended = cv2.addWeighted(img_t2, 1 - alpha, color_seg, alpha, 0)
    
    return blended

# Build Gradio UI
with gr.Blocks(title="Vision Mamba Segmentation UI - Blackwell") as demo:
    gr.Markdown("# Vision Mamba Segmentation (B-IAILD)")
    gr.Markdown("Upload 'Before' and 'After' images to detect changes using the Vision Mamba Blackwell-optimized model.")
    
    with gr.Row():
        img_t1 = gr.Image(label="Before Image (T1)")
        img_t2 = gr.Image(label="After Image (T2)")
    
    with gr.Row():
        btn = gr.Button("Detect Changes")
    
    output_image = gr.Image(label="Segmentation Result (T2 Overlay)")
    
    btn.click(predict, inputs=[img_t1, img_t2], outputs=output_image)

if __name__ == "__main__":
    # Use share=True to provide a public link if needed, or share=False for local only.
    # We'll default to local to keep it simple.
    demo.launch(server_name="0.0.0.0", server_port=7860)
