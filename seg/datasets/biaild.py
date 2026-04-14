import os.path as osp
import numpy as np
import tifffile
from mmseg.datasets.builder import DATASETS, PIPELINES
from mmseg.datasets.custom import CustomDataset

@PIPELINES.register_module()
class LoadBinaryCDImage(object):
    """Load T1 and T2 images separately from pointer files."""
    def __init__(self, to_float32=True):
        self.to_float32 = to_float32

    def __call__(self, results):
        if results.get('img_prefix') is not None:
            filename = osp.join(results['img_prefix'],
                               results['img_info']['filename'])
        else:
            filename = results['img_info']['filename']
        
        # Read pointer file (Just Lines)
        # Expected format:
        # line 1: path to t1 (relative to data root)
        # line 2: path to t2 (relative to data root)
        with open(filename, 'r') as f:
            lines = [line.strip() for line in f if line.strip()]
        
        if len(lines) < 2:
            raise ValueError(f"Pointer file {filename} must have 2 lines (t1, t2).")

        # Resolve paths relative to data root
        # Data root is parent of train/val, which is results.get('img_prefix') if set
        # e.g. filename = Vim/seg/data/b-IAILD/train/images/f.txt
        # split_root = Vim/seg/data/b-IAILD/train/
        split_root = osp.dirname(osp.dirname(filename))
        
        f_t1 = osp.join(split_root, lines[0])
        f_t2 = osp.join(split_root, lines[1])

        img_t1 = tifffile.imread(f_t1)
        img_t2 = tifffile.imread(f_t2)
        
        if self.to_float32:
            img_t1 = img_t1.astype(np.float32)
            img_t2 = img_t2.astype(np.float32)

        # Fuse the two images along the channel dimension to create a 6-channel tensor.
        fused = np.concatenate([img_t1, img_t2], axis=-1)
        results['img'] = fused
        results['img_shape'] = fused.shape
        results['ori_shape'] = fused.shape
        results['filename'] = filename
        results['ori_filename'] = filename
        results['img_fields'] = ['img']
        return results

@PIPELINES.register_module()
class NormalizeBinaryLabel(object):
    """Normalize binary labels from 0/255 to 0/1."""
    def __call__(self, results):
        if 'gt_semantic_seg' in results:
            # Map 255 (or anything > 0) to 1
            results['gt_semantic_seg'] = (results['gt_semantic_seg'] > 0).astype(np.uint8)
        return results

@DATASETS.register_module()
class BIAILDDataset(CustomDataset):
    """b-IAILD Dataset for Change Detection."""
    CLASSES = ('background', 'change')
    PALETTE = [[0, 0, 0], [255, 0, 0]]
    
    def __init__(self, **kwargs):
        # Update img_suffix to .txt to match the pointer files
        super(BIAILDDataset, self).__init__(
            img_suffix='.txt',
            seg_map_suffix='.png',
            **kwargs)
