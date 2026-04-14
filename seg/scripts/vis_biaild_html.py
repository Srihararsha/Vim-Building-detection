#!/usr/bin/env python3
import argparse
import os
import os.path as osp
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
import torch
import mmcv
from mmcv.runner import load_checkpoint
from mmengine.config import Config
from mmseg.models import build_segmentor

import datasets  # Register custom dataset and pipelines
from backbone import vim


def parse_args():
    parser = argparse.ArgumentParser(
        description='Visualize b-IAILD before/after and segmentation results')
    parser.add_argument('config', help='Config file path')
    parser.add_argument('checkpoint', help='Checkpoint file path')
    parser.add_argument(
        '--split', default='val', choices=['train', 'val', 'test'],
        help='Dataset split to visualize')
    parser.add_argument(
        '--num-samples', type=int, default=4,
        help='Number of samples to visualize')
    parser.add_argument(
        '--start-index', type=int, default=0,
        help='Start index into the split file list')
    parser.add_argument(
        '--out-dir', default='work_dirs/biaild_vis',
        help='Directory to save visualization output')
    parser.add_argument(
        '--device', default='cuda:0',
        help='Device for model inference')
    return parser.parse_args()


def load_pair_and_label(img_path):
    img_path = osp.abspath(img_path)
    ext = osp.splitext(img_path)[1].lower()

    if ext == '.txt':
        with open(img_path, 'r') as f:
            lines = [line.strip() for line in f if line.strip()]
        if len(lines) != 2:
            raise ValueError(
                f'Pointer file {img_path} must contain exactly 2 non-empty lines.')
        root = osp.dirname(img_path)
        t1_path = lines[0] if osp.isabs(lines[0]) else osp.join(root, lines[0])
        t2_path = lines[1] if osp.isabs(lines[1]) else osp.join(root, lines[1])
        t1 = tifffile.imread(t1_path)
        t2 = tifffile.imread(t2_path)
    elif ext in ['.tif', '.tiff']:
        fused = tifffile.imread(img_path)
        if fused.ndim != 3 or fused.shape[2] != 6:
            raise ValueError(
                f'Expected a 6-channel fused TIFF for {img_path}, got shape {fused.shape}')
        t1 = fused[..., :3]
        t2 = fused[..., 3:]
    else:
        raise ValueError(f'Unsupported image file extension: {ext}')

    if t1.ndim == 2:
        t1 = np.expand_dims(t1, axis=-1)
    if t2.ndim == 2:
        t2 = np.expand_dims(t2, axis=-1)

    if t1.shape[2] != t2.shape[2]:
        raise ValueError('T1 and T2 must have the same number of channels')

    return t1.astype(np.float32), t2.astype(np.float32)


def normalize_image(image, mean, std):
    image = image.astype(np.float32)
    image = (image - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)
    return image


def prepare_input(image, cfg):
    mean = np.asarray(cfg.img_norm_cfg['mean'], dtype=np.float32)
    std = np.asarray(cfg.img_norm_cfg['std'], dtype=np.float32)
    image = normalize_image(image, mean, std)
    image = image.transpose(2, 0, 1)
    return torch.from_numpy(image).unsqueeze(0)


def load_label(label_path):
    label = np.array(Image.open(label_path))
    if label.ndim == 3:
        label = label[..., 0]
    return (label > 0).astype(np.uint8) * 255


def save_png(image, path, mode='RGB'):
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        image = Image.fromarray(image, mode='L')
    else:
        image = Image.fromarray(image, mode=mode)
    image.save(path)


def make_rgb(image):
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    if image.shape[2] == 1:
        image = np.concatenate([image] * 3, axis=-1)
    if image.shape[2] == 2:
        image = np.concatenate([image, np.zeros_like(image[..., :1])], axis=-1)
    if image.shape[2] > 3:
        image = image[..., :3]
    return np.clip(image, 0, 255).astype(np.uint8)


def build_html_page(out_dir, sample_infos):
    rows = []
    for info in sample_infos:
        rows.append(
            f"""
            <div style='margin-bottom:32px;'>
              <h2>Sample {info['index']}: {info['name']}</h2>
              <div style='display:grid;grid-template-columns:1fr 1fr;gap:16px;'>
                <div><strong>Before</strong><br><img src='{info['before']}' style='width:100%;border:1px solid #ccc;'></div>
                <div><strong>After</strong><br><img src='{info['after']}' style='width:100%;border:1px solid #ccc;'></div>
                <div><strong>Actual mask</strong><br><img src='{info['actual']}' style='width:100%;border:1px solid #ccc;'></div>
                <div><strong>Predicted mask</strong><br><img src='{info['predicted']}' style='width:100%;border:1px solid #ccc;'></div>
              </div>
            </div>
            """
        )
    html = f"""
    <html>
      <head>
        <meta charset='utf-8'>
        <title>b-IAILD visualization</title>
      </head>
      <body style='font-family:Arial,sans-serif;margin:24px;'>
        <h1>b-IAILD before / after / actual / predicted</h1>
        {''.join(rows)}
      </body>
    </html>
    """
    with open(osp.join(out_dir, 'index.html'), 'w') as f:
        f.write(html)


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    model = build_segmentor(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.CLASSES = checkpoint.get('meta', {}).get('CLASSES', None)
    model.PALETTE = checkpoint.get('meta', {}).get('PALETTE', None)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    split_cfg = cfg.data[args.split]
    if split_cfg is None:
        raise ValueError(f'Split {args.split} is not defined in {args.config}')
    image_dir = osp.abspath(osp.join(split_cfg.data_root, split_cfg.img_dir))
    label_dir = osp.abspath(osp.join(split_cfg.data_root, split_cfg.ann_dir))
    os.makedirs(args.out_dir, exist_ok=True)

    image_files = sorted([
        fn for fn in os.listdir(image_dir)
        if fn.lower().endswith(('.txt', '.tif', '.tiff'))
    ])
    if not image_files:
        raise RuntimeError(f'No valid image files found in {image_dir}')

    sample_infos = []
    end_index = min(args.start_index + args.num_samples, len(image_files))
    selected_files = image_files[args.start_index:end_index]

    for index, image_file in enumerate(selected_files, start=args.start_index):
        image_path = osp.join(image_dir, image_file)
        t1, t2 = load_pair_and_label(image_path)
        combined = np.concatenate([t1, t2], axis=-1)
        label_name = osp.splitext(image_file)[0] + '.png'
        label_path = osp.join(label_dir, label_name)
        if not osp.exists(label_path):
            raise FileNotFoundError(f'Label file not found for {image_file}: {label_path}')

        gt_mask = load_label(label_path)
        input_tensor = prepare_input(combined, cfg)
        input_tensor = input_tensor.to(device)

        img_meta = [{
            'img_shape': input_tensor.shape[2:],
            'ori_shape': input_tensor.shape[2:],
            'pad_shape': input_tensor.shape[2:],
            'scale_factor': 1.0,
            'flip': False,
            'filename': image_path,
        }]

        with torch.no_grad():
            result = model(return_loss=False, rescale=False,
                           img=[input_tensor], img_metas=[img_meta])

        if isinstance(result, list) and len(result) > 0:
            predicted = result[0]
        else:
            raise RuntimeError(f'Unexpected model result format: {type(result)}')

        if isinstance(predicted, list) and len(predicted) > 0:
            predicted = predicted[0]

        if isinstance(predicted, torch.Tensor):
            predicted = predicted.squeeze().cpu().numpy()
        predicted = (predicted > 0).astype(np.uint8) * 255

        sample_dir = osp.join(args.out_dir, f'sample_{index}')
        os.makedirs(sample_dir, exist_ok=True)
        before_path = osp.join(sample_dir, 'before.png')
        after_path = osp.join(sample_dir, 'after.png')
        actual_path = osp.join(sample_dir, 'actual_mask.png')
        predicted_path = osp.join(sample_dir, 'predicted_mask.png')
        save_png(make_rgb(t1), before_path)
        save_png(make_rgb(t2), after_path)
        save_png(gt_mask, actual_path, mode='L')
        save_png(predicted, predicted_path, mode='L')

        sample_infos.append({
            'index': index,
            'name': osp.basename(image_file),
            'before': osp.relpath(before_path, args.out_dir),
            'after': osp.relpath(after_path, args.out_dir),
            'actual': osp.relpath(actual_path, args.out_dir),
            'predicted': osp.relpath(predicted_path, args.out_dir),
        })

    build_html_page(args.out_dir, sample_infos)
    print(f'Visualization written to {osp.abspath(args.out_dir)}/index.html')


if __name__ == '__main__':
    main()
