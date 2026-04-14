# VimSeg

## Envs.

- Python 3.9.19

  - `conda create -n your_env_name python=3.9.19`

  ```
  pip3 install numpy==1.23.4
  # install torch
  pip install torch==1.12.1+cu116 torchvision==0.13.1+cu116 torchaudio==0.12.1 --extra-index-url https://download.pytorch.org/whl/cu116

  # install mmseg components
  pip install -U openmim
  mim install mmcv-full==1.7.1

  pip3 install mmsegmentation==0.29.1

  # set datasets
  change `data_root` in `seg/configs/_base_/datasets/ade20k.py`
  ```

- Meet some problems of env? Requirements for reference: seg-requirements.txt


## Train Your VimSeg

`bash scripts/ft_vim_tiny_upernet.sh`

If you want to train on b-IAILD with the Vim small config and a single GPU:

`bash scripts/train_biaild.sh`

## Visualize b-IAILD results

After training, run the visualization helper to generate before/after/actual/predicted images and an HTML viewer:

`python scripts/vis_biaild_html.py configs/vim/upernet/upernet_vim_small_patch16_512_biaild.py <checkpoint.pth> --split val --num-samples 4 --out-dir work_dirs/biaild_vis`

Then open `work_dirs/biaild_vis/index.html` in your browser.

## Test Your VimSeg

`bash scripts/eval_vim_tiny_upernet.sh`

---

## Acknowledgement
Vim semantic segmentation is built with [MMSegmentation](https://github.com/open-mmlab/mmsegmentation/tree/v0.20.2), [EVA-02](https://github.com/baaivision/EVA/tree/master/EVA-02), and [BEiT](https://github.com/microsoft/unilm/tree/master/beit/semantic_segmentation).
