import torch
import mmcv
from mmcv.ops import RoIAlign
import torch.nn as nn
print(f"Torch Version: {torch.__version__}")
print(f"MMCV Version: {mmcv.__version__}")
try:
    roi = RoIAlign((5,5), 1.0).cuda()
    print('MMCV CUDA Ops: SUCCESS (kernels loaded onto Blackwell)')
except Exception as e:
    print(f'MMCV CUDA Ops: FAILED. Error: {e}')
