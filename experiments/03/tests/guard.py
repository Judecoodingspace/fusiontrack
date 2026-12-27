import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
import torch
assert torch.cuda.device_count()==1
print('visible',torch.cuda.device_count(),torch.cuda.get_device_name(0),flush=True)
assert 'PPU-ZW810E' in torch.cuda.get_device_name(0)
