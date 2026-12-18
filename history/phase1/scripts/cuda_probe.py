import ctypes
import glob
import os
import subprocess
import traceback

print('CUDA_VISIBLE_DEVICES',os.environ.get('CUDA_VISIBLE_DEVICES'),flush=True)
print('LD_LIBRARY_PATH',os.environ.get('LD_LIBRARY_PATH'),flush=True)
print('LD_PRELOAD',os.environ.get('LD_PRELOAD'),flush=True)
print('SLURM_JOB_GPUS',os.environ.get('SLURM_JOB_GPUS'),flush=True)
print('device paths',glob.glob('/dev/nvidia*'),flush=True)
driver=ctypes.CDLL('libcuda.so.1')
print('cuInit',driver.cuInit(0),flush=True)
print('mapped CUDA libraries',flush=True)
for line in open('/proc/self/maps'):
    if 'libcuda' in line:print(line.strip(),flush=True)
import torch
print('torch',torch.__version__,'runtime',torch.version.cuda,flush=True)
try:
    print('count',torch.cuda.device_count(),flush=True)
    print('available',torch.cuda.is_available(),flush=True)
    print(torch.randn(4,device='cuda').sum().item(),flush=True)
except Exception:traceback.print_exc()
