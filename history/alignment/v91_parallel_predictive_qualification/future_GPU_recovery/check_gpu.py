"""Allocated-device health before expensive staging; no policy changes."""
import json
import os
from pathlib import Path
import traceback

import torch

BASE=Path(__file__).resolve().parent
job=os.environ['SLURM_JOB_ID']
result=dict(job=job,node=os.environ['SLURMD_NODENAME'],
    CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
    SLURM_JOB_GPUS=os.environ.get('SLURM_JOB_GPUS'),
    optimizer_updates=0,new_rollouts=0)
try:
    assert torch.cuda.is_available()
    value=torch.ones(32,device='cuda').sum()
    torch.cuda.synchronize()
    assert float(value)==32
    result.update(status='allocated_GPU_arithmetic_passed',GPU=torch.cuda.get_device_name(),
                  visible_devices=torch.cuda.device_count(),current_device=torch.cuda.current_device())
except Exception:
    result.update(status='failed_before_staging',error=traceback.format_exc())
    (BASE/f'GPU_availability_{job}.json').write_text(json.dumps(result,indent=2)+'\n')
    raise
(BASE/f'GPU_availability_{job}.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
