"""Allocation-only arithmetic, no model or policy update."""
import json
import os
from pathlib import Path
import subprocess
import traceback
import torch
from v33.common import now,write

BASE=Path(__file__).parent


def main():
    job=os.environ['SLURM_JOB_ID']
    report=dict(utc=now(),GPU_job=job,CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
                allocated_GPUs=os.environ.get('SLURM_JOB_GPUS'),host=os.uname().nodename,new_training_updates=0)
    result=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,pci.bus_id,name','--format=csv,noheader'],capture_output=True,text=True)
    report['visible_devices']=dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
    try:
        assert torch.cuda.device_count()==1 and torch.cuda.is_available()
        torch.cuda.set_device(0)
        value=torch.arange(8,dtype=torch.float32,device='cuda').square().sum();torch.cuda.synchronize()
        assert float(value)==140.
        report.update(status='passed_actual_allocated_CUDA_arithmetic',GPU_name=torch.cuda.get_device_name(0),
                      GPU_UUID=str(getattr(torch.cuda.get_device_properties(0),'uuid','unavailable')))
    except Exception:
        report.update(status='failed_zero_update_CUDA_probe',error=traceback.format_exc())
    write(BASE/('device_'+job+'.json'),report)
    print('NEW_HEAD_ALLOCATED_DEVICE',report['status'],flush=True)
    assert report['status']=='passed_actual_allocated_CUDA_arithmetic'


if __name__=='__main__':main()
