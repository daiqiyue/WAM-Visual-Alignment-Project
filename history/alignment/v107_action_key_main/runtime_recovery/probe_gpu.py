"""Allocation-local device probe; no model, optimizer or policy RNG is used."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--observe-only',action='store_true')
    args=parser.parse_args();started=time.monotonic()
    job=os.environ['SLURM_JOB_ID'];assert job.isdigit()
    base=Path(__file__).parent
    out=base/f'GPU_availability_{job}_{os.getpid()}.json';assert not out.exists()
    record=dict(job=job,pid=os.getpid(),host=os.uname().nodename,policy_updates=0,
        environment={k:os.environ.get(k) for k in ['SLURM_JOB_GPUS','SLURM_STEP_GPUS','CUDA_VISIBLE_DEVICES']},
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),observe_only=args.observe_only)
    record['nvidia_smi']={}
    for kind,fields in [('gpu','index,uuid,pci.bus_id,compute_mode,memory.used,utilization.gpu'),
                        ('compute-apps','gpu_uuid,pid,process_name,used_gpu_memory')]:
        r=subprocess.run(['nvidia-smi',f'--query-{kind}={fields}','--format=csv,noheader'],capture_output=True,text=True)
        record['nvidia_smi'][kind]=dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)
        if kind=='compute-apps':
            record['process_cgroups']={}
            for line in r.stdout.splitlines():
                parts=line.split(',')
                if len(parts)>1 and parts[1].strip().isdigit():
                    pid=parts[1].strip()
                    try:record['process_cgroups'][pid]=(Path('/proc')/pid/'cgroup').read_text()
                    except OSError as exc:record['process_cgroups'][pid]=repr(exc)
    # Save the unmodified allocation identity even if CUDA initialization fails.
    out.write_text(json.dumps(dict(record,status='checking_CUDA'),indent=2)+'\n')
    try:
        import torch
        record.update(torch_version=torch.__version__,CUDA_build=torch.version.cuda,
            device_count=torch.cuda.device_count(),cuda_is_available=torch.cuda.is_available())
        assert record['device_count']==1 and record['cuda_is_available']
        torch.cuda.init()
        record['current_device']=torch.cuda.current_device()
        assert record['current_device']==0
        value=torch.arange(8,dtype=torch.float32,device='cuda').square().sum()
        torch.cuda.synchronize();record['arithmetic_result']=float(value)
        assert record['arithmetic_result']==140.
        record['device_name']=torch.cuda.get_device_name(0)
        record['device_uuid']=str(getattr(torch.cuda.get_device_properties(0),'uuid','unavailable'))
        del value;torch.cuda.empty_cache()
        record['status']='passed_allocation_local_CUDA_arithmetic'
    except Exception:
        record['status']='failed_allocation_local_CUDA_probe'
        record['error']=traceback.format_exc()
    record['elapsed_seconds']=time.monotonic()-started
    out.write_text(json.dumps(record,indent=2)+'\n')
    print('ALLOCATION_GPU_PROBE',record['status'],str(out),flush=True)
    if record['status'].startswith('failed') and not args.observe_only:raise RuntimeError(record['error'])


if __name__=='__main__':main()
