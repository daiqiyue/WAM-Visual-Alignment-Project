"""Compare identical synthetic pixels on two GPUs within one allocation."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def main():
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==2
    arrays=[];reports=[]
    for index,device in enumerate(devices):
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=device;env['PROBE_DEVICE_TAG']=f'-gpu{index}'
        # Select a subset of the existing allocation's LOCAL IDs, never physical
        # SLURM_JOB_GPUS numbers. Each child still sees only its allocated GPU.
        subprocess.run([sys.executable,'-u','alignment/scripts/probe_egl_binding.py'],env=env,check=True,timeout=100)
        out=Path('alignment/evidence')/f"egl-binding-{os.environ['SLURM_JOB_ID']}-gpu{index}"
        reports.append(json.loads((out/'result.json').read_text()));arrays.append(np.load(out/'synthetic_rgb.npy'))
    exact=bool(np.array_equal(*arrays));assert exact,'Synthetic render differs across the two bound H100 devices'
    result={'passed':True,'allocation_local_CUDA_VISIBLE_DEVICES':os.environ['CUDA_VISIBLE_DEVICES'],
            'subsets_of_allocated_local_devices_only':True,'identical_synthetic_pixels_across_devices':exact,'children':reports}
    path=Path('alignment/evidence')/f"egl-two-device-{os.environ['SLURM_JOB_ID']}.json";path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
