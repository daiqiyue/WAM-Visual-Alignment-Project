"""Final CPU byte accounting; preserve scan errors, never use partial du output."""
import os
import subprocess
from v33.common import now,write
from v34 import safe_storage
from .common import BASE,ASSETS


def main():
    assert os.environ['SLURM_JOB_ID'] and not os.environ.get('CUDA_VISIBLE_DEVICES')
    safe_storage.BASE=BASE
    measured=safe_storage.storage_check(0)
    assets=int(subprocess.check_output(['du','-sx','-B1',str(ASSETS)],text=True).split()[0])
    assert assets<64_000_000
    write(BASE/'final_storage.json',dict(status='completed_fresh_full_shared_CPU_scan',utc=now(),
        CPU_job=os.environ['SLURM_JOB_ID'],capacity=measured,actual_new_shared_allocated_bytes=assets,
        initial_reservation_bytes=64_000_000,new_checkpoints=0,new_rollouts=0,old_results_deleted=False))
    print('FINAL_SHARED_CAPACITY_VERIFIED',measured['used_bytes'],assets,flush=True)


if __name__=='__main__':main()
