"""Operational grouping: three frozen task workers reuse one job-local C0 copy."""
import argparse
import os
import subprocess
import sys
from .common import HERE,gate,read,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--setting',choices=['uniform_memory','velocity_memory'],required=True)
    p.add_argument('--shard',type=int,choices=range(3),required=True);p.add_argument('--check-only',action='store_true');args=p.parse_args()
    plan=gate();proof=read(HERE/'evidence/CPU_smoke_admission.json')
    assert proof['passed'] and proof['plan_sha256']==plan['identity_sha256']
    assert proof['expansion_gate_uses_canonical_task_success'] is False
    execution=read(HERE/'evidence/expansion_execution_plan.json')
    assert sha(HERE/'batch.py')==execution['batch_source_sha256']
    tasks=[[1,2,3],[4,5,6],[7,8,9]][args.shard]
    if args.check_only:print(dict(qualified=True,setting=args.setting,tasks=tasks));return
    assert os.environ.get('SLURM_JOB_ID')
    for task in tasks:
        subprocess.run([sys.executable,'-u','-m','v24.visited_state_intervention1.worker',
                        '--setting',args.setting,'--task-index',str(task)],check=True)


if __name__=='__main__':main()
