"""Require actual own-model full admission and unchanged Slurm allocation guards."""
import argparse
import os
import subprocess
import sys
from v8.continue_budgeted import check_allocation
from .common import MODES, protocol, activation, model_for


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=MODES,required=True)
    parser.add_argument('--check-only',action='store_true');parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    plan=protocol();activation();model_for(args.mode)
    check_allocation({'GPU_caps_seconds':{'training':plan['job_walltime_seconds']}},'full')
    fields=dict(s.split('=',1) for s in subprocess.check_output(['scontrol','show','job','-o',os.environ['SLURM_JOB_ID']],text=True,timeout=15).split() if '=' in s)
    assert fields['Account']=='ece' and fields['Partition']=='coe-gpu' and fields['QOS']=='coe-ice' and fields.get('Restarts','0')=='0'
    assert 'torch' not in sys.modules
    if args.check_only:
        print('Own completed fixed2000 checkpoint, immutable binding and native Slurm guards passed before Torch');return
    from .evaluator import run
    run(args.mode,resume=args.resume)


if __name__=='__main__':main()
