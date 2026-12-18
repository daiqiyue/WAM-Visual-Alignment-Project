"""Admit evaluation only after actual three-arm training gates complete."""
import argparse
import json
import os
import subprocess
import sys
from v8.continue_budgeted import check_allocation
from .common import BASE,MODES,selected_plan


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=MODES,required=True);parser.add_argument('--check-only',action='store_true');parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    plan=selected_plan();summary=json.loads((BASE/'training_summary.json').read_text());assert summary['status']=='completed_all_three_fixed2000_training'
    assert summary['plan_sha256']==plan['training_plan_sha256']
    check_allocation({'GPU_caps_seconds':{'training':plan['job_walltime_seconds']}},'full')
    fields=dict(s.split('=',1) for s in subprocess.check_output(['scontrol','show','job','-o',os.environ['SLURM_JOB_ID']],text=True,timeout=15).split() if '=' in s)
    assert fields['Account']=='ece' and fields['Partition']=='coe-gpu' and fields['QOS']=='coe-ice' and fields.get('Restarts','0')=='0'
    assert 'torch' not in sys.modules
    if args.check_only:print('Actual fixed2000 checkpoint, protocol, source and allocation checks passed before Torch');return
    from .evaluator import run
    run(args.mode,resume=args.resume)


if __name__=='__main__':main()
