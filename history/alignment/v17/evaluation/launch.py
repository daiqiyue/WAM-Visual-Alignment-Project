"""Pure admission and seed selection precede policy imports and GPU computation."""
import argparse
import os
import subprocess
import sys
from v8.continue_budgeted import check_allocation
from .common import MODES,selected_plan

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=MODES,required=True)
    parser.add_argument('--seed',type=int,required=True);parser.add_argument('--check-only',action='store_true');parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    plan=selected_plan();assert args.seed in plan['new_training_seeds']
    assert any(m['training_seed']==args.seed and m['mode']==args.mode for m in plan['models'])
    check_allocation({'GPU_caps_seconds':{'training':plan['job_walltime_seconds']}},'full')
    fields=dict(s.split('=',1) for s in subprocess.check_output(['scontrol','show','job','-o',os.environ['SLURM_JOB_ID']],text=True,timeout=15).split() if '=' in s)
    assert fields['Account']=='ece' and fields['Partition']=='coe-gpu' and fields['QOS']=='coe-ice' and fields.get('Restarts','0')=='0'
    assert 'torch' not in sys.modules
    if args.check_only:print('All four bound5000 and actual one-GPU gates passed before Torch');return
    from .evaluator import run
    run(args.mode,args.seed,resume=args.resume)
if __name__=='__main__':main()
