"""Bounded zero-action input preflight, then unchanged frozen policy evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

BASE=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',required=True);parser.add_argument('--shard',type=int,required=True);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    plan=json.loads((BASE/'recovery_plan.json').read_text());key=f'{args.arm}-s{args.shard}';selected=plan['recoveries'][key]
    assert args.resume and os.environ.get('SLURMD_NODENAME')==selected['recovery_node']
    for filename,wanted in plan['sources'].items():assert hashlib.sha256(Path(filename).read_bytes()).hexdigest()==wanted,filename
    unit=json.loads((BASE/'CPU_fixture_verified.json').read_text());assert unit['status']=='completed_CPU_fixture_only'
    assert unit['wrapper_source_sha256']==hashlib.sha256((BASE/'evaluate_capture.py').read_bytes()).hexdigest()
    subprocess.run([sys.executable,'-u','-m','v80_recovery_7159498.reset_probe','--case-id',selected['case_id'],'--require-match'],check=True)
    subprocess.run([sys.executable,'-u','-m','v6.stage'],check=True)
    os.environ['DIT4DIT_ROBOT_DIR']=f'/tmp/researcher_cosmos_{os.environ["SLURM_JOB_ID"]}/robot'
    subprocess.run([sys.executable,'-u','-m','v80_recovery_7159498.evaluate_capture','--arm',args.arm,'--shard',str(args.shard),'--resume'],check=True)

if __name__=='__main__':main()
