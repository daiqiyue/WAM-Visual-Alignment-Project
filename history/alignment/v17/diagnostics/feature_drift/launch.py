"""Read-only feature diagnostic, admitted before any Torch or policy imports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');args=p.parse_args()
    plan=json.loads((HERE/'plan.json').read_text());assert digest({k:v for k,v in plan.items() if k!='identity_sha256'})==plan['identity_sha256']
    for name,value in plan['sources'].items():assert sha(ROOT/name)==value,name
    for model in plan['models']:
        for state in model['states']:
            if state['step']:assert sha(state['checkpoint'])==state['sha256']
    proof=json.loads((HERE/'CPU_preflight.json').read_text());assert proof['passed'] and proof['plan_sha256']==plan['identity_sha256']
    assert 'torch' not in sys.modules
    from v8.continue_budgeted import check_allocation
    check_allocation({'GPU_caps_seconds':{'training':2700}},'full')
    fields=dict(s.split('=',1) for s in subprocess.check_output(['scontrol','show','job','-o',os.environ['SLURM_JOB_ID']],text=True,timeout=15).split() if '=' in s)
    assert fields['Account']=='ece' and fields['QOS']=='coe-ice' and fields['Partition']=='coe-gpu' and fields.get('Restarts','0')=='0'
    if args.check_only:print('Frozen existing weights, fixed validation and actual owned single-GPU admission passed before Torch');return
    from .measure import run
    run(plan)
if __name__=='__main__':main()
