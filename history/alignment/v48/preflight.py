"""CPU-only frozen-source/header/assets/capacity check before new geometry diagnostic."""
import json
import os
import torch
from v33.common import ROOT,digest,now,sha,write
from v34 import safe_storage
from v48.teacher import ASSET,asset_record,inspect_header
BASE=ROOT/'alignment/v48'

def main():
    torch.set_num_threads(1);assert not torch.cuda.is_initialized()
    plan=json.loads((BASE/'plan.json').read_text());assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    source=json.loads((ROOT/'alignment/v43/plan_v2.json').read_text())
    assert plan['pairs']==source['pairs'] and len(plan['pairs'])==30
    assert sha(ASSET/'config.json')==asset_record('config.json')['actual_sha256']
    weights=sha(ASSET/'model.safetensors');assert weights==asset_record('model.safetensors')['actual_sha256']
    header=inspect_header()
    for p in plan['pairs']:assert sha(ROOT/p['npz'])==p['sha256']
    safe_storage.BASE=BASE;safe_storage.storage_check(300_000_000)
    write(BASE/'preflight_completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'],weights_sha256=weights,weights_revision=asset_record('model.safetensors')['revision'],
        weights_bytes=(ASSET/'model.safetensors').stat().st_size,model_header=header,
        expected_sequences='deduplicatecurrent/+2RGBpairs perview; no guessedduplicates',
        training_updates=0,new_GPU_compute=0,new_policy_rollouts=0,new_downloads=0))
    assert not torch.cuda.is_initialized()
if __name__=='__main__':main()
