"""Reuse unchanged verifiedweights/header; test only new batch adapter on actual inputs."""
import json
import os
from pathlib import Path
import numpy as np
import torch
from v33.common import ROOT,digest,now,sha,write
from v48.batch_adapter_v3 import install
BASE=ROOT/'alignment/v48/layout_v3'

def main():
    torch.set_num_threads(1);assert not torch.cuda.is_initialized()
    plan=json.loads((BASE/'plan.json').read_text());assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    before,after=install()
    source=ROOT/'alignment/v48/alias_v2/preflight_completed.json';proof=json.loads(source.read_text())
    assert proof['status']=='completed' and len(proof['model_header']['components']['head']['reconstructed_aliases'])==6
    assert json.loads((ROOT/'alignment/v48/alias_v2/alias_regression.json').read_text())['missing_untied_weight_rejected']
    records=[]
    for item in plan['pairs'][:1]:
        with np.load(ROOT/item['npz'],allow_pickle=False) as arrays:
            for view in range(2):
                images=[arrays['clean_rgb'][i,view].copy() for i in [0,1]]
                first,e,k=before()(images,process_res=504,process_res_method='upper_bound_resize',num_workers=1,sequential=True)
                second,e2,k2=after()(images,process_res=504,process_res_method='upper_bound_resize',num_workers=1,sequential=True)
                assert first.shape==(2,3,504,504) and second.shape==(1,2,3,504,504)
                assert torch.equal(first,second[0]) and torch.isfinite(second).all()
                assert all(value is None for value in [e,k,e2,k2])
                records.append(dict(view=view,original_shape=list(first.shape),API_shape=list(second.shape),pixels_exact=True,sequence_order_unchanged=True))
    result=dict(proof);result.update(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],
        reused_weight_and_header_proof=str(source),reused_proof_sha256=sha(source),new_weight_downloads=0,repeated_full_header_or_weight_scan=False,
        preprocessing_regression=records,new_training_updates=0,new_policy_rollouts=0,new_GPU_compute=0)
    write(BASE/'preflight_completed.json',result);assert not torch.cuda.is_initialized()
if __name__=='__main__':main()
