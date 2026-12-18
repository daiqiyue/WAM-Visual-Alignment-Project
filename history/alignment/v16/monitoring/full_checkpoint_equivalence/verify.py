"""Tie the locked5000 file to the exact state tested via rolling latest; CPU only."""
import datetime
import json
import os
from pathlib import Path
from v16.prepare_training import ROOT,BASE,MODES,sha,read

HERE=Path(__file__).resolve().parent

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    frozen=read(HERE/'plan.json');plan=read(BASE/'training_plan.json')
    assert frozen['training_plan_sha256']==plan['identity_sha256']
    for path,expected in frozen['sources'].items():assert sha(ROOT/path)==expected,path
    import numpy as np
    import torch
    def equal(a,b):
        if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
        if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and a.dtype==b.dtype and np.array_equal(a,b)
        if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
        if isinstance(a,(list,tuple)):return type(a) is type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
        return type(a) is type(b) and a==b
    rows=[]
    for mode in MODES:
        proof_path=BASE/f'full_{mode}_admission.json';proof=read(proof_path)
        assert proof['passed'] and proof['plan_sha256']==plan['identity_sha256'] and len(proof['models'])==1
        record=proof['models'][0];assert record['mode']==mode and record['steps']==5000 and record['exact_restore_all_parameters_and_losses']
        out=BASE/'outputs'/plan['labels']['full']/mode/'seed0';latest=out/'latest.pt';locked=out/'step_05000_locked.pt'
        assert sha(locked)==record['checkpoint_sha256']
        a=torch.load(locked,map_location='cpu',weights_only=False);b=torch.load(latest,map_location='cpu',weights_only=False)
        assert a['step']==b['step']==5000 and len(a['parameters'])==len(b['parameters'])==336
        comparisons={key:bool(equal(a[key],b[key])) for key in a};assert all(comparisons.values())
        rows.append(dict(mode=mode,step=5000,locked=str(locked),locked_sha256=sha(locked),latest=str(latest),latest_sha256=sha(latest),
            all_state_fields_semantically_exact=comparisons,full_CPU_admission_sha256=sha(proof_path),
            locked_state_equals_state_used_by_actual_next_update_restore=True))
        del a,b
    prior=[]
    for step in [500,1000,2000,2500,3500]:
        proof=read(BASE/'monitoring'/f'milestone_{step:05d}_admission.json')
        for row in proof['models']:
            assert sha(row['checkpoint'])==row['checkpoint_sha256']
            prior.append(dict(mode=row['mode'],step=step,checkpoint=row['checkpoint'],sha256=row['checkpoint_sha256'],unchanged=True))
    result=dict(passed=True,status='completed_CPU_locked_vs_restoration_state_equivalence',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),training_plan_sha256=plan['identity_sha256'],
        models=rows,earlier_retained_checkpoints=prior,new_GPU_jobs=0,new_policy_rollouts=0,
        scope='Parameters, optimizer, RNG, initialization, sources, coverage and all payload fields compared exactly; file bytes may differ while state is equal',
        interpretation='This strengthens checkpoint provenance only; no control-success or convergence claim')
    target=HERE/'summary.json';assert not target.exists();target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
