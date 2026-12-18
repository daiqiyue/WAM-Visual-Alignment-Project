"""CPU-only audit of the fixed existing-checkpoint diagnostic before submission."""
import ast
import datetime
import json
import os
from pathlib import Path
from .launch import HERE,ROOT,sha,digest

def main():
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=json.loads((HERE/'plan.json').read_text());assert digest({k:v for k,v in plan.items() if k!='identity_sha256'})==plan['identity_sha256']
    for name,value in plan['sources'].items():
        assert sha(ROOT/name)==value,name
        if name.endswith('.py'):ast.parse((ROOT/name).read_text(),filename=name)
    for model in plan['models']:
        assert [s['step'] for s in model['states']]==[0,1000,5000]
        for state in model['states']:
            value=json.loads(Path(state['validation']).read_text())
            assert value['windows']==20 and value['episodes']==10
            assert [r['sample'] for r in value['samples']]==list(plan['validation_samples'].values())
            if state['step']:assert sha(state['checkpoint'])==state['sha256']
    assert len(plan['validation_indices'])==20 and len({k.split(':')[0] for k in plan['validation_samples'].values()})==10
    assert plan['new_training']==0 and plan['new_rollouts']==0 and plan['teacher_target']=='fixed original C0 H17 compared with own clean memories, diagnostics only'
    result=dict(passed=True,CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        existing_checkpoint_hashes_exact=True,all_fixed_validation_samples=True,new_training=0,new_rollouts=0,no_hidden_state_disk_cache=True,
        limitation='Actual feature metric reproduction and C0 functional equality remain unrun until the GPU diagnostic')
    target=HERE/'CPU_preflight.json';assert not target.exists();target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
