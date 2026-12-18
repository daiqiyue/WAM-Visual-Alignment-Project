import ast
import copy
import inspect
import json
import os
import sys
from pathlib import Path
from datetime import datetime,timezone
from .common import HERE,BASE,ROOT,SETTINGS,read,sha,digest,checked,legacy_protocol,endpoint_mode,evaluation


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['SLURM_JOB_ID'] and 'torch' not in sys.modules
    training,_,source=evaluation.source_gate();parent=checked(ROOT/'alignment/v21/validation71/offline_plan.json')
    sources=dict(parent['sources']);sources.update(source['sources'])
    controls=[]
    for key,label in [('new_aug','old_aug'),('new_memory','old_memory')]:
        root=ROOT/'alignment/v21/validation71';proofpath=root/f'{key}_admission.json';proof=read(proofpath)
        assert proof['passed'] and proof['original20_all_existing_scalars_exact']
        resultpath=root/f'outputs/{key}/attempt0/GPU_result.json';result=read(resultpath)
        assert sha(result['metrics_path'])==result['metrics_sha256']
        controls.append(dict(setting=label,admission=str(proofpath),metrics=result['metrics_path'],checkpoint_sha256=result['checkpoint_sha256']))
        for p in [proofpath,resultpath,Path(result['metrics_path'])]:sources[str(p.relative_to(ROOT))]=sha(p)
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch'))+[ROOT/'alignment/v26/validation71/common.py',ROOT/'alignment/v21/validation71/offline_eval.py']
    for p in paths:
        if p.suffix=='.py':ast.parse(p.read_text(),filename=str(p))
        sources[str(p.relative_to(ROOT))]=sha(p)
    from .offline_eval import adapt
    from v20.retry1.diagnostics.validation71 import offline_eval as native
    adapted=adapt(inspect.getsource(native.main));ast.parse(adapted)
    fixture=read(controls[0]['metrics'])
    reference=read(ROOT/'alignment/v21/outputs/optical_background5000_attempt0/native_official_aug/seed0/validation_05000.json')
    match=native.parity(fixture,reference);assert match['passed'] and match['scalar_checks']==313
    altered=copy.deepcopy(fixture);next(r for r in altered['samples'] if r['sample']==reference['samples'][0]['sample'])['action_loss']+=1
    assert not native.parity(altered,reference)['passed']
    endpoints={s:dict(step=5000,mode=endpoint_mode(s),checkpoint=str(BASE/'outputs'/training['labels']['full']/endpoint_mode(s)/'seed0/step_05000_locked.pt')) for s in SETTINGS}
    plan=dict(state='locked_two_full_action142_endpoints_before_results',created_UTC=datetime.now(timezone.utc).isoformat(),
        training_plan_sha256=training['identity_sha256'],evaluation_source_sha256=source['identity_sha256'],
        endpoints=endpoints,original_validation_protocol_sha256=legacy_protocol()['identity_sha256'],
        read_only_controls=controls,reported_metrics=parent['reported_metrics'],aggregation=parent['aggregation'],
        windows=142,episodes=71,new_training_updates=0,new_policy_rollouts=0,new_GPU_jobs=2,
        original20_vs142=parent['original20_vs142'],fixed_C0_scope='Video memory diagnostic only; full native action parameters stay learned',
        checkpoint_selection=False,formal_or_reserved=False,goal_achieved=False,sources=sources)
    plan['identity_sha256']=digest(plan)
    with (HERE/'evidence/offline_plan.json').open('x') as f:json.dump(plan,f,indent=2)
    proof=dict(passed=True,CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],
        unchanged142_cached_windows_and_metrics=True,original20_fixture_scalar_checks=313,
        injected_scalar_mismatch_detected=True,full_model_tensor_count_dynamic=True,Torch_imported=False,new_GPU_jobs=0)
    with (HERE/'evidence/CPU_preflight.json').open('x') as f:json.dump(proof,f,indent=2)
    assert 'torch' not in sys.modules
    print(proof,flush=True)


if __name__=='__main__':main()
