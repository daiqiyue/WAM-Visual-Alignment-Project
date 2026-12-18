"""CPU lock one new endpoint and original metrics before any new142 results."""
import ast
import datetime
import inspect
import json
import os
import subprocess
import sys
from .common import HERE,ROOT,BASE,PREVIOUS,MODE,read,sha,digest,checked
from v23.evaluation.common import source_gate


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    assert 'torch' not in sys.modules and not (HERE/'offline_plan.json').exists()
    training,_,evaluation=source_gate()
    parent=checked(ROOT/'alignment/v21/validation71/offline_plan.json')
    sources=dict(evaluation['sources'])
    for name,expected in parent['sources'].items():
        assert name not in sources or sources[name]==expected,name
        sources[name]=expected
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch'))
    paths+=[BASE/'evaluation/source_plan.json',ROOT/'alignment/v21/validation71/offline_plan.json',
        ROOT/'alignment/v21/validation71/offline_eval.py']
    controls=[]
    for setting,label in [('new_aug','background_aug'),('new_memory','uniform_memory')]:
        directory=ROOT/'alignment/v21/validation71'
        proof=read(directory/f'{setting}_admission.json');assert proof['passed']
        result=read(directory/f'outputs/{setting}/attempt0/GPU_result.json')
        assert sha(result['metrics_path'])==result['metrics_sha256']
        controls.append(dict(setting=label,admission=str(directory/f'{setting}_admission.json'),
            metrics=result['metrics_path'],checkpoint_sha256=result['checkpoint_sha256']))
        paths+=[directory/f'{setting}_admission.json',directory/f'outputs/{setting}/attempt0/GPU_result.json',
                __import__('pathlib').Path(result['metrics_path'])]
    for path in paths:
        if path.suffix=='.py':ast.parse(path.read_text(),filename=str(path))
        if path.suffix=='.sbatch':subprocess.run(['bash','-n',str(path)],check=True)
        sources[str(path.relative_to(ROOT))]=sha(path)
    protocol=read(PREVIOUS/'validation_protocol.json')
    plan=dict(state='locked_before_new_v23_142_endpoint',created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        training_plan_sha256=training['identity_sha256'],evaluation_source_sha256=evaluation['identity_sha256'],
        original_validation_protocol_sha256=protocol['identity_sha256'],
        new_endpoint=dict(setting='balanced_memory',step=5000,checkpoint=str(BASE/'outputs'/training['labels']['full']/MODE/'seed0/step_05000_locked.pt'),
            sha256=None,requires='Actual new full5000 CPU admission and exact all336/source restoration'),
        read_only_controls=controls,reported_metrics=parent['reported_metrics'],aggregation=parent['aggregation'],
        original20_admission=parent['original20_admission'],windows=142,episodes=71,
        sampling='Original142 windows, unchanged noise seeds and cached exact native observations, no new render',
        fixed_C0_scope=parent['fixed_C0_scope'],original20_vs142=parent['original20_vs142'],
        new_GPU_jobs=1,new_training_updates=0,new_policy_rollouts=0,formal_or_reserved=False,goal_achieved=False,sources=sources)
    plan['identity_sha256']=digest(plan)
    with (HERE/'offline_plan.json').open('x') as f:f.write(json.dumps(plan,indent=2)+'\n')
    from v21.validation71.offline_eval import adapt
    from v20.retry1.diagnostics.validation71 import offline_eval as native
    ast.parse(adapt(inspect.getsource(native.main)))
    from .common import plan_gate
    assert plan_gate()==plan and 'torch' not in sys.modules
    proof=dict(passed=True,CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],
        original142_data_and_indices_reused=True,native_validator_and_metrics_unchanged=True,
        factory='v23 exact training initialization then strict all336 load',reused_control_endpoints=2,
        Torch_imported=False,new_GPU_jobs=0,new_policy_rollouts=0)
    with (HERE/'CPU_preflight.json').open('x') as f:f.write(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof,indent=2))


if __name__=='__main__':main()
