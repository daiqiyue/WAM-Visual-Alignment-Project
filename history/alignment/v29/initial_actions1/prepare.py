import ast
from datetime import datetime,timezone
import json
import os
import subprocess
from .common import HERE, EV, ROOT, read, sha, digest, source_gate


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['SLURM_JOB_ID']
    training,_,source=source_gate()
    assert not (HERE.parent/'outputs/sharded_eval5000_attempt0').exists()
    sources=dict(source['sources'])
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch'))
    paths += [ROOT/'alignment/v27/analysis/initial_actions_revision2.py',
              ROOT/'alignment/v29/evaluation/evidence/source_plan.json']
    for path in paths:
        if path.suffix=='.py':ast.parse(path.read_text())
        if path.suffix=='.sbatch':subprocess.run(['bash','-n',str(path)],check=True)
        sources[str(path.relative_to(ROOT))]=sha(path)
    # Exercise the inherited RMS calculation on unequal real-execution lengths,
    # including a one-command early terminal, without importing a policy/Torch.
    tree=ast.parse((HERE/'metrics.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='differences')
    import numpy as np
    namespace={'np':np}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(HERE/'metrics.py'),'exec'),namespace)
    a=np.zeros((8,7));b=np.ones((1,7));parts={'translation':[0,3],'rotation':[3,6],'gripper':[6,7]}
    measured=namespace['differences'](a,b,parts)
    assert measured['paired_executed_commands']==1 and measured['requested_commands']==8
    assert measured['translation_RMS']==measured['rotation_RMS']==measured['gripper_RMS']==1
    assert measured['gripper_sign_disagreement_fraction']==1
    same=namespace['differences'](a,a,parts)
    assert same['paired_executed_commands']==8 and same['translation_RMS']==same['rotation_RMS']==same['gripper_RMS']==0
    plan=dict(state='locked_before_v29_control_rollouts',created_UTC=datetime.now(timezone.utc).isoformat(),
        CPU_source_job=os.environ['SLURM_JOB_ID'],training_plan_sha256=training['identity_sha256'],
        evaluation_source_sha256=source['identity_sha256'],cases_sha256=source['cases_sha256'],
        settings=['background_aug','uniform_memory','sampled_action_alignment'],cases=40,
        fixed_native_first_chunk=8,within_policy_pairs=90,cross_policy_pairs=120,
        new_GPU_jobs=0,new_rollouts=0,new_training_updates=0,
        primary='Actual task success remains in strict40 report; this is descriptive action use/invariance only',
        source='Original saved actions after the existing simulator gripper conversion; do not reconstruct raw continuous chunk hashes',
        pairing='Identical initial physics/proprio/instruction across clean/OOD, exact current inputs across methods; RNG and cache reset verified',
        short_prefix='Use min(8,both executed lengths),keep every case and actual count,never retry a real early terminal',
        unequal_length_fixture_passed=True,formal_or_reserved=False,goal_achieved=False,sources=sources)
    plan['identity_sha256']=digest(plan)
    with (EV/'source_plan.json').open('x') as f:json.dump(plan,f,indent=2)
    print({k:v for k,v in plan.items() if k!='sources'},flush=True)


if __name__=='__main__':main()
