"""CPU-only source plan for all already-fixed milestone points."""
import ast
import datetime
import json
import os
import subprocess
from .common import HERE,ROOT,BASE,read,sha,digest,checked


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    from v32.training_common import training_gate,completed
    training,_=training_gate()
    parent=checked(BASE/'analysis/evidence/plan.json');completed(parent['CPU_preflight'])
    sources=dict(parent['sources'])
    sources[str((BASE/'analysis/evidence/plan.json').relative_to(ROOT))]=sha(BASE/'analysis/evidence/plan.json')
    for p in list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch')):
        if p.suffix=='.py':ast.parse(p.read_text())
        if p.suffix=='.sbatch':subprocess.run(['bash','-n',str(p)],check=True)
        sources[str(p.relative_to(ROOT))]=sha(p)
    plan=dict(state='locked_CPU_recorded_point_monitor_not_new_measurement',
        CPU_preflight=os.environ['SLURM_JOB_ID'],created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        training_plan_sha256=training['identity_sha256'],full_GPU='6961324',
        milestones=[500,1000,2000,2500,3500,5000],controls=parent['controls'],
        prerequisites='Standalone validation JSON, matching recorded JSONL row, and locked same-step checkpoint all must exist before CPU snapshot; live/terminal training verified using sacct',
        scope='Use recorded losses only; all prefix input visits and video-valid pattern compared to all three fixed controls. No teacher fitting or GPU measurement.',
        figures=['validation_common.png','expert_target_validation.png','training_prefix_raw.png'],
        target_interpretation='Expert action endpoint MSE is different from moving-clean consistency. Baseline expert-target MSE unavailable; compare unchanged FM losses only across arms.',
        checkpoint_selection='Fixed5000, no changes from milestone losses; all actual raw points retained, no smoothing/interpolation',
        new_GPU_jobs=0,new_rollouts=0,formal_or_reserved=False,goal_achieved=False,sources=sources)
    plan['identity_sha256']=digest(plan)
    with (HERE/'evidence/plan.json').open('x') as f:json.dump(plan,f,indent=2);f.write('\n')
    proof=dict(passed=True,CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],
        unchanged_training_or_evaluation=True,new_GPU_jobs=0,new_rollouts=0)
    with (HERE/'evidence/CPU_preflight.json').open('x') as f:json.dump(proof,f,indent=2);f.write('\n')
    print(json.dumps(proof),flush=True)


if __name__=='__main__':main()
