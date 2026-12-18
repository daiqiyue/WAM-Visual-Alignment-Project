import ast
import json
import os
import sys
from datetime import datetime,timezone
from .common import HERE,ROOT,read,sha,digest,training_gate


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['SLURM_JOB_ID'] and 'torch' not in sys.modules
    training,parent=training_gate()
    source=ROOT/'alignment/v21/outputs'/parent['labels']['full']/'native_official_aug/seed0/updates.jsonl'
    records=[json.loads(s) for s in source.read_text().splitlines()];assert len(records)==5000
    selected=[]
    for task in range(10):
        for branch in ['native_support_surface_background','official_external_optical']:
            r=next(r for r in records if r['task_index']==task and r['augmentation']['branch']==branch)
            assert r['sample']==parent['training_sequence'][r['step']-1]
            selected.append(dict(training_source_index=r['step']-1,task_index=task,sample=r['sample'],branch=branch))
    assert len({r['training_source_index'] for r in selected})==20
    sources=dict(training['sources']);sources[str(source.relative_to(ROOT))]=sha(source)
    for p in list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch')):
        if p.suffix=='.py':ast.parse(p.read_text(),filename=str(p))
        sources[str(p.relative_to(ROOT))]=sha(p)
    plan=dict(state='locked_readonly_C0_full_vs_frozen_gradient_probe',created_UTC=datetime.now(timezone.utc).isoformat(),
        CPU_preflight_job=os.environ['SLURM_JOB_ID'],training_plan_sha256=training['identity_sha256'],
        selection='First retained training occurrence for each dataset task and augmentation family, without consulting loss/success',
        samples=selected,conditions=['frozen_aug','full_aug','frozen_memory','full_memory'],
        expected_loss_evaluations=80,actual_optimizer_updates=0,new_rollouts=0,new_checkpoint=False,
        group_names=['native_base','action_LoRA','readers','video_LoRA'],
        metrics=['native clipping returned norm','FP32 group gradient norm before/after native clipping',
                 'common336 raw-gradient exactness and max difference','same forward losses','whole-model hash/version/RNG/mode/flag restoration'],
        hypothesis='Full native gradient set changes global clipping; not evidence that effective AdamW learning rate scales by clipping coefficient',
        no_hyperparameter_change=True,formal_or_reserved=False,goal_achieved=False,sources=sources)
    plan['identity_sha256']=digest(plan)
    with (HERE/'evidence/plan.json').open('x') as f:json.dump(plan,f,indent=2)
    print({k:v for k,v in plan.items() if k not in ('sources','samples')},flush=True)


if __name__=='__main__':main()
