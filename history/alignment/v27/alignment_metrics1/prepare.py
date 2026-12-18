import ast
import json
import os
from datetime import datetime,timezone
from .common import HERE,ROOT,BASE,sha,digest,read,training_gate


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['SLURM_JOB_ID']
    training,parent=training_gate();sources=dict(training['sources'])
    fields=['mean_'+domain+'_'+metric for domain in ['photometric','background','official_optical'] for metric in ['memory_error','readout_error']]
    for mode in training['modes']:
        for root,label in [(ROOT/'alignment/v21',parent['labels']['full']),(BASE,training['labels']['full'])]:
            d=read(root/'outputs'/label/mode/'seed0/validation_00000.json')
            assert set(fields)<=set(d) and d['windows']==20 and d['episodes']==10
            assert d['mean_alignment_loss']==d['mean_official_optical_memory_error']
            assert d['teacher_target_scope']=='Own moving detached clean actor memory/readout; not a fixed teacher'
    for p in list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch'))+[ROOT/'alignment/v12/readout.py',ROOT/'alignment/v8/consistency.py']:
        if p.suffix=='.py':ast.parse(p.read_text(),filename=str(p))
        sources[str(p.relative_to(ROOT))]=sha(p)
    plan=dict(state='locked_existing_alignment_and_readout_curve_contract',created_UTC=datetime.now(timezone.utc).isoformat(),
        CPU_preflight_job=os.environ['SLURM_JOB_ID'],training_plan_sha256=training['identity_sha256'],
        allowed_endpoints=training['validation_steps']['full'],fields=fields,windows=20,episodes=10,
        teacher='Own moving clean memory/readout, not fixed external teacher',
        validation_alignment_alias='mean_alignment_loss means official-optical Memory MSE only',
        readout='Cross-block0/2/4/6/8/10/12/14 attention output after configured dropout, before residual/FF; trailing8 action tokens only',
        readout_context='Fixed noisy-GT-action training FM context; not inference trajectory or final action error',
        training='Unweighted Memory MSE, optimized at0.1 only in Memory arms; weight0 arms log it descriptively',
        unavailable=['cosine','current_vs_future_split','external_vs_wrist_split','per_layer_split','repeat_current_reference'],
        no_new_measurements=True,new_GPU_jobs=0,new_rollouts=0,checkpoint_selection=False,
        formal_or_reserved=False,goal_achieved=False,sources=sources)
    plan['identity_sha256']=digest(plan)
    with (HERE/'evidence/plan.json').open('x') as f:json.dump(plan,f,indent=2)
    print({k:v for k,v in plan.items() if k!='sources'},flush=True)


if __name__=='__main__':main()
