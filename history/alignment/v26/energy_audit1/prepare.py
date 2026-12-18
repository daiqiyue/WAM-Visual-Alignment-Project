"""Lock all seven existing endpoints and all20 original windows before new statistics."""
import ast
import json
import os
import subprocess
import sys
from datetime import datetime,timezone
from .common import HERE,EV,BASE,ROOT,read,sha,digest,training_gate


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    assert 'torch' not in sys.modules
    training,old=training_gate();cov=BASE/'outputs/covariance5000_attempt0/covariance_memory/seed0'
    protocol=read(cov/'protocol.json');indices=protocol['validation_indices'];assert len(indices)==20
    models=[]
    for family,step in [('C0',0),('Aug',1000),('Uniform',1000),('Covariance',1000),('Aug',2500),('Uniform',2500),('Covariance',2500)]:
        mode='native_official_memory' if family=='Uniform' else 'native_official_aug'
        directory=cov if family in ['C0','Covariance'] else ROOT/'alignment/v21/outputs/optical_background5000_attempt0'/mode/'seed0'
        validation=directory/f'validation_{step:05d}.json';v=read(validation)
        assert v['windows']==20 and v['episodes']==10
        checkpoint=None if step==0 else directory/f'step_{step:05d}_locked.pt'
        models.append(dict(key=family+str(step),family=family,step=step,mode=mode,
            checkpoint=str(checkpoint) if checkpoint else None,
            checkpoint_sha256=sha(checkpoint) if checkpoint else None,
            reference_validation=str(validation),reference_validation_sha256=sha(validation),
            reference_samples=[r['sample'] for r in v['samples']]))
    assert all(m['reference_samples']==models[0]['reference_samples'] for m in models)
    sources=dict(training['sources']);sources[str((cov/'protocol.json').relative_to(ROOT))]=sha(cov/'protocol.json')
    for path in list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch')):
        if path.suffix=='.py':ast.parse(path.read_text(),str(path))
        else:subprocess.run(['bash','-n',str(path)],check=True)
        sources[str(path.relative_to(ROOT))]=sha(path)
    plan=dict(state='locked_readonly_matched_covariance_energy_probe',CPU_preflight=os.environ['SLURM_JOB_ID'],
        created_UTC=datetime.now(timezone.utc).isoformat(),training_plan_sha256=training['identity_sha256'],
        models=models,validation_indices=indices,windows=20,episode_groups=10,
        domains=['clean','photometric','background','official_optical'],
        augmentation='Exactly v16.validate recipes; BG includes fixed photometric processing. v21 official optical cache reused.',
        noise='900+original validation index for each condition; same future Gaussian slots; no actual future input',
        actor_memories=8,shape=[1,784,2048],covariance='Existing v26 FP32 unbiased centered channel covariance',
        metrics=['mean_square_covariance_energy','mean_channel_variance=trace(C)/2048','participation_proxy=trace(C)^2/sum(C^2)','relative_covariance_to_own_clean'],
        aggregation='First mean all8 correlated memories per window, then mean20 windows; retain every raw window/layer. Not160 independent demonstrations.',
        exact_original_measurements='C0 and Covariance1000/2500: all5 already-recorded covariance aggregates exact; no common action/video loss recomputation claim',
        interpretation='Compare paired baselines before attributing clean covariance energy decline to this objective. Energy or participation ratio alone does not prove semantic collapse, representation quality, invariance or OOD control. Participation proxy is not exact matrix rank.',
        no_new_teacher_or_head=True,save_full_hidden_states=False,new_updates=0,new_rollouts=0,
        no_action_or_video_loss=True,auto_launch_new_training=False,formal_or_reserved=False,goal_achieved=False,sources=sources)
    plan['identity_sha256']=digest(plan)
    with (EV/'plan.json').open('x') as f:json.dump(plan,f,indent=2)
    print({k:v for k,v in plan.items() if k not in ['models','sources']},flush=True)


if __name__=='__main__':main()
