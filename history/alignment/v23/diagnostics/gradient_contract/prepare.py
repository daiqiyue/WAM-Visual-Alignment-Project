"""Freeze all train-only probes/metrics before measuring checkpoint gradients."""
import ast
import datetime
import json
import os
import subprocess
from .common import HERE,ROOT,read,sha,digest,checked

def main():
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    from v23.common import gate as training_gate
    training,old=training_gate()
    import torch
    from .algebra import add,statistics,importance
    torch.set_num_threads(1);assert not torch.cuda.is_initialized()
    a=torch.tensor([1.,2.],requires_grad=True);b=torch.tensor([3.],requires_grad=True)
    action=(a.square().sum()+b.square().sum())*.5;video=a.sum()*.7
    ga=torch.autograd.grad(action,[a,b],retain_graph=True);gv=torch.autograd.grad(video,[a,b],retain_graph=True,allow_unused=True)
    combined=add(ga,gv);direct=torch.autograd.grad(action+video,[a,b])
    assert all(torch.allclose(x,y,rtol=1e-6,atol=1e-6) for x,y in zip(combined,direct))
    toy=statistics((torch.tensor([1.,2.]),torch.tensor([3.])),(torch.tensor([-1.,0.]),None))
    assert toy['dot']==-1. and abs(toy['cosine']+1/(14**.5))<1e-12 and toy['negative_dot']
    assert statistics((None,),(None,))['cosine'] is None
    assert statistics((torch.ones(2),),(None,))['auxiliary_to_reference_ratio']==0
    gradients=[torch.linspace(.001,1.,784).reshape(1,784,1).expand(1,784,2048).clone() for _ in range(8)]
    weights=importance(gradients)
    assert all(torch.equal(w,torch.ones_like(w)) for w in weights['uniform'])
    for w in weights['time_balanced']:
        assert torch.allclose(w.reshape(1,2,392).mean(-1),torch.ones(1,2),atol=2e-6,rtol=0)
    assert all(not w.requires_grad for values in weights.values() for w in values)
    native=read(ROOT/'alignment/v14/paired_data/plan.json');windows={w['key']:w for w in native['windows']}
    cache=read(ROOT/'alignment/v16/cache_admission.json');chosen={}
    for index,sample in enumerate(old['training_sequence'][:5000]):
        w=windows[sample];assert w['split']=='train'
        branch=cache['lookup'][f'train:{index:05d}']['augmentation']['branch']
        actual='native_support_surface_background' if branch=='original_v8' else 'official_external_optical'
        assert branch in ['original_v8','official_external_optical']
        key=(w['task_index'],actual)
        if key not in chosen:
            chosen[key]=dict(index=index,sample=sample,dataset_task_index=w['task_index'],raw_task_id=w['raw_task_id'],
                episode_index=w['episode_index'],instruction=w['instruction'],actual_augmentation_branch=actual)
    assert len(chosen)==20 and any(s['index']==0 for s in chosen.values())
    samples=sorted(chosen.values(),key=lambda s:(s['dataset_task_index'],s['actual_augmentation_branch']))
    def model(key,mode,relative,auxiliary):
        path=ROOT/relative if relative else None
        return dict(key=key,mode=mode,checkpoint=str(path) if path else None,
            checkpoint_sha256=sha(path) if path and path.exists() else None,step=0 if key=='C0' else 5000,
            actual_auxiliary=auxiliary)
    models=[model('C0','native_official_memory',None,'none; untrained functional common C0'),
        model('v21_aug','native_official_aug','alignment/v21/outputs/optical_background5000_attempt0/native_official_aug/seed0/step_05000_locked.pt','none'),
        model('v21_uniform','native_official_memory','alignment/v21/outputs/optical_background5000_attempt0/native_official_memory/seed0/step_05000_locked.pt','uniform'),
        model('v22_global','native_official_memory','alignment/v22/outputs/action_gradient_weighted5000_attempt0/native_official_memory/seed0/step_05000_locked.pt','global'),
        model('v23_balanced','native_official_memory','alignment/v23/outputs/time_balanced5000_attempt0/native_official_memory/seed0/step_05000_locked.pt','time_balanced')]
    assert all(m['checkpoint_sha256'] for m in models if m['key'] not in ['C0','v23_balanced'])
    assert models[-1]['checkpoint_sha256'] is None,'Freeze before new5000 completes'
    sources=dict(training['sources'])
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch'))
    paths += [ROOT/'alignment/v23/plan.json',ROOT/'alignment/v23/evaluation/source_plan.json',
        ROOT/'alignment/v23/evaluation/evaluator.py',ROOT/'alignment/v23/evaluation/common.py',
        ROOT/'alignment/v21/evaluation/evaluator.py',ROOT/'alignment/v22/evaluation/evaluator.py',
        ROOT/'alignment/v21/completed_findings.json',ROOT/'alignment/v22/completed_findings.json',
        ROOT/'alignment/v22/outputs/action_gradient_weighted_smoke16_attempt0/native_official_memory/seed0/updates.jsonl',
        ROOT/'alignment/v23/outputs/time_balanced_smoke16_attempt0/native_official_memory/seed0/updates.jsonl']
    for path in paths:
        if path.suffix=='.py':ast.parse(path.read_text(),filename=str(path))
        if path.suffix=='.sbatch':subprocess.run(['bash','-n',str(path)],check=True)
        sources[str(path.relative_to(ROOT))]=sha(path)
    tree=ast.parse((HERE/'run.py').read_text())
    forbidden={'backward','step','predict_action','evaluate_model','run_trial'}
    assert not [n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in forbidden]
    plan=dict(state='frozen_before_any_new_checkpoint_gradient_results',created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        v23_training_plan_sha256=training['identity_sha256'],models=models,samples=samples,
        selection='Earliest existing qualified training visit per dataset-task and original background/optical branch; all20 fixed before gradients, independent of control success',
        task_mapping='dataset_task_index differs from LIBERO suite case task index; raw_task_id and instruction retained; not20independent demonstrations',
        unique_selected_episodes=len({s['episode_index'] for s in samples}),
        objectives='half clean actionFM + half augmented actionFM + available clean future videoFM; auxiliary variants uniform/global/per-time relative Memory MSE, lambda0.1',
        primary_metrics=['All5 parameter groups: videoLoRA224/readers48/actionLoRA64/shared272/all336',
            'Auxiliary norm,reference norm,dot,cosine,ratio against action-only and action-plus-video gradients',
            'Each8 actual action memory,all/currentExternal/currentWrist/futureExternal/futureWrist gradient comparison to half augmented actionFM',
            'Three predetermined auxiliary formulations at each frozen checkpoint; mark hypothetical formulas separately from trained objective'],
        zero_norm='Cosine and conflict unavailable, never treat undefined as zero cosine',
        temporal_mapping='Two latent times,currentRGB0 and future latent groupingRGB2/4/6/8;14x28 spatial grid,external/wrist half14columns',
        noise='Same native index-based video seed100000+i and action seed500000+i; clean/aug noisy action input and time exact; no claim to replay full training trajectory',
        read_only='No optimizer created,backward accumulation,parameter updates or rollout; all336 values and allparameter identity/version,modes/hooks/RNG invariants required',
        no_future_leak='Ground truth future only original videoFM loss; actor feature API only CurrentObservation; actionlabels only FM supervision',
        historical_GPU_phase='Four old models sequentially in one owned H100 allocation; no training',
        balanced_GPU_phase='Only after original full5000 actual CPU admission; exact new checkpoint binding before gradients',
        inference='No inference change; these are training-mode fixed-input local gradients',
        interpretation='Gradient conflict/scale before clipping/Adam preconditioning is diagnostic, not actual optimizer-step attribution or control benefit. Do not change currentv23 teacher/head/LR/lambda or checkpoint from these measurements.',
        CPU_qualification_job=os.environ['SLURM_JOB_ID'],new_policy_training=0,new_policy_rollouts=0,
        real_Slurm_limits_required=True,GPU_hours_soft_cap=None,formal_or_reserved=False,goal_achieved=False,sources=sources)
    plan['identity_sha256']=digest(plan)
    with (HERE/'plan.json').open('x') as f:f.write(json.dumps(plan,indent=2)+'\n')
    checked(HERE/'plan.json')
    proof=dict(passed=True,CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],
        gradient_sum_matches_direct_toy=True,negative_dot_and_undefined_cosine_correct=True,
        detached_three_importance_formulas_checked=True,samples=20,all10_dataset_tasks_two_augmentation_branches=True,
        no_optimizer_update_or_rollout_calls_in_new_diagnostic=True,new_GPU_jobs=0,new_rollouts=0)
    with (HERE/'CPU_qualification.json').open('x') as f:f.write(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof,indent=2))

if __name__=='__main__':main()
