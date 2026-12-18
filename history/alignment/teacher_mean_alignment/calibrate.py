"""No-update GPU fidelity/gradient gate for the new mean-supervision objective."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import subprocess

from absolute_kv_teacher_feasibility.probe import ROOT, read, write, sha, digest

BASE=Path(__file__).resolve().parent
FEAS=ROOT/'alignment/absolute_kv_teacher_feasibility'
DENSE=ROOT/'alignment/clean_dense_windows/plan.json'


def prepare():
    assert not (BASE/'calibration_plan.json').exists()
    latest=read(FEAS/'LATEST.json');assert sha(latest['summary'])==latest['sha256']
    result=read(latest['summary'])
    assert result['feasibility_gate'] and result['validation_episodes']==71
    assert all(r['relative_MSE']<1 and r['teacher_MSE']<r['shuffled_teacher_MSE'] for r in result['views'])
    for job in (result['GPU_job'],result['CPU_job']):
        state=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode'],text=True)
        assert job+'|COMPLETED|0:0' in state
    dense=read(DENSE);assert dense['identity_sha256']==digest({k:v for k,v in dense.items() if k!='identity_sha256'})
    chosen={}
    for row in dense['schedule']:
        key=(row['window']['task_index'],row['stage'])
        if key not in chosen:chosen[key]=row
    assert set(chosen)=={(task,stage) for task in range(10) for stage in range(3)}
    samples=sorted(chosen.values(),key=lambda r:r['index'])
    source=read(ROOT/'alignment/policy_reference_alignment/training_plans/reference_control.json')
    extraction_ptr=read(FEAS/'GPU_COMPLETED.json');extraction=read(extraction_ptr['path'])
    assert extraction['full_trainable_optimizer_RNG_unchanged'] and extraction['C0_all142_validation_action_FM_exact']
    original=read(FEAS/'plan.json');assert original['checkpoint']==source['initialization']==dense['common_initialization']
    files=[Path(__file__),BASE/'objective.py',BASE/'CALIBRATE_GPU.sbatch',BASE/'CPU_objective_verified.json',
           DENSE,ROOT/'alignment/clean_dense_windows/prepare.py',Path(latest['summary']),
           Path(extraction_ptr['path']),FEAS/'plan.json',FEAS/'fit.py',
           ROOT/'alignment/policy_reference_alignment/training_plans/reference_control.json']
    sources=dict(source['sources']);sources.update({str(f.relative_to(ROOT)):sha(f) for f in files})
    assert read(BASE/'CPU_objective_verified.json')['source_sha256']==sha(BASE/'objective.py')
    plan=dict(utc=datetime.now(timezone.utc).isoformat(),common_initialization=source['initialization'],
      readout=result['fitted_readout'],feature_asset=extraction['feature_asset'],
      feature_specs=original['samples'],readout_summary=latest['summary'],
      samples=samples,selection='First occurrence of each task x trajectory third in locked fresh clean20k list; no outcome filtering.',
      FP32_max_normalized_target_error_tolerance=.001,FP32_validation_MSE_error_tolerance=1e-5,
      gradient_target_median_ratio=.1,maximum_probe_gradient_ratio=1.,
      weight_formula='min(.1/median(mean_loss_grad_norm/action_FM_grad_norm), 1/max_ratio), videoLoRA+bridge only; one global constant, no per-action/sample weighting.',
      tests=['All1066 cached teacher means: FP64 vs FP32 predictor and independent validation MSE parity',
        'Actual train-mode forward/capture parity and existing mean-extractor parity',
        'Nonzero finite videoLoRA and bridge mean-loss gradients; frozen teacher/readout; no direct action-query gradient',
        'Future RGB/action label poisoning preserves current K/V means; truncated teacher episode preserves target after cache clearing',
        'Full trainable/AdamW/RNG unchanged; same physical8x7 actions before/after'],
      retained_policy_updates=0,new_rollouts=0,Plus_inputs=0,new_Shared_assets=0,
      new_policy_training_admitted=False,sources=sources)
    plan['identity_sha256']=digest(plan);write(BASE/'calibration_plan.json',plan)
    print('MEAN_ALIGNMENT_NO_UPDATE_GATE_LOCKED',plan['identity_sha256'],flush=True)


def checked():
    p=read(BASE/'calibration_plan.json')
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(ROOT/name)==value for name,value in p['sources'].items())
    return p


def run():
    import numpy as np
    import torch
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    from native_kv_weight_followup.training import restore,state
    from native_kv_weight_followup.segments import checked as original_plan
    from native_kv_weight_followup.state_digest import digest_state
    from native_kv_weight_followup.update import CurrentTeacher,action_seed
    from v508_paired_visual_training_path.losses import capture
    from v97_temporal_correspondence.objective import native_fields
    from v6.data import Windows
    from v6.checkpoint import rng
    from v34.verify_training import same_values
    from v67_arps.utils import fingerprint
    from .objective import FrozenMeanReadout,current_means,READERS,KINDS

    live_allocation();assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=checked();job=os.environ['SLURM_JOB_ID'];out=BASE/('GPU_'+job);out.mkdir()
    write(out/'plan_at_execution.json',p)
    targeter=FrozenMeanReadout(p['readout'],'cuda');exact=FrozenMeanReadout(p['readout'],'cuda',torch.float64)
    assert targeter.channels==exact.channels==768
    asset=p['feature_asset'];assert sha(asset['path'])==asset['sha256']
    with np.load(asset['path'],allow_pickle=False) as arrays:
        x=torch.as_tensor(arrays['teacher_mean'],device='cuda')
        y=torch.as_tensor(arrays['native_mean'].transpose(0,2,1,3,4).copy(),device='cuda')
    tasks=[s['spec']['task_index'] for s in p['feature_specs']]
    predicted32=targeter.target(x,tasks);predicted64=exact.target(x,tasks)
    max_error=float((predicted32.double()-predicted64).abs().max())
    assert max_error<=p['FP32_max_normalized_target_error_tolerance']
    mse32=(targeter.normalize_student(y,tasks)-predicted32).square().mean((-1,-2,-3))
    mse64=(exact.normalize_student(y,tasks)-predicted64).square().mean((-1,-2,-3))
    summary=read(p['readout_summary']);precision=[]
    for view in (0,1):
        measured32=float(mse32[924:,view].mean());measured64=float(mse64[924:,view].mean())
        reference=summary['views'][view]['teacher_MSE']
        assert abs(measured64-reference)<1e-8
        assert abs(measured32-reference)<p['FP32_validation_MSE_error_tolerance']
        precision.append(dict(view=view,CPU_FP64_MSE=reference,GPU_FP64_MSE=measured64,GPU_FP32_MSE=measured32))
    write(out/'precision_verified.json',dict(max_normalized_target_error=max_error,views=precision))
    del exact,x,y,predicted32,predicted64,mse32,mse64
    runtime,opt=restore(out/'runtime',original_plan())
    assert fingerprint(runtime.model)==p['common_initialization']['fingerprint'] and runtime.teacher is None
    teacher=CurrentTeacher();data=Windows('train');fixture=Windows('validation').get(0)['current']
    before=digest_state(state(runtime,opt));physical=runtime.predict_action(fixture,81)
    assert physical.shape==(8,7)
    video=[v for v in runtime.e.transformer.parameters() if v.requires_grad]
    bridge=[v for v in runtime.model.action_model.bridge.parameters() if v.requires_grad]
    values=[v for name,v in runtime.model.action_model.native.named_parameters() if v.requires_grad and '.to_v.' in name]
    queries=[v for name,v in runtime.model.action_model.native.named_parameters() if v.requires_grad and '.to_q.' in name]
    counts=[sum(v.numel() for v in group) for group in (video,bridge,values,queries)]
    assert counts==[3440640,4244480,278528,196608] and sum(counts)==8160256
    parameters=video+bridge+values+queries
    assert len({id(v) for v in parameters})==len(parameters)
    boundaries=np.cumsum([0,len(video),len(bridge),len(values),len(queries)]).tolist()

    def norm(gradients):
        actual=[g.float().square().sum() for g in gradients if g is not None]
        return float(torch.stack(actual).sum().sqrt()) if actual else 0.

    def forward(item,index,verify=False):
        features,mapping=runtime.action_conditioning_pass(item['current'],100000+index)
        assert not mapping['GT_future_in_condition'] and mapping['camera_order']==['external','wrist']
        memories=runtime.memories(features,item['current'])
        if verify:
            with action_seed(index):baseline=runtime.action_loss(memories,item)
        with action_seed(index),capture(runtime.model.action_model) as outputs:
            action=runtime.action_loss(memories,item)
        if verify:assert torch.equal(action,baseline)
        means=current_means(outputs)
        if verify:
            legacy=torch.stack([torch.stack([native_fields(outputs[r,k][:1])[:,0].mean(-2)[0]
                for k in KINDS],dim=1) for r in READERS])
            assert torch.equal(means[0].permute(1,0,2,3),legacy)
        assert runtime.model.action_model._memories is None
        return action,means

    records=[];poison_proof=None
    with (out/'gradients.jsonl').open('x',buffering=1) as stream:
        for ordinal,spec in enumerate(p['samples']):
            item=data.at(spec['window']);runtime.train_mode();incoming=rng()
            target=teacher.current(item,data).mean(-2)
            action,means=forward(item,spec['index'],verify=ordinal==0)
            auxiliary=targeter.loss(means,target,[item['task_index']])
            ga=torch.autograd.grad(action,parameters,allow_unused=True,retain_graph=True)
            gm=torch.autograd.grad(auxiliary,parameters,allow_unused=True)
            groups={}
            for g,name in enumerate(('video','bridge','value_LoRA','query_LoRA')):
                aa,mm=ga[boundaries[g]:boundaries[g+1]],gm[boundaries[g]:boundaries[g+1]]
                a,m=norm(aa),norm(mm);groups[name]=dict(action_norm=a,mean_norm=m)
                assert np.isfinite(a) and np.isfinite(m)
            assert groups['video']['mean_norm']>0 and groups['bridge']['mean_norm']>0
            assert groups['query_LoRA']['mean_norm']==0
            vg_action=norm(ga[:boundaries[2]]);vg_mean=norm(gm[:boundaries[2]])
            assert vg_action>0 and vg_mean>0
            if ordinal==0:
                modified=dict(item,actions=-item['actions'].copy(),future_rgb=np.full_like(item['future_rgb'],127))
                with torch.no_grad():_,poisoned=forward(modified,spec['index'])
                assert torch.equal(means.detach(),poisoned)
                key=(data.split,item['episode_index'],item['current_index']);teacher.cache.pop(key)
                class PastOnly:
                    split=data.split
                    def episode(self,index):
                        table,frames=data.episode(index);end=item['current_index']+1
                        return table.iloc[:end],{k:v[:end] for k,v in frames.items()}
                truncated=teacher.current(modified,PastOnly()).mean(-2)
                assert torch.equal(target,truncated)
                poison_proof=dict(future_RGB_and_future_action_label_changes_current_means_exact=True,
                    teacher_real_encoding_after_cache_clear_current_past_only_exact=True,
                    legacy_actual_mean_extractor_exact=True,actor_FM_with_without_hook_exact=True)
            assert same_values(incoming,rng())
            record=dict(ordinal=ordinal,spec=spec,action_FM=float(action),mean_loss=float(auxiliary),
              gradient_groups=groups,video_bridge_mean_to_action_gradient_ratio=vg_mean/vg_action)
            records.append(record);stream.write(__import__('json').dumps(record)+'\n')
            del ga,gm,action,auxiliary,means,target
            print('REAL_MEAN_GRADIENT_WINDOW',ordinal+1,len(p['samples']),flush=True)
    ratios=np.array([r['video_bridge_mean_to_action_gradient_ratio'] for r in records])
    weight=min(p['gradient_target_median_ratio']/float(np.median(ratios)),
               p['maximum_probe_gradient_ratio']/float(ratios.max()))
    assert np.isfinite(weight) and weight>0
    assert digest_state(state(runtime,opt))==before
    np.testing.assert_array_equal(physical,runtime.predict_action(fixture,81))
    assert digest_state(state(runtime,opt))==before and all(v.grad is None for v in parameters)
    assert runtime.teacher is None and not any(v.requires_grad or v.grad is not None for v in teacher.original.model.parameters())
    result=dict(status='completed_actual_no_update_mean_objective_gate',GPU_job=job,plan=p['identity_sha256'],
      precision=precision,max_FP32_normalized_target_error=max_error,samples=records,poison=poison_proof,
      trainable_group_counts=counts,all_video_bridge_mean_gradients_nonzero=True,teacher_readout_frozen=True,
      full_trainable_optimizer_RNG_unchanged=True,physical8x7_actions_before_after_exact=True,
      selected_global_mean_loss_weight=weight,selection_uses_original_clean_train_only=True,
      weighted_gradient_ratio_median=float(np.median(weight*ratios)),weighted_gradient_ratio_max=float((weight*ratios).max()),
      teacher_cost=teacher.cost(),retained_policy_updates=0,new_rollouts=0,Plus_inputs=0,new_Shared_assets=0,
      new_policy_training_admitted=False)
    write(out/'completed.json',result)
    write(BASE/'CALIBRATION_COMPLETED.json',dict(path=str(out/'completed.json'),sha256=sha(out/'completed.json'),job=job))
    print('MEAN_ALIGNMENT_ACTUAL_GRADIENT_GATE_COMPLETE',weight,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','run'))
    {'prepare':prepare,'run':run}[parser.parse_args().stage]()
