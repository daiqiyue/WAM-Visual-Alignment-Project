"""Actual C0 native-attention/RNG/gradient interface test; no optimizer updates."""
from pathlib import Path
import hashlib
import av
import csv
import json
import os
import statistics
import numpy as np
import torch
from v33.common import ROOT,SHARED,allocation,digest,now,sha,write
from v34 import safe_storage
from v34.verify_training import same_values
from v6.checkpoint import rng,restore_rng
from v6.data import Windows
from v56.runtime import Runtime
from v54.attention import NativeAttentionCapture,KL,teacher_motion
from .teacher import FrozenCSATeacher,precision_flags

BASE=Path(__file__).resolve().parent


def fingerprint(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        if p.requires_grad:h.update(name.encode());h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def norms(gradients,parameters,video_ids):
    values=[g.float().square().sum() for g in gradients if g is not None]
    video=[g.float().square().sum() for g,p in zip(gradients,parameters) if g is not None and id(p) in video_ids]
    action=[g.float().square().sum() for g,p in zip(gradients,parameters) if g is not None and id(p) not in video_ids]
    calc=lambda a:float(torch.stack(a).sum().sqrt()) if a else 0.
    return dict(policy=calc(values),video=calc(video),action_and_readers=calc(action))


def main():
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    plan=json.loads((BASE/'plan.json').read_text())
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    assert json.loads((ROOT/'alignment/v62/visual_review.json').read_text())['images_viewed']==40
    safe_storage.BASE=BASE;safe_storage.storage_check(50_000_000)
    out=BASE/'probe_attempt0';assert not out.exists();out.mkdir()
    torch.manual_seed(0);np.random.seed(0)
    import random
    random.seed(0);torch.cuda.manual_seed_all(0)
    write(BASE/'probe_status.json',dict(status='running',stage='loading_C0',GPU_job=os.environ['SLURM_JOB_ID'],new_optimizer_updates=0))
    runtime=Runtime(out,arm='uniform_attention');before=fingerprint(runtime.model)
    trainable_count=sum(p.requires_grad for p in runtime.model.parameters())
    assert trainable_count==340
    constructor_rng=rng();constructor_flags=precision_flags();csa=FrozenCSATeacher()
    assert same_values(constructor_rng,rng()) and constructor_flags==precision_flags()
    projected={id(p) for p in runtime.model.alignment_projector.parameters()}
    parameters=[p for p in runtime.model.parameters() if p.requires_grad and id(p) not in projected]
    video_ids={id(p) for p in runtime.e.transformer.parameters() if p.requires_grad}
    attention=runtime.model.action_model.native.model.transformer_blocks[14].attn1
    capture=NativeAttentionCapture(attention)
    rows=[];ratios=[];group_ratios={'video':[],'action_and_readers':[]};train=Windows('train');validation=Windows('validation')
    precision_rows=[]
    cpu_plan=json.loads((ROOT/'alignment/v61/diagnostic_plan.json').read_text())
    with np.load(ROOT/'alignment/v62/results/maps.npz',allow_pickle=False) as arrays:reference_maps=arrays['raw'].copy()
    cpu_rows=list(csv.DictReader((ROOT/'alignment/v62/results/measurements.csv').open()))
    for window in cpu_plan['windows']:
        for view in range(2):
            rgb=None
            with av.open(str(ROOT/window['videos'][view])) as container:
                container.streams.video[0].codec_context.thread_count=1
                for frame_index,frame in enumerate(container.decode(video=0)):
                    if frame_index==window['frame']:rgb=frame.to_ndarray(format='rgb24');break
            assert rgb is not None
            position=len(precision_rows);assert hashlib.sha256(rgb.tobytes()).hexdigest()==cpu_rows[position]['rgb_sha256']
            saved=rng();flags=precision_flags();probability,metadata=csa.map_rgb(rgb,window['task_index'])
            assert same_values(saved,rng()) and flags==precision_flags()
            difference=np.abs(probability.cpu().numpy().reshape(14,14)-reference_maps[position])
            maximum=float(difference.max());TV=float(difference.sum()/2)
            assert maximum<=plan['CPU_GPU_max_abs_tolerance'] and TV<=plan['CPU_GPU_TV_tolerance'],(position,maximum,TV)
            precision_rows.append(dict(index=position,max_abs=maximum,TV=TV,metadata=metadata,RNG_and_precision_flags_unchanged=True))
    assert len(precision_rows)==40
    write(out/'CPU_GPU_label_precision.json',precision_rows)

    for index in plan['train_indices']:
        item=train.get(index);runtime.train_mode();saved=rng();target=runtime.teacher.targets(item,train)
        assert same_values(saved,rng()) and not target.requires_grad
        flags=precision_flags();target_map,projection=csa.target(item,train)
        _,moving=teacher_motion(target)
        projection['matched_uniform_eligible']=bool(moving and item['future_valid'][0])
        assert flags==precision_flags()
        assert item['future_valid'][0]
        assert same_values(saved,rng()), 'Reading currentRGB loss-only CSA target changed RNG'
        layout_error=0.
        features,_=runtime.action_conditioning_pass(item['current'],100000+index)
        memories=runtime.memories(features,item['current']);torch.manual_seed(500000+index);torch.cuda.manual_seed_all(500000+index)
        prior=rng();original=runtime.action_loss(memories,item);after=rng()
        restore_rng(prior)
        with capture.observe():observed=runtime.action_loss(memories,item)
        record=capture.take()
        assert torch.equal(original,observed) and same_values(after,rng()), 'Observation changed actual native action or RNG'
        assert runtime.model.action_model.routing_trace==list(range(8))
        semantic=KL(record['log_probability'],target_map);uniform=KL(record['log_probability'],torch.full_like(target_map,1/196))
        point=runtime.alignment_loss(features,target,item['future_valid'])
        get=lambda loss:torch.autograd.grad(loss,parameters,retain_graph=True,allow_unused=True)
        action_grads=get(observed);semantic_grads=get(semantic);uniform_grads=get(uniform)
        gradient_to_H17=float(torch.autograd.grad(semantic,features[17],retain_graph=True)[0].float().norm())
        assert gradient_to_H17>0
        semantic_norm=norms(semantic_grads,parameters,video_ids);uniform_norm=norms(uniform_grads,parameters,video_ids)
        assert semantic_norm['video']>0 and semantic_norm['action_and_readers']>0
        del original,observed,semantic,uniform,point,features,memories,record['log_probability']
        if bool(item['future_valid'].all()):
            video=runtime.video_training_pass(item['current'],item['future_rgb'],110000+index)
            video_grads=torch.autograd.grad(video,parameters,allow_unused=True);del video
        else:video_grads=[None]*len(parameters)
        combined=[None if a is None and b is None else b if a is None else a if b is None else a+b for a,b in zip(action_grads,video_grads)]
        primary_norm=norms(combined,parameters,video_ids);assert primary_norm['policy']>0
        ratio=plan['fixed_attention_weight']*semantic_norm['policy']/primary_norm['policy'];assert np.isfinite(ratio)
        ratios.append(ratio)
        per_group={}
        for name in group_ratios:
            assert primary_norm[name]>0 and semantic_norm[name]>0
            per_group[name]=plan['fixed_attention_weight']*semantic_norm[name]/primary_norm[name]
            group_ratios[name].append(per_group[name])
        rows.append(dict(index=index,sample=item['key'],task=item['task_index'],action_native_exact=True,RNG_native_exact=True,target_metadata=projection,
            primary_gradient=primary_norm,semantic_gradient=semantic_norm,uniform_gradient=uniform_norm,
            attention_loss_to_actual_action_H17_gradient=gradient_to_H17,actual_weighted_aux_primary_gradient_ratio=ratio,actual_weighted_group_ratios=per_group,attention_contract=record))
        with (out/'train_gradients.jsonl').open('a') as stream:stream.write(json.dumps(rows[-1])+'\n')
        write(BASE/'probe_status.json',dict(status='running',stage='train_gradient_probe',GPU_job=os.environ['SLURM_JOB_ID'],completed_train_windows=len(rows),new_optimizer_updates=0))
        del action_grads,semantic_grads,uniform_grads,video_grads,combined
        print(json.dumps(dict(completed_train_windows=index+1,weighted_aux_primary_ratio=ratio)),flush=True)
    coefficient=plan['fixed_attention_weight'];assert np.isfinite(coefficient) and coefficient>0
    coefficient_bounds_ok=1e-4<=coefficient<=100
    # Held-out readout only: does not fit coefficient or change any parameters.
    val_rows=[]
    for index in plan['validation_indices']:
        item=validation.get(index);runtime.model.eval()
        with torch.no_grad():
            saved=rng();flags=precision_flags();target=runtime.teacher.targets(item,validation)
            target_map,projection=csa.target(item,validation);_,moving=teacher_motion(target)
            projection['matched_uniform_eligible']=bool(moving and item['future_valid'][0])
            assert same_values(saved,rng()) and flags==precision_flags()
            f,_=runtime.action_conditioning_pass(item['current'],900+index);memories=runtime.memories(f,item['current'])
            torch.manual_seed(900+index);torch.cuda.manual_seed_all(900+index)
            with capture.observe():action=runtime.action_loss(memories,item)
            record=capture.take();semantic=KL(record['log_probability'],target_map);uniform=KL(record['log_probability'],torch.full_like(target_map,1/196))
        val_rows.append(dict(index=index,sample=item['key'],action_FM=float(action),CSA_attention_KL=float(semantic),uniform_KL=float(uniform),eligible=projection['matched_uniform_eligible'],target_metadata=projection,
            native_context_relative_RMS=record['context_reconstruction_relative_RMS'],native_current_external_mass=record['current_external_mass']))
    after_fingerprint=fingerprint(runtime.model)
    assert after_fingerprint==before,'Read-only probe modified trainable parameters'
    cost=runtime.teacher.cost();capture.close()
    current=validation.get(0)['current'];runtime.reference_cache.clear()
    def forbidden(*a,**k):raise AssertionError('Loss-only teacher entered native policy execution')
    csa_cost=csa.cost();assert all(p.grad is None for p in csa.model.parameters())
    csa.map_rgb=forbidden;del csa.model;csa=None
    assert csa is None
    runtime.teacher.targets=forbidden
    assert runtime.teacher.model is None
    runtime.teacher=None
    del runtime.model.alignment_projector
    a=runtime.predict_action(current,81);b=runtime.predict_action(current,81)
    assert a.shape==(8,7) and np.isfinite(a).all() and np.array_equal(a,b)
    assert runtime.model.action_model.routing_trace==list(range(8))*4
    assert not capture.handles and runtime.teacher is None
    asset=SHARED/'assets/cosmos_visual_alignment/v63_CSA_policy_interface/probe_attempt0'
    asset.mkdir(parents=True,exist_ok=False);np.save(asset/'native_actions.npy',a)
    (out/'native_actions.npy').symlink_to(asset/'native_actions.npy')
    value=dict(status='completed_readonly_GPU_CSA_policy_interface',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'],train_indices=plan['train_indices'],training_gradient_rows=rows,
        heldout_readouts=val_rows,fixed_attention_weight_same_as_uniform_control=coefficient,
        coefficient_rule='Existing v56uniform coefficient fixed before measurements; no recalibration or tuning.',coefficient_bounds_ok=coefficient_bounds_ok,
        all_weighted_policy_gradient_ratios=ratios,weighted_group_gradient_ratios=group_ratios,
        CPU_GPU_precision_rows=precision_rows,additional_CSA_teacher_cost=csa_cost,all_trainable_parameters_unchanged=True,
        native_forward_and_RNG_exact=True,actual_QKV_observed_not_recomputed=True,
        source_layer='native block14, crossroute7, warmH17base plus H27 residualreader',
        native_state_prefix=1,physical_action_offset=2,native_query_index=3,no_action_position_changes=True,
        teacher_target_not_actor_input=True,teacher_uses_current_clean_RGB_and_task_only=True,additional_clean_camera_metadata=False,attention_capture_removed_before_policy_inference=True,
        native_sampler_exact_teacher_forbidden=True,teacher_object_absent_from_runtime_inference=True,teacher_cost_probe_scope=cost,
        new_optimizer_updates=0,new_rollouts=0,policy_training_admitted=False,
        trainable_policy_tensor_count=trainable_count,teacher_RNG_and_precision_flags_restored=True,
        trainable_fingerprint_before=before,trainable_fingerprint_after=after_fingerprint,
        optimizer_and_checkpoint_restore_qualification='not run by this read-only probe',
        target_scope='Currentexternal CLIP-CSA taskcosine spatial target only, not GTmask; matcheduniform motion/future mask recorded; rawloss gradients measured withoutoptimizerupdates.')
    write(BASE/'probe_completed.json',value)
    write(BASE/'probe_status.json',dict(status='completed',GPU_job=os.environ['SLURM_JOB_ID'],new_optimizer_updates=0,policy_training_admitted=False))
    print(json.dumps(dict(status=value['status'],coefficient=coefficient,new_optimizer_updates=0)))


if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        write(BASE/'probe_failure.json',dict(status='failed_readonly_probe_no_policy_training',utc=now(),error=traceback.format_exc()))
        raise
