"""Actual C0 native-attention/RNG/gradient interface test; no optimizer updates."""
from pathlib import Path
import hashlib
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
from v50.runtime import Runtime
from .attention import NativeAttentionCapture,teacher_motion,KL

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
    assert json.loads((ROOT/'alignment/v53/visual_review.json').read_text())['all20clean_cases_and_both_views_AI_reviewed']
    safe_storage.BASE=BASE;safe_storage.storage_check(5_000_000)
    out=BASE/'probe_attempt0';assert not out.exists();out.mkdir()
    torch.manual_seed(0);np.random.seed(0)
    import random
    random.seed(0);torch.cuda.manual_seed_all(0)
    write(BASE/'probe_status.json',dict(status='running',stage='loading_C0',GPU_job=os.environ['SLURM_JOB_ID'],new_optimizer_updates=0))
    runtime=Runtime(out,arm='control');before=fingerprint(runtime.model)
    projected={id(p) for p in runtime.model.alignment_projector.parameters()}
    parameters=[p for p in runtime.model.parameters() if p.requires_grad and id(p) not in projected]
    video_ids={id(p) for p in runtime.e.transformer.parameters() if p.requires_grad}
    attention=runtime.model.action_model.native.model.transformer_blocks[14].attn1
    capture=NativeAttentionCapture(attention)
    rows=[];ratios=[];group_ratios={'video':[],'action_and_readers':[]};train=Windows('train');validation=Windows('validation')
    for index in plan['train_indices']:
        item=train.get(index);runtime.train_mode();saved=rng();target=runtime.teacher.targets(item,train)
        assert same_values(saved,rng()) and not target.requires_grad
        target_map,moving=teacher_motion(target);assert moving and item['future_valid'][0]
        # Independently verify external-camera/time layout against the original
        # two cached frame tensors, rather than trusting token names.
        cache=runtime.teacher.reference_root
        raw=[]
        for frame in [item['current_index'],item['current_index']+2]:
            value=torch.load(cache/f"train_e{item['episode_index']}_f{frame}_v0.pt",map_location='cpu',weights_only=False)
            raw.append(value['feature'].float().reshape(196,768))
        score=(raw[1]-raw[0]).norm(dim=-1);reference=(score+1e-12)/(score.sum()+196e-12)
        layout_error=float((reference-target_map[0].cpu()).abs().max())
        assert torch.allclose(reference,target_map[0].cpu(),atol=1e-6,rtol=1e-5)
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
        ratio=plan['target_auxiliary_gradient_ratio']*primary_norm['policy']/semantic_norm['policy'];assert np.isfinite(ratio)
        ratios.append(ratio)
        per_group={}
        for name in group_ratios:
            assert primary_norm[name]>0 and semantic_norm[name]>0
            per_group[name]=plan['target_auxiliary_gradient_ratio']*primary_norm[name]/semantic_norm[name]
            group_ratios[name].append(per_group[name])
        rows.append(dict(index=index,sample=item['key'],task=item['task_index'],action_native_exact=True,RNG_native_exact=True,target_camera_time_layout_max_error=layout_error,
            primary_gradient=primary_norm,semantic_gradient=semantic_norm,uniform_gradient=uniform_norm,
            attention_loss_to_actual_action_H17_gradient=gradient_to_H17,proposed_weight_global=ratio,proposed_weight_by_group=per_group,attention_contract=record))
        with (out/'train_gradients.jsonl').open('a') as stream:stream.write(json.dumps(rows[-1])+'\n')
        write(BASE/'probe_status.json',dict(status='running',stage='train_gradient_calibration',GPU_job=os.environ['SLURM_JOB_ID'],completed_train_windows=len(rows),new_optimizer_updates=0))
        del action_grads,semantic_grads,uniform_grads,video_grads,combined
        print(json.dumps(dict(completed_train_windows=index+1,proposed_weight=ratio)),flush=True)
    coefficient=min(statistics.median(values) for values in group_ratios.values());assert np.isfinite(coefficient) and coefficient>0
    coefficient_bounds_ok=1e-4<=coefficient<=100
    # Held-out readout only: does not fit coefficient or change any parameters.
    val_rows=[]
    for index in plan['validation_indices']:
        item=validation.get(index);runtime.model.eval()
        with torch.no_grad():
            target=runtime.teacher.targets(item,validation);target_map,moving=teacher_motion(target)
            f,_=runtime.action_conditioning_pass(item['current'],900+index);memories=runtime.memories(f,item['current'])
            torch.manual_seed(900+index);torch.cuda.manual_seed_all(900+index)
            with capture.observe():action=runtime.action_loss(memories,item)
            record=capture.take();semantic=KL(record['log_probability'],target_map);uniform=KL(record['log_probability'],torch.full_like(target_map,1/196))
        val_rows.append(dict(index=index,sample=item['key'],action_FM=float(action),semantic_KL=float(semantic),uniform_KL=float(uniform),moving=moving,
            native_context_relative_RMS=record['context_reconstruction_relative_RMS'],native_current_external_mass=record['current_external_mass']))
    assert fingerprint(runtime.model)==before,'Read-only probe modified trainable parameters'
    cost=runtime.teacher.cost();capture.close()
    current=validation.get(0)['current'];runtime.reference_cache.clear()
    def forbidden(*a,**k):raise AssertionError('Loss-only teacher entered native policy execution')
    runtime.teacher.targets=forbidden;runtime.teacher.model.forward=forbidden
    runtime.teacher=None
    del runtime.model.alignment_projector
    a=runtime.predict_action(current,81);b=runtime.predict_action(current,81)
    assert a.shape==(8,7) and np.isfinite(a).all() and np.array_equal(a,b)
    assert runtime.model.action_model.routing_trace==list(range(8))*4
    assert not capture.handles and runtime.teacher is None
    asset=SHARED/'assets/cosmos_visual_alignment/v54_native_attention_probe/probe_attempt0'
    asset.mkdir(parents=True,exist_ok=False);np.save(asset/'native_actions.npy',a)
    (out/'native_actions.npy').symlink_to(asset/'native_actions.npy')
    value=dict(status='completed_readonly_GPU_attention_probe',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'],train_indices=plan['train_indices'],training_gradient_rows=rows,
        heldout_readouts=val_rows,coefficient_calibrated_on_clean_train_only=coefficient,
        coefficient_rule='Minimum of video/action-reader group medians, each targeting0.1 primary(action+video) gradient. Uniformcontrol would use samecoefficient.',coefficient_bounds_ok=coefficient_bounds_ok,
        all_global_coefficient_proposals=ratios,all_group_coefficient_proposals=group_ratios,
        target_auxiliary_gradient_ratio=plan['target_auxiliary_gradient_ratio'],all_trainable_parameters_unchanged=True,
        native_forward_and_RNG_exact=True,actual_QKV_observed_not_recomputed=True,
        source_layer='native block14, crossroute7, warmH17base plus H27 residualreader',
        native_state_prefix=1,physical_action_offset=2,native_query_index=3,no_action_position_changes=True,
        teacher_target_not_actor_input=True,attention_capture_removed_before_policy_inference=True,
        native_sampler_exact_teacher_forbidden=True,teacher_object_absent_from_runtime_inference=True,teacher_cost_probe_scope=cost,
        new_optimizer_updates=0,new_rollouts=0,policy_training_admitted=False)
    write(BASE/'probe_completed.json',value)
    write(BASE/'probe_status.json',dict(status='completed',GPU_job=os.environ['SLURM_JOB_ID'],new_optimizer_updates=0,policy_training_admitted=False))
    print(json.dumps(dict(status=value['status'],coefficient=coefficient,new_optimizer_updates=0)))


if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        write(BASE/'probe_failure.json',dict(status='failed_readonly_probe_no_policy_training',utc=now(),error=traceback.format_exc()))
        raise
