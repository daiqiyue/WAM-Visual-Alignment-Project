"""Strict trained5000 only; no speculative early-model or latest fallback."""
import json,random
from pathlib import Path
import numpy as np
import torch
from v33.common import ROOT,sha,write
from v6.data import Windows
from v98_native_relation_qualification.runtime import Runtime
from v92_checkpoint_io.checkpoint import load
from .common import TRAIN

ARMS=('none','current','future')


def pinned_model(arm):
    assert arm in ARMS
    proof=json.loads((TRAIN/'completed.json').read_text())
    assert proof['status']=='completed_all3_native_relation5000_CPU_verified'
    p=json.loads((TRAIN/'plan.json').read_text());assert proof['plan_sha256']==p['identity_sha256']
    assert p['baseline_reuse']['admitted'] is False,'This locked execution expects three genuinely new trained models'
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    result=next(r for r in proof['results'] if r['arm']==arm)
    assert result['updates']==result['new_training_updates']==result['selected_evaluation_step']==5000
    point=next(c for c in result['checkpoints'] if c['step']==5000)
    cp=point['receipt'];assert cp['exact_training_resume_available'] and point['roundtrip']['optimizer_RNG_exact']
    assert sha(cp['path'])==cp['sha256'] and Path(cp['path']).stat().st_size==cp['bytes']
    return p,dict(arm=arm,step=5000,checkpoint=cp['path'],sha256=cp['sha256'],receipt=cp)


def restore(out,arm):
    p,model=pinned_model(arm)
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    rt=Runtime(Path(out),arm,0,inference=True)
    x=load(model['receipt'],rt,p,opt=None)
    assert x['step']==5000 and x['exact_training_resume_available']
    own=dict(rt.model.named_parameters());assert len(x['parameters'])==336
    assert all(torch.equal(own[n].detach().cpu(),v) for n,v in x['parameters'].items())
    del x
    assert rt.teacher is None and not hasattr(rt,'validation_teacher')
    absent=['state_heads','alignment_projector','anchor_readout','svam_decouplers','svam_fusion']
    assert all(not hasattr(rt.model,n) for n in absent)
    assert not hasattr(rt.model.action_model,'predictor') and not hasattr(rt.model.action_model,'reader')
    rt.model.eval();current=Windows('validation').get(0)['current']
    observations=[];positions=[];handles=[]
    native=rt.model.action_model.native
    for i in range(8):
        def observe(module,args,kwargs,index=i):
            q=args[0] if args else kwargs['hidden_states'];m=kwargs['encoder_hidden_states']
            observations.append(dict(reader=index,query_shape=list(q.shape),memory_shape=list(m.shape)))
            assert q.shape[1]==9 and m.shape[1:]==(784,2048)
        handles.append(native.model.transformer_blocks[2*i].attn1.register_forward_pre_hook(observe,with_kwargs=True))
    handles.append(native.position_embedding.register_forward_pre_hook(lambda module,args:positions.append(args[0].detach().cpu().tolist())))
    try:
        before=rt.predict_action(current,7)
        assert len(observations)==32 and [o['reader'] for o in observations]==list(range(8))*4
        assert positions and all(p==list(range(8)) for p in positions)
    finally:
        for h in handles:h.remove()
    rt.model.eval().requires_grad_(False)
    after=rt.predict_action(current,7)
    assert np.array_equal(before,after) and before.shape==(8,7) and np.isfinite(after).all()
    assert rt.model.action_model.routing_trace==list(range(8))*4 and rt.model.action_model._memories is None
    contract=dict(status='completed_real_deployment_restore',family='v100_native_relation',arm=arm,
        checkpoint_step=5000,checkpoint_sha256=model['sha256'],main_plan_sha256=p['identity_sha256'],
        uncompressed_checkpoint_sha256=model['receipt']['uncompressed_sha256'],strict_FP32_trainable_tensors=336,
        original_native784_retained=True,original_action_positions_normalization_precision_replanning=True,
        actual9queries_8action_indices=True,actual_eight_readers_four_steps=observations,
        online_teacher=False,teacher_objects_absent=True,loss_modules_allocated_in_inference=False,
        predicted32_branch_absent=True,pre_freeze_and_frozen_physical_actions_exact=True,
        current_input_only=True,true_future_in_actor_input=False,optimizer_updates=0,new_rollouts=0)
    write(Path(out)/'inference_contract.json',contract)
    return rt,contract,model
