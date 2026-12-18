"""Restore the actual selected v104Runtime checkpoint, never old v98/5000."""
import json
from pathlib import Path
import random
import numpy as np
from v33.common import ROOT,sha,write
from .common import TRAIN,BASE,FAMILY,checked_plan
from .selection import selected_record

ARMS=('none','current','future')


def pinned_model(arm):
    assert arm in ARMS
    proof=json.loads((TRAIN/'completed.json').read_text())
    p=json.loads((TRAIN/'plan.json').read_text())
    chosen=selected_record(proof,p,arm)
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    cp=chosen['receipt'];assert cp['exact_training_resume_available'] and not cp['tensor_or_optimizer_precision_changed']
    assert sha(cp['path'])==cp['sha256'] and Path(cp['path']).stat().st_size==cp['bytes']
    return p,dict(arm=arm,step=chosen['step'],checkpoint=cp['path'],sha256=cp['sha256'],receipt=cp)


def restore(out,arm):
    import torch
    from wrappers.models import CurrentObservation
    from v104_action_key_runtime.runtime import Runtime
    from v92_checkpoint_io.checkpoint import load
    execution,_=checked_plan();p,model=pinned_model(arm)
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    rt=Runtime(Path(out),arm,0,inference=True)
    x=load(model['receipt'],rt,p,opt=None)
    assert x['step']==model['step'] and x['exact_training_resume_available']
    own=dict(rt.model.named_parameters());assert len(x['parameters'])==336
    assert all(torch.equal(own[n].detach().cpu(),v) for n,v in x['parameters'].items())
    del x
    assert rt.teacher is None and not hasattr(rt,'validation_teacher')
    assert rt._action_key_outputs is None
    absent=['state_heads','alignment_projector','anchor_readout','svam_decouplers','svam_fusion']
    assert all(not hasattr(rt.model,n) for n in absent)
    assert not hasattr(rt.model.action_model,'predictor') and not hasattr(rt.model.action_model,'reader')
    # Existing fixed first canonical observation only; no dataset get() and no
    # future image/state/action file is needed for deployment qualification.
    first=execution['preflight_current_input'];assert sha(first['path'])==first['sha256']
    with np.load(first['path'],allow_pickle=False) as item:
        assert set(item.files)=={'image','wrist_image','proprio','instruction'}
        current=CurrentObservation(item['image'],item['wrist_image'],item['proprio'],str(item['instruction'].item()))
    observations=[];positions=[];handles=[];native=rt.model.action_model.native
    for i in range(8):
        def observe(module,args,kwargs,index=i):
            q=args[0] if args else kwargs['hidden_states'];memory=kwargs['encoder_hidden_states']
            observations.append(dict(reader=index,query_shape=list(q.shape),memory_shape=list(memory.shape)))
            assert q.shape[1]==9 and memory.shape[1:]==(784,2048)
        handles.append(native.model.transformer_blocks[2*i].attn1.register_forward_pre_hook(observe,with_kwargs=True))
    handles.append(native.position_embedding.register_forward_pre_hook(lambda module,args:positions.append(args[0].detach().cpu().tolist())))
    rt.model.eval()
    try:
        before=rt.predict_action(current,7)
        assert len(observations)==32 and [r['reader'] for r in observations]==list(range(8))*4
        assert positions and all(value==list(range(8)) for value in positions)
    finally:
        for h in handles:h.remove()
    rt.model.eval().requires_grad_(False);after=rt.predict_action(current,7)
    assert np.array_equal(before,after) and before.shape==(8,7) and np.isfinite(after).all()
    assert rt._action_key_outputs is None and rt.model.action_model._memories is None
    assert rt.model.action_model.routing_trace==list(range(8))*4
    with torch.no_grad():features,mapping=rt.action_conditioning_pass(current,7)
    assert not mapping['GT_future_in_condition'] and mapping['latent_rgb_groups']==[[0],[2,4,6,8]]
    del features
    contract=dict(status='completed_real_deployment_restore',family=FAMILY,arm=arm,
        full_training_budget_steps=20000,checkpoint_step=model['step'],checkpoint_sha256=model['sha256'],
        main_plan_sha256=p['identity_sha256'],uncompressed_checkpoint_sha256=model['receipt']['uncompressed_sha256'],
        strict_FP32_trainable_tensors=336,original_native784_retained=True,
        original_action_positions_normalization_precision_replanning=True,actual9queries_8action_indices=True,
        actual_eight_readers_four_steps=observations,current_RGB_only=True,future_noise_latent_slots_present=True,
        native_latent_time_slots=2,true_future_in_actor_input=False,current_input_preflight_has_no_future_fields=True,
        online_teacher=False,teacher_objects_absent=True,loss_modules_allocated_in_inference=False,
        predicted32_branch_absent=True,action_key_training_cache_absent=True,
        pre_freeze_and_frozen_physical_actions_exact=True,optimizer_updates=0,new_rollouts=0)
    write(Path(out)/'inference_contract.json',contract)
    return rt,contract,model
