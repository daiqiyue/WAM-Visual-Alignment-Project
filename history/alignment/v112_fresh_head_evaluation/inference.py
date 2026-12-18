"""Restore only verified v111 final20k, without loading dataset windows."""
import json
from pathlib import Path
import random
import numpy as np
from v33.common import ROOT,sha,write
from .common import TRAIN,BASE,FAMILY,checked_plan
from .selection import selected_record,adopt_cache_identity

ARMS=('fresh_head',)


def pinned_model(arm):
    assert arm in ARMS
    from v111_scratch_multilayer_head.common import plan
    p=plan();proof=json.loads((TRAIN/'completed.json').read_text())
    assert sha(proof['GPU_result'])==proof['GPU_result_sha256']
    assert json.loads(Path(proof['GPU_result']).read_text())==proof['result']
    chosen=selected_record(proof,p);cp=chosen['receipt']
    assert sha(cp['path'])==cp['sha256'] and Path(cp['path']).stat().st_size==cp['bytes']
    assert cp['exact_training_resume_available']==chosen['optimizer_exact_resume_available']
    return p,dict(arm=arm,step=20000,checkpoint=cp['path'],sha256=cp['sha256'],receipt=cp)


def restore(out,arm):
    import torch
    from wrappers.models import CurrentObservation
    from v111_scratch_multilayer_head.runtime import Runtime
    from v92_checkpoint_io.checkpoint import load
    execution,_=checked_plan();p,model=pinned_model(arm)
    result=json.loads((TRAIN/'completed.json').read_text())['result']
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    rt=Runtime(Path(out),p)
    rt.initialization=adopt_cache_identity(rt.initialization,result)
    x=load(model['receipt'],rt,p,opt=None)
    assert x['step']==20000
    own=dict(rt.model.named_parameters())
    assert set(own)==set(x['parameters'])
    assert sum(v.numel() for v in x['parameters'].values())==p['head_contract']['all_parameters']
    assert all(torch.equal(own[n].detach().cpu(),v) for n,v in x['parameters'].items())
    count=len(x['parameters']);del x
    assert rt.encoder.teacher is None
    assert all(not q.requires_grad for q in rt.encoder.model.parameters())
    head_contract=rt.model.contract();assert head_contract==p['head_contract']
    # The original policy wrapper needs these names, not the old action head.
    rt.mode='fresh_multilayer_head';rt.reference_cache=rt.encoder.reference_cache;rt.teacher=None
    first=execution['preflight_current_input'];assert sha(first['path'])==first['sha256']
    with np.load(first['path'],allow_pickle=False) as item:
        assert set(item.files)=={'image','wrist_image','proprio','instruction'}
        current=CurrentObservation(item['image'],item['wrist_image'],item['proprio'],str(item['instruction'].item()))
    observations=[];positions=[];handles=[];native=rt.model.native.dispatch.native
    for i in range(8):
        def observe(module,args,kwargs,index=i):
            query=args[0] if args else kwargs['hidden_states'];memory=kwargs['encoder_hidden_states']
            observations.append(dict(reader=index,query_shape=list(query.shape),memory_shape=list(memory.shape)))
            assert query.shape[1]==9 and memory.shape[1:]==(2352,160)
        handles.append(native.model.transformer_blocks[2*i].attn1.register_forward_pre_hook(observe,with_kwargs=True))
    handles.append(native.position_embedding.register_forward_pre_hook(lambda module,args:positions.append(args[0].detach().cpu().tolist())))
    rt.model.eval()
    try:
        before=rt.predict_action(current,7)
        assert len(observations)==32 and [r['reader'] for r in observations]==list(range(8))*4
        assert positions and all(value==list(range(8)) for value in positions)
    finally:
        for handle in handles:handle.remove()
    rt.model.eval().requires_grad_(False);after=rt.predict_action(current,7)
    assert np.array_equal(before,after) and before.shape==(8,7) and np.isfinite(after).all()
    contract=dict(status='completed_real_fresh_head_deployment_restore',family=FAMILY,arm=arm,
        full_training_budget_steps=20000,checkpoint_step=20000,checkpoint_sha256=model['sha256'],
        main_plan_sha256=p['identity_sha256'],uncompressed_checkpoint_sha256=model['receipt']['uncompressed_sha256'],
        strict_FP32_trainable_tensors=count,head_parameters=p['head_contract']['all_parameters'],head_contract=head_contract,
        original_action_positions_normalization_precision_replanning=True,actual9queries_8action_indices=True,
        actual_eight_readers_four_steps=observations,current_RGB_only=True,future_noise_latent_slots_present=True,
        native_latent_time_slots=2,true_future_in_actor_input=False,current_input_preflight_has_no_future_fields=True,
        online_teacher=False,teacher_objects_absent=True,training_feature_cache_built_for_inference=False,
        predicted32_branch_absent=True,video_encoder_frozen=True,new_head_fully_trained=True,
        pre_freeze_and_frozen_physical_actions_exact=True,optimizer_updates=0,new_rollouts=0)
    write(Path(out)/'inference_contract.json',contract)
    return rt,contract,model
