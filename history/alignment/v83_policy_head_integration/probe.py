"""Real complete-policy integration. Backward only; no optimizer steps/rollouts."""
import gc
import io
import json
import os
import random
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from v33.common import ROOT,SHARED,write,now,sha,digest,allocation
from v6.data import Windows
from v6.checkpoint import rng,restore_rng
from v6.readout import tensor_digest
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v67_arps.runtime import Runtime as StateRuntime
from v72_native_anchor.core import Runtime as NativeRuntime
from .integration import upgrade,optimizer
from .checkpoint import payload,restore

BASE=ROOT/'alignment/v83_policy_head_integration'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v83_policy_head_integration'


def gradient_group(parameters):
    values=[p for p in parameters if p.requires_grad]
    active=[p for p in values if p.grad is not None]
    assert active
    assert all(p.dtype==p.grad.dtype==torch.float32 and torch.isfinite(p.grad).all() for p in active)
    nonzero=sum(bool(torch.count_nonzero(p.grad)) for p in active)
    norm=float(torch.stack([p.grad.float().square().sum() for p in active]).sum().sqrt())
    assert norm>0 and np.isfinite(norm)
    return dict(trainable_parameters=sum(p.numel() for p in values),
                tensors_with_gradient=len(active),nonzero_gradient_tensors=nonzero,gradient_L2=norm,
                gradient_dtype='torch.float32',all_finite=True)


def check(interface,initialization,train,val,p,out):
    target=out/(interface+'_'+initialization);target.mkdir()
    constructor=StateRuntime if interface=='learned32' else NativeRuntime
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    rt=constructor(BASE/('runtime_'+os.environ['SLURM_JOB_ID'])/target.name,'none',seed=0,inference=True)
    rt.model.eval()
    # The untouched baseline is measured before replacing its action head.
    reference=[]
    for i in p['validation_indices']:
        item=val.get(i)
        assert item['key']==p['validation_sample_keys'][str(i)]
        reference.append(rt.predict_action(item['current'],900+i))
    old_video=fingerprint(rt.e.transformer)
    before_rng=rng()
    contract=upgrade(rt,initialization=initialization,head_seed=p['head_seed'],output=target)
    assert same_values(before_rng,rng()) and old_video==fingerprint(rt.e.transformer)
    initial=fingerprint(rt.model)
    anchor=tensor_digest(rt.model.anchor_readout) if hasattr(rt.model,'anchor_readout') else None
    rows=[]
    for i,ref in zip(p['validation_indices'],reference):
        item=val.get(i);physical=rt.predict_action(item['current'],900+i)
        assert np.isfinite(physical).all() and physical.shape==(8,7)
        identical=np.array_equal(ref,physical)
        if initialization=='reference':assert identical
        rows.append(dict(index=i,sample=item['key'],physical_shape=list(physical.shape),
                         physical_actions=physical.tolist(),pre_upgrade_actions=ref.tolist(),
                         exact_reference_actions=identical,
                         max_abs_reference_difference=float(np.max(np.abs(ref-physical))),
                         routing_trace=list(rt.model.action_model.routing_trace)))
        if interface=='native784_residual8':assert rt.model.action_model.routing_trace==list(range(8))*4
    opt=optimizer(rt)
    # Trap accidental reuse of a training/update helper in this zero-update audit.
    def forbidden_step(*args,**kwargs):raise AssertionError('Optimizer step forbidden in v83')
    opt.step=forbidden_step
    item=train.get(p['train_index']);assert item['key']==p['train_sample_key']
    rt.train_mode();opt.zero_grad(set_to_none=True)
    features,mapping=rt.action_conditioning_pass(item['current'],100000)
    assert not mapping['GT_future_in_condition']
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(500000);torch.cuda.manual_seed_all(500000)
        if interface=='learned32':
            loss,states=rt.action_loss(features,item)
        else:
            memories=rt.memories(features,item['current']);loss=rt.action_loss(memories,item)
    assert torch.isfinite(loss);loss.backward()
    head=rt.model.action_model
    action_gradient=gradient_group(head.native.parameters())
    video_action_gradient=gradient_group(rt.e.transformer.parameters())
    if interface=='learned32':
        readout_gradient=gradient_group(list(head.predictor.parameters())+list(head.memory_projection.parameters()))
    else:
        readout_gradient=gradient_group(head.bridge.parameters())
    del features
    if interface=='learned32':del states
    else:del memories
    opt.zero_grad(set_to_none=True)
    assert bool(item['future_valid'].all())
    video_loss=rt.video_training_pass(item['current'],item['future_rgb'],110000)
    assert torch.isfinite(video_loss);video_loss.backward()
    video_loss_gradient=gradient_group(rt.e.transformer.parameters())
    opt.zero_grad(set_to_none=True)
    assert initial==fingerprint(rt.model) and not opt.state
    if anchor is not None:assert anchor==tensor_digest(rt.model.anchor_readout)
    rt.model.eval()
    before=rt.predict_action(val.get(p['validation_indices'][0])['current'],900+p['validation_indices'][0])
    state=payload(rt,opt,step=0,coverage={'optimizer_updates':0,'training_samples_backprop_only':[item['key']]})
    stream=io.BytesIO();torch.save(state,stream);serialized_bytes=stream.tell();del state
    stream.seek(0);state=torch.load(stream,map_location='cpu',weights_only=False)
    # Deliberate transient corruption of three live, newly built trainable groups
    # proves restore copies their values; it is not an optimizer/training update.
    changed=[]
    groups={'head':list(head.native.parameters()),'video':list(rt.e.transformer.parameters()),
            'reader':list(head.predictor.parameters()) if interface=='learned32' else list(head.bridge.parameters())}
    with torch.no_grad():
        for name,parameters in groups.items():
            param=next(p for p in parameters if p.requires_grad)
            param.reshape(-1)[0].add_(.125);changed.append(name)
    assert initial!=fingerprint(rt.model)
    step,coverage=restore(state,rt,opt)
    assert step==0 and initial==fingerprint(rt.model) and same_values(rng(),state['rng']) and not opt.state
    after=rt.predict_action(val.get(p['validation_indices'][0])['current'],900+p['validation_indices'][0])
    assert np.array_equal(before,after)
    # Strict identity guard is checked on the actual policy without copying a GB
    # for each negative case. Rejections must happen before any parameter copy.
    rejects=[]
    for kind in ['interface','optimizer_order','dtype']:
        bad=dict(state)
        if kind=='interface':
            bad['initialization']=dict(state['initialization'],version='incorrect_policy_contract')
        elif kind=='optimizer_order':
            bad['optimizer_parameter_names']=[list(reversed(g)) for g in state['optimizer_parameter_names']]
        else:
            bad['parameters']=dict(state['parameters']);name=next(iter(bad['parameters']))
            bad['parameters'][name]=bad['parameters'][name].double()
        try:restore(bad,rt,opt)
        except ValueError:rejects.append(kind)
        else:raise AssertionError('Failed negative restore: '+kind)
        assert initial==fingerprint(rt.model)
        del bad
    result=dict(status='completed',interface=interface,head_initialization=initialization,
                contract=contract,pre_upgrade_video_trainables_sha256=old_video,
                initial_all_trainables_sha256=initial,validation_rows=rows,
                action_loss_backward_only=float(loss.detach()),video_loss_backward_only=float(video_loss.detach()),
                gradients={'action_to_full_head':action_gradient,'action_to_video_LoRA':video_action_gradient,
                           'action_to_reader':readout_gradient,'video_loss_to_video_LoRA':video_loss_gradient},
                no_GT_future_in_action_condition=True,frozen_readout_unchanged=anchor is not None,
                policy_trainables_restored_after_test_corruption=changed,
                zero_step_whole_policy_serialized_bytes=serialized_bytes,
                whole_policy_restore_actions_exact=True,strict_checkpoint_rejections=rejects,
                optimizer_state_restored='empty_step0_only',optimizer_updates=0,new_rollouts=0,
                new_trained_policy_created=False,nonzero_optimizer_resume_tested=False,
                unchanged_after_backward_and_final_restore=True)
    write(target/'completed.json',result)
    del stream,state,opt,rt,head,loss,video_loss
    gc.collect();torch.cuda.empty_cache()
    print('Completed full-policy integration',interface,initialization,flush=True)
    return result


def main():
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=json.loads((BASE/'plan.json').read_text())
    assert digest({k:v for k,v in p.items() if k!='identity_sha256'})==p['identity_sha256']
    for name,expected in p['sources'].items():assert sha(ROOT/name)==expected,name
    assert json.loads((BASE/'CPU_completed.json').read_text())['status']=='completed_CPU_fixture'
    from v34 import safe_storage
    safe_storage.BASE=BASE;capacity=safe_storage.storage_check(5_000_000)
    out=ASSETS/('GPU_'+os.environ['SLURM_JOB_ID']);assert not out.exists();out.mkdir(parents=True)
    train,val=Windows('train'),Windows('validation');results=[]
    assert not {e['episode_index'] for e in train.episodes}&{e['episode_index'] for e in val.episodes}
    for interface in p['interfaces']:
        for initialization in p['initializations']:
            results.append(check(interface,initialization,train,val,p,out))
    write(out/'completed.json',dict(status='completed',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],
          GPU_name=torch.cuda.get_device_name(),plan_sha256=p['identity_sha256'],conditions=results,
          optimizer_updates=0,new_rollouts=0,capacity=capacity,peak_allocated_bytes=torch.cuda.max_memory_allocated()))
    write(BASE/'GPU_completed.json',dict(status='completed',results=str(out),source_sha256=sha(out/'completed.json'),
                                       GPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=p['identity_sha256']))

if __name__=='__main__':
    try:main()
    except Exception:
        write(BASE/'failed.json',dict(status='failed',GPU_job=os.environ.get('SLURM_JOB_ID'),utc=now(),
              traceback=traceback.format_exc(),optimizer_updates=0,new_rollouts=0));raise
