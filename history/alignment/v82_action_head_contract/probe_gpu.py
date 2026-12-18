"""Actual native C0/trained-weight contracts, with zero optimizer updates."""
import gc
import io
import json
import os
from pathlib import Path
import traceback

import numpy as np
import torch

from v33.common import ROOT, SHARED, now, write, sha, digest
from v67_arps.common import allocation, sources, plan as old_training_plan
from v67_arps.runtime import Runtime
from v67_arps.utils import fingerprint
from v6.checkpoint import load, rng
from v34.verify_training import same_values
from v6.data import Windows
from v6.readout import LAYERS
from v7.readout import ResidualBridge
from v68_interface_audit.probe import physical, state_input
from v81_video_mode_audit.probe import difference, tensor_hash
from .head import build_native_head, ProtocolStateActionExpert, ProtocolMultiLayerHead

BASE = ROOT/'alignment/v82_action_head_contract'
ASSETS = SHARED/'assets/cosmos_visual_alignment/v82_action_head_contract'


def sample(head, context, state, seed):
    trace = []
    handles = []
    actual = head.dispatch.native if hasattr(head, 'dispatch') else head

    def action_input(module, args):
        trajectory, timestep = args
        trace.append(dict(kind='action_encoder', shape=list(trajectory.shape), dtype=str(trajectory.dtype),
                          trajectory_sha256=tensor_hash(trajectory), time_dtype=str(timestep.dtype),
                          timestep=timestep.detach().cpu().tolist()))

    def position_input(module, args):
        trace.append(dict(kind='position', dtype=str(args[0].dtype), ids=args[0].detach().cpu().tolist()))

    handles.append(actual.action_encoder.register_forward_pre_hook(action_input))
    handles.append(actual.position_embedding.register_forward_pre_hook(position_input))
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed+1)
            torch.cuda.manual_seed_all(seed+1)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                result = head.predict_action(context, state)
        expected=(context.shape[0],int(actual.config.action_horizon),int(actual.config.action_dim))
        assert tuple(result.shape)==expected and result.dtype==torch.bfloat16 and torch.isfinite(result).all(), dict(
            actual_shape=list(result.shape),expected_shape=list(expected),actual_dtype=str(result.dtype),
            all_finite=bool(torch.isfinite(result).all()))
        assert len([r for r in trace if r['kind']=='action_encoder']) == 4
        assert all(r['ids']==list(range(8)) for r in trace if r['kind']=='position')
        return result.detach(), trace
    finally:
        for handle in handles:
            handle.remove()


def environment_actions(runtime, normalized):
    # Original physical() returns one array, not a (physical, normalized) pair.
    value = physical(runtime, normalized)
    assert isinstance(value,np.ndarray) and value.shape == (8,7) and np.isfinite(value).all()
    value = value.copy()
    value[:,6] = np.where(value[:,6]<.5,1,-1)
    return torch.from_numpy(value)


def full_loss(head, context, item, seed, grad):
    actions = torch.from_numpy(item['actions'])[None].cuda().to(torch.bfloat16)
    state = torch.from_numpy(item['state'])[None].cuda().to(torch.bfloat16)
    mask = torch.from_numpy(item['action_mask'])[None].cuda().float()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with torch.set_grad_enabled(grad), torch.autocast('cuda',dtype=torch.bfloat16):
            loss = head(context.repeat(4,1,1),actions.repeat(4,1,1),mask.repeat(4,1,1),state.repeat(4,1,1))
    assert torch.isfinite(loss)
    return loss


def check_stage(runtime, validation, training, p, stage, out):
    native = runtime.model.action_model.native
    original = fingerprint(runtime.model)
    before_rng = rng()
    full, contract = build_native_head(native, initialization='reference', scope='full')
    full.eval()
    assert same_values(before_rng,rng())
    assert contract['trainable_parameters'] == 163548680
    protocol = ProtocolStateActionExpert(runtime.model.action_model, full).eval()
    rows, first_features, first_item = [], None, None
    layers = tuple(sorted(set(LAYERS)|{17}))
    for index in p['validation_indices']:
        item = validation.get(index)
        assert item['key'] == p['validation_sample_keys'][str(index)]
        features, mapping = runtime.action_conditioning_pass(item['current'],900+index,layers=layers)
        assert not mapping['GT_future_in_condition']
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            old_states, old_context = runtime.model.action_model.memory(features)
            new_states, new_context = protocol.memory(features)
        assert torch.equal(old_states,new_states) and torch.equal(old_context,new_context)
        assert new_context.dtype == full.dtype == torch.bfloat16
        state = state_input(runtime,item)
        for route, context in [('learned32',new_context),('native_dense784',features[17])]:
            a, trace_a = sample(native,context,state,900+index)
            b, trace_b = sample(full,context,state,900+index)
            norm = difference(a,b)
            physical_difference = difference(environment_actions(runtime,a),environment_actions(runtime,b))
            assert norm['bitwise_exact'] and physical_difference['bitwise_exact']
            assert trace_a == trace_b
            rows.append(dict(stage=stage,index=index,sample=item['key'],route=route,
                             normalized=norm,environment=physical_difference,
                             exact_encoder_noise_clock_and_positions=True,sampler_trace=trace_a,
                             native_compute_dtype=str(full.dtype),optimizer_master_dtype=str(next(full.parameters()).dtype),
                             action_dim=int(native.config.action_dim),action_horizon=int(native.config.action_horizon)))
        if first_features is None:
            first_features={k:v.detach() for k,v in features.items()}
            first_item=item
        write(out/'progress.json',dict(status='running',stage=stage,rows=rows,optimizer_updates=0,new_rollouts=0))

    # Clean training example; inspect actual full-head gradients, never step.
    item=training.get(0)
    train_features,_=runtime.action_conditioning_pass(item['current'],100000,layers=layers)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        _,context=protocol.memory(train_features)
    loss_a=full_loss(native,context,item,600000,False)
    loss_b=full_loss(full,context,item,600000,False)
    assert torch.equal(loss_a,loss_b)
    before=fingerprint(full)
    full.train()
    loss=full_loss(full,context,item,600000,True)
    loss.backward()
    gradients={};inactive=[]
    for name,parameter in full.named_parameters():
        if parameter.grad is None:
            inactive.append(name)
        else:
            assert parameter.dtype==parameter.grad.dtype==torch.float32
            assert torch.isfinite(parameter.grad).all()
            gradients[name]=float(parameter.grad.float().norm())
    required=['action_encoder.layer1.weight','state_encoder.layer1.weight','action_decoder.layer2.weight','position_embedding.weight']
    for suffix in required:
        found=[v for k,v in gradients.items() if k.endswith(suffix)]
        assert len(found)==1 and found[0]>0,(suffix,found)
    base=[v for k,v in gradients.items() if '.transformer_blocks.' in k and 'lora_' not in k]
    assert base and any(v>0 for v in base)
    assert before==fingerprint(full)
    full.zero_grad(set_to_none=True)
    full.eval()
    assert all(param.grad is None for param in runtime.model.parameters())

    # Full action state_dict roundtrip only; optimizer/full-policy restore is not
    # claimed without a real authorized training update.
    serialized=io.BytesIO()
    torch.save({k:v.detach().cpu() for k,v in full.state_dict().items()},serialized)
    serialized.seek(0)
    restored,_=build_native_head(native,initialization='reference',scope='full')
    restored.load_state_dict(torch.load(serialized,map_location='cpu',weights_only=True),strict=True)
    restored.eval()
    assert fingerprint(full)==fingerprint(restored)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        _,context=protocol.memory(first_features)
    a,_=sample(full,context,state_input(runtime,first_item),911)
    b,_=sample(restored,context,state_input(runtime,first_item),911)
    assert torch.equal(a,b)
    del serialized,restored

    # Existing native eight-depth route, including zero-residual C0 identity.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(82000)
        bridge=ResidualBridge().cuda()
    routed=ProtocolMultiLayerHead(full,bridge).eval()
    memories=bridge(first_features)
    assert all(torch.equal(m,first_features[17]) for m in memories)
    a,_=sample(native,first_features[17],state_input(runtime,first_item),912)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(913);torch.cuda.manual_seed_all(913)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            b=routed.predict_action(memories,state_input(runtime,first_item))
    assert torch.equal(a,b) and routed.routing_trace==list(range(8))*4
    distinct=[first_features[k].to(torch.bfloat16) for k in LAYERS]
    seen=[];observers=[]
    for i in range(8):
        def inspect(module,args,kwargs,index=i):
            assert torch.equal(kwargs['encoder_hidden_states'],distinct[index])
            seen.append(index)
        observers.append(full.model.transformer_blocks[2*i].register_forward_pre_hook(inspect,with_kwargs=True))
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(914);torch.cuda.manual_seed_all(914)
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                values=routed.predict_action(distinct,state_input(runtime,first_item))
        assert torch.isfinite(values).all() and seen==routed.routing_trace==list(range(8))*4
    finally:
        for handle in observers+routed._handles:
            handle.remove()
    fresh_contract=None
    if stage=='C0':
        before_rng=rng()
        fresh,fresh_contract=build_native_head(native,initialization='random',scope='full',seed=82200)
        assert same_values(before_rng,rng())
        fresh.eval()
        a,_=sample(fresh,context,state_input(runtime,first_item),915)
        assert torch.isfinite(a).all() and fresh_contract['trainable_parameters']==163548680
        del fresh
    assert original==fingerprint(runtime.model)
    result=dict(stage=stage,reference_weights_unchanged=True,full_contract=contract,rows=rows,
                full_training_gradient_check=dict(clean_training_sample=item['key'],no_grad_reference_loss=float(loss_a),
                    no_grad_full_loss=float(loss_b),grad_enabled_full_loss=float(loss.detach()),
                    active_parameters=len(gradients),inactive_parameter_names=inactive,
                    nonzero_gradient_parameters=sum(v>0 for v in gradients.values()),
                    original_base_gradients_present=True,required_modules_nonzero=True,
                    all_gradients_FP32_finite=True,parameters_unchanged=True),
                zero_update_action_state_dict_restore_exact=True,optimizer_restore_tested=False,
                zero_residual_eight_route_native_identity=True,distinct_eight_route_4step_inputs_exact=True,
                fresh_full_smoke_contract=fresh_contract,optimizer_updates=0,new_rollouts=0)
    write(out/f'{stage}_completed.json',result)
    return result


def main():
    allocation();torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=json.loads((BASE/'GPU_plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for filename,wanted in p['sources'].items():assert sha(ROOT/filename)==wanted,filename
    assert json.loads((BASE/'CPU_fixture_completed.json').read_text())['status']=='completed_CPU_fixture_contracts'
    assert json.loads((BASE/'CPU_architecture_completed.json').read_text())['status']=='completed_CPU_native_architecture_construction'
    sources(old_training_plan())
    from v34 import safe_storage
    safe_storage.BASE=BASE;capacity=safe_storage.storage_check(5_000_000)
    out=ASSETS/('GPU_'+os.environ['SLURM_JOB_ID']);assert not out.exists();out.mkdir(parents=True)
    runtime=Runtime(BASE/('runtime_'+os.environ['SLURM_JOB_ID']),'none',inference=True)
    runtime.model.eval()
    for handle in runtime._observers:handle.remove()
    runtime._observers=[]
    validation,training=Windows('validation'),Windows('train');results=[]
    for stage in ['C0','none20000']:
        if stage=='none20000':
            assert sha(p['model']['checkpoint'])==p['model']['sha256']
            payload=load(p['model']['checkpoint'],runtime);assert payload['step']==20000;del payload
        results.append(check_stage(runtime,validation,training,p,stage,out))
        print('Completed real native head contract',stage,flush=True)
        gc.collect();torch.cuda.empty_cache()
    write(out/'completed.json',dict(status='completed',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],
        GPU_name=torch.cuda.get_device_name(),plan_sha256=p['identity_sha256'],stages=results,capacity=capacity,
        actual_head_backward_checks=2,optimizer_constructed=False,optimizer_updates=0,new_rollouts=0,
        trained_policy_created=False,peak_allocated_bytes=torch.cuda.max_memory_allocated()))
    write(BASE/'GPU_completed.json',dict(status='completed',results=str(out),GPU_job=os.environ['SLURM_JOB_ID'],
        source_sha256=sha(out/'completed.json'),plan_sha256=p['identity_sha256']))


if __name__=='__main__':
    try:main()
    except Exception:
        write(BASE/'GPU_failed.json',dict(status='failed',GPU_job=os.environ.get('SLURM_JOB_ID'),
            traceback=traceback.format_exc(),optimizer_updates=0,new_rollouts=0));raise
