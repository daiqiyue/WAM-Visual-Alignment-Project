"""Strict restore of the same checkpoint; only visual-memory routing changes."""
import types
import numpy as np
import torch
from v6.checkpoint import load
from v67_arps.runtime import Runtime
from .common import write


def native_memory(self,features):
    assert features[17].shape[1:]==(784,2048)
    return None,features[17].to(self.native.dtype)


def restore(out,model):
    runtime=Runtime(out,'none',inference=True)
    payload=load(model['checkpoint'],runtime)
    assert payload['step']==model['step']==20000
    own=dict(runtime.model.named_parameters())
    assert len(payload['parameters'])==391
    assert all(torch.equal(own[n].detach().cpu(),v) for n,v in payload['parameters'].items())
    del payload
    assert runtime.teacher is None
    del runtime.model.state_heads
    for handle in runtime._observers:handle.remove()
    runtime._observers=[]
    head=runtime.model.action_model
    head.memory=types.MethodType(native_memory,head)
    for index in range(8):
        def observe(module,args,kwargs,i=index):
            assert kwargs['encoder_hidden_states'].shape[1:]==(784,2048)
            head.routing_trace.append(i)
        runtime._observers.append(head.native.model.transformer_blocks[2*index].register_forward_pre_hook(observe,with_kwargs=True))
    runtime.mode='v69_native_memory_diagnostic'
    runtime.model.eval().requires_grad_(False)
    contract=dict(checkpoint_step=20000,strict_restored_tensors=391,checkpoint_sha256=model['sha256'],
        diagnostic_change='nativeH17 all784 directly replaces learned32 memory; same action/video weights',
        no_training=True,teacher_absent=True,supervision_heads_removed=True,
        original_predictor_weights_preserved_but_not_read=True,
        future_slots='native future noise latent retained, never real future input',
        native_action_positions_precision_normalization_sampler_and_replan_preserved=True)
    write(out/'inference_contract.json',contract)
    return runtime,contract


@torch.no_grad()
def qualification(runtime,current):
    features,_=runtime.action_conditioning_pass(current,7)
    state=np.stack([np.sin(current.proprio),np.cos(current.proprio)],axis=-1).reshape(1,1,-1)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(8);torch.cuda.manual_seed_all(8)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            raw=runtime.model.action_model.native.predict_action(features[17],torch.from_numpy(state).cuda().to(runtime.model.action_model.native.dtype))
    norm=raw[0,:,:7].float().cpu().numpy();norm=np.clip(norm,-1,1);norm[:,6]=np.where(norm[:,6]<.5,0,1)
    lo,hi=np.asarray(runtime.adapter.stats['min']),np.asarray(runtime.adapter.stats['max'])
    expected=np.where(runtime.adapter.stats.get('mask',np.ones_like(lo,dtype=bool)),.5*(norm+1)*(hi-lo)+lo,norm)
    actual=runtime.predict_action(current,7)
    assert np.array_equal(actual,expected)
    assert runtime.model.action_model.routing_trace==list(range(8))*4
    assert not any(p.requires_grad for p in runtime.model.parameters())
    return dict(passed=True,explicit_native_vs_deployed_physical_actions_exact=True,native784_routes_foursteps=True,all_parameters_frozen=True)
