"""Allocated-GPU, frozen-weight interface audit. No optimizer or env policy steps."""
import gc
import hashlib
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path
import numpy as np
import torch
from .prepare import ROOT,BASE,SHARED,ASSETS,sha,write
from v6.data import Windows
from v6.checkpoint import load
from v6.readout import tensor_digest
from v67_arps.runtime import Runtime
from v67_arps.common import allocation,sources,plan as training_plan
from v7.runtime import WarmRuntime
from wrappers.models import CurrentObservation


def rms(x):return float(x.detach().float().square().mean().sqrt())


def memory_metrics(x):
    x=x.detach().float()[0];centered=x-x.mean(0,keepdim=True)
    u=torch.linalg.svdvals(centered)
    prob=u.square()/u.square().sum().clamp_min(1e-20)
    norm=torch.nn.functional.normalize(x,dim=-1)
    cos=norm@norm.T
    return dict(shape=list(x.shape),rms=rms(x),centered_rms=rms(centered),
        centered_energy_fraction=float(centered.square().sum()/x.square().sum().clamp_min(1e-20)),
        mean_offdiagonal_cosine=float((cos.sum()-cos.diag().sum())/(len(x)*(len(x)-1))),
        effective_rank=float(torch.exp(-(prob*prob.clamp_min(1e-20).log()).sum())))


def state_input(runtime,item):
    return torch.from_numpy(item['state'])[None].cuda().to(runtime.model.action_model.native.dtype)


def physical(runtime,normalized):
    norm=normalized[0,:,:7].float().cpu().numpy();norm=np.clip(norm,-1,1);norm[:,6]=np.where(norm[:,6]<.5,0,1)
    lo,hi=np.array(runtime.adapter.stats['min']),np.array(runtime.adapter.stats['max'])
    return np.where(runtime.adapter.stats.get('mask',np.ones_like(lo,dtype=bool)),.5*(norm+1)*(hi-lo)+lo,norm)


def seeded_native(runtime,context,state,seed,memories=None):
    head=runtime.model.action_model
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed+1);torch.cuda.manual_seed_all(seed+1)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            if memories is None:return head.native.predict_action(context,state)
            return head.predict_action(memories,state)


def verify_loaded(runtime,payload):
    own=dict(runtime.model.named_parameters())
    assert all(torch.equal(own[n].detach().cpu(),v) for n,v in payload['parameters'].items())
    return dict(exact_loaded_tensors=len(payload['parameters']),all_finite=all(bool(torch.isfinite(v).all()) for v in payload['parameters'].values()),checkpoint_step=payload['step'])


def action_metrics(runtime,features,item,seed,warm=False,dense=False):
    state=state_input(runtime,item);head=runtime.model.action_model
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        if warm:
            memories=runtime.memories(features,item['current']);context=memories[0]
        elif dense:context=features[17];memories=None
        else:_,context=head.memory(features);memories=None
    if warm:
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        with torch.no_grad():loss=runtime.action_loss(memories,item)
    elif dense:
        actions=torch.from_numpy(item['actions'])[None].cuda().to(head.native.dtype)
        mask=torch.from_numpy(item['action_mask'])[None].cuda().float()
        repeats=int(runtime.adapter.config.trainer.repeated_diffusion_steps)
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            loss=head.native(context.repeat(repeats,1,1),actions.repeat(repeats,1,1),mask.repeat(repeats,1,1),state.repeat(repeats,1,1))
    else:
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        with torch.no_grad():loss,_=runtime.action_loss(features,item)
    actions=seeded_native(runtime,context,state,seed,memories)
    target=torch.from_numpy(item['actions'])[None].cuda().float();mask=torch.from_numpy(item['action_mask'])[None].cuda().float()
    mse=((actions.float()-target).square()*mask).sum()/mask.sum()
    _,clipped=physical(runtime,actions)
    clipped=torch.from_numpy(clipped).cuda()
    mask7=mask[0,:,:7];mse_clipped=((clipped-target[0,:,:7]).square()*mask7).sum()/mask7.sum()
    return dict(sample=item['key'],task_index=item['task_index'],FM_loss=float(loss),sampled_normalized_MSE=float(mse),
        sampled_clipped_normalized_MSE=float(mse_clipped),sampled_RMS=rms(actions[:,:,:7]),
        sampled_abs_gt1_fraction=float((actions[:,:,:7].abs()>1).float().mean()),memory=memory_metrics(context))


def parity(runtime,item):
    head=runtime.model.action_model;runtime.model.eval()
    features,_=runtime.action_conditioning_pass(item['current'],7)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        states,context=head.memory(features)
        head.train();s2,c2=head.memory(features);head.eval()
    result=dict(train_eval_state_max_abs=float((states-s2).abs().max()),train_eval_context_max_abs=float((context-c2).abs().max()))
    expected=seeded_native(runtime,context,state_input(runtime,item),7)
    # Both wrapper inference and deployed physical method must use exactly this context.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(8);torch.cuda.manual_seed_all(8)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):actual=head.predict_action(features,state_input(runtime,item))
    result['wrapper_vs_explicit_native_sample_max_abs']=float((actual-expected).abs().max())
    production=runtime.predict_action(item['current'],7)
    result['production_vs_explicit_context_physical_exact']=bool(np.array_equal(production,physical(runtime,expected)[0]))
    heads=runtime.model.state_heads;del runtime.model.state_heads
    before={n:p.requires_grad for n,p in runtime.model.named_parameters()}
    try:
        runtime.model.requires_grad_(False)
        deployed=runtime.predict_action(item['current'],7)
        result['heads_removed_all_frozen_vs_training_physical_exact']=bool(np.array_equal(production,deployed))
    finally:
        for n,p in runtime.model.named_parameters():p.requires_grad_(before[n])
        runtime.model.state_heads=heads
    assert result['train_eval_context_max_abs']==0 and result['wrapper_vs_explicit_native_sample_max_abs']==0
    assert result['production_vs_explicit_context_physical_exact'] and result['heads_removed_all_frozen_vs_training_physical_exact']
    return result


def attention_audit(runtime,features,item):
    head=runtime.model.action_model;attn=head.native.model.transformer_blocks[0].attn1
    captured={k:[] for k in ['q','k','v']};handles=[]
    for k in captured:
        def capture(module,args,out,key=k):captured[key].append(out.detach().float())
        handles.append(getattr(attn,'to_'+k).register_forward_hook(capture))
    try:
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):_,context=head.memory(features)
        seeded_native(runtime,context,state_input(runtime,item),7)
    finally:
        for h in handles:h.remove()
    rows=[]
    for q,k,v in zip(captured['q'],captured['k'],captured['v']):
        b,n,d=q.shape;heads=attn.heads;w=d//heads
        logits=q.reshape(b,n,heads,w).transpose(1,2)@k.reshape(b,-1,heads,w).transpose(1,2).transpose(-1,-2)/(w**.5)
        prob=logits.softmax(-1);entropy=-(prob*prob.clamp_min(1e-20).log()).sum(-1)
        rows.append(dict(query_RMS=rms(q),key_RMS=rms(k),value_RMS=rms(v),logit_std=float(logits.std()),
            entropy=float(entropy.mean()),normalized_entropy=float(entropy.mean()/np.log(k.shape[1])),mean_max_probability=float(prob.max(-1).values.mean())))
    assert len(rows)==4
    return rows


def replay_starts(runtime,label,cases):
    report=[]
    capture=BASE/'capture_completed.json'
    if not capture.exists() or json.loads(capture.read_text())['status']!='completed':return dict(status='unavailable_capture_failed',cases=[])
    oldroot=SHARED/'assets/cosmos_visual_alignment/v34_action_sensitive_alignment/rollouts/baseline/clean'
    newroot=SHARED/'assets/cosmos_visual_alignment/v67_arps/rollouts'
    for case in cases:
        cid=case['case_id'];d=np.load(ASSETS/'initial_observations'/f'{cid}.npz',allow_pickle=False)
        current=CurrentObservation(d['image'],d['wrist_image'],d['proprio'],str(d['instruction']))
        actions=runtime.predict_action(current,7)
        folder=oldroot/cid if label=='warm_baseline' else newroot/label/'clean'/cid
        trace=json.loads((folder/'action_trace.jsonl').read_text().splitlines()[0])
        digest=hashlib.sha256(actions.tobytes()).hexdigest()
        old_actions=np.load(folder/'actions.npy',allow_pickle=False)[:8]
        physical_actions=actions.copy();physical_actions[:,6]=np.where(physical_actions[:,6]<.5,1,-1)
        report.append(dict(case_id=cid,first_chunk_hash_exact=digest==trace['action_sha256'],
            executed_first8_actions_max_abs=float(np.max(np.abs(physical_actions-old_actions))),
            replay_sha256=digest,original_sha256=trace['action_sha256']))
    return dict(status='completed',cases=report,all_first_chunks_exact=all(r['first_chunk_hash_exact'] for r in report))


def main():
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=json.loads((BASE/'diagnostic_plan.json').read_text())
    for path,expected in p['sources'].items():assert sha(ROOT/path)==expected,path
    sources(training_plan())
    print('READ_ONLY_AUDIT no optimizer/no updates; real fullC0',flush=True)
    results={};data=Windows('validation');first=data.get(p['validation_indices'][0])
    # Reconstruct C0 once before loading none; compare native dense and random32 directly.
    for label in ['none','current','future','warm_baseline']:
        out=BASE/'GPU'/label;out.mkdir(parents=True,exist_ok=True)
        runtime=WarmRuntime(out,'warm_baseline',0,inference=True) if label=='warm_baseline' else Runtime(out,label,inference=True)
        runtime.model.eval()
        if label=='none':
            # v67's observer rejects any non32 context by design. Remove only
            # these read-only logging hooks for the explicit native784 reference.
            for handle in runtime._observers:handle.remove()
            runtime._observers=[]
            zero=[]
            for index in p['validation_indices']:
                item=data.get(index);features,_=runtime.action_conditioning_pass(item['current'],900+index)
                with torch.no_grad():
                    zero.append(dict(index=index,dense=action_metrics(runtime,features,item,900+index,dense=True),compact=action_metrics(runtime,features,item,900+index)))
            write(BASE/'C0_dense_vs_random32.json',dict(status='completed',rows=zero,new_updates=0))
        info=p['models'][label];assert sha(info['checkpoint'])==info['sha256']
        payload=load(info['checkpoint'],runtime);restored=verify_loaded(runtime,payload);del payload
        fingerprint=tensor_digest(runtime.model.action_model)
        rows=[]
        for index in p['validation_indices']:
            item=data.get(index);features,_=runtime.action_conditioning_pass(item['current'],900+index)
            row=action_metrics(runtime,features,item,900+index,warm=label=='warm_baseline');row['index']=index;rows.append(row)
            print(label,index,row['FM_loss'],row['sampled_normalized_MSE'],flush=True)
        result=dict(status='completed',strict_restore=restored,checkpoint_sha256=info['sha256'],validation=rows,
            mean_FM_loss=sum(r['FM_loss'] for r in rows)/len(rows),mean_sampled_MSE=sum(r['sampled_normalized_MSE'] for r in rows)/len(rows))
        if label!='warm_baseline':
            result['parity']=parity(runtime,first)
            features,_=runtime.action_conditioning_pass(first['current'],7)
            result['first_cross_attention_4steps']=attention_audit(runtime,features,first)
        result['existing_initial_action_replay']=replay_starts(runtime,label,p['initial_capture_cases'])
        result['all_action_weights_unchanged']=tensor_digest(runtime.model.action_model)==fingerprint
        assert result['all_action_weights_unchanged']
        write(out/'completed.json',result);results[label]=result
        write(BASE/'GPU_progress.json',dict(status='running',completed_models=list(results),new_updates=0,new_rollouts=0))
        print('AUDIT_COMPLETED_MODEL',label,result['mean_FM_loss'],result['mean_sampled_MSE'],flush=True)
        del runtime,features,rows,result;gc.collect();torch.cuda.empty_cache()
    write(BASE/'GPU_completed.json',dict(status='completed',job_id=os.environ['SLURM_JOB_ID'],models=results,new_updates=0,new_rollouts=0))


if __name__=='__main__':
    try:main()
    except Exception:
        write(BASE/'GPU_failed.json',dict(status='failed',traceback=traceback.format_exc(),new_updates=0,new_rollouts=0))
        raise
