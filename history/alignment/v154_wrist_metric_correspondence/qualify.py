"""Matched native policy updates with and without clean 3D wrist-track alignment."""

import io
import json
import os
from statistics import mean, median

import numpy as np
import torch
from torch.nn import functional as F

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v84_head_fit.checkpoint import load as restore_memory, payload
from v92_checkpoint_io.checkpoint import load
from v98_native_relation_qualification.qualify import state
from v98_native_relation_qualification.runtime import optimizer
from v100_native_relation_evaluation.inference import pinned_model
from v107_action_key_main.common import assert_training_allowed
from v124_future_noise_medoid.consensus import normalized_actions
from v124_future_noise_medoid.screen import checked as native_plan, restore
from v129_motion_correspondence.qualify import actor, extra_memory

from .prepare import BASE, GRID, PLAN, START, UPDATES, read


ARMS=('native_matched', 'metric_wrist')


def wrist(hidden):
    batch, tokens, channels=hidden.shape
    assert batch==1 and tokens==784
    values=hidden.float().reshape(2,14,28,channels)[0,:,14:].reshape(GRID**2,channels)
    return F.normalize(values,dim=-1,eps=1e-6)


def predicted_scores(anchor, historical, geometry):
    device=anchor.device
    query=torch.tensor([r['current'] for r in geometry],device=device)
    target=torch.tensor([r['prior'] for r in geometry],device=device)
    assert bool((target!=query).all())
    return wrist(anchor)[query]@wrist(historical.detach()).T,query,target


def metric_term(anchor, historical, geometry):
    similarity,_,target=predicted_scores(anchor,historical,geometry)
    all_indices=torch.arange(GRID**2,device=anchor.device)
    drows=(all_indices[None]//GRID-target[:,None]//GRID).square()
    dcols=(all_indices[None]%GRID-target[:,None]%GRID).square()
    close=(drows+dcols<4)&(all_indices[None]!=target[:,None])
    logits=(similarity/.12).masked_fill(close,-torch.inf)
    emphasis=anchor.new_tensor([2. if r['near_projected_close'] else 1. for r in geometry],dtype=torch.float32)
    terms=F.cross_entropy(logits,target,reduction='none')
    return (terms*emphasis).sum()/emphasis.sum()


def checks():
    rng=torch.Generator().manual_seed(154)
    a,b=[torch.randn(1,784,8,generator=rng,requires_grad=True) for _ in range(2)]
    ground=[dict(current=4,prior=7,near_projected_close=False),dict(current=100,prior=70,near_projected_close=True)]
    y=metric_term(a,b,ground)
    y.backward()
    assert torch.isfinite(y) and b.grad is None
    slots(a.grad)
    return dict(nontrivial_correspondences=True, history_detached=True,current_wrist_only_direct_gradient=True)


def slots(grad):
    block=grad.reshape(2,14,28,-1)
    assert bool(block[0,:,14:].any()) and not bool(block[1].any()) and not bool(block[0,:,:14].any())


def specification(row, slot):
    return dict(episode_index=row['episode'],frame=row[slot],task_index=row['task'],split=row['split'])


def history(rt, windows, track, index):
    memory,z=extra_memory(rt,windows.at(specification(track,'prior'))['current'],100000+index)
    assert not memory.requires_grad
    return memory, z


def calibration(rt, records):
    train=Windows('train')
    rt.train_mode()
    scales=[]
    for j,track in enumerate(records):
        prior,_=history(rt,train,track,900000+j)
        obs=train.at(specification(track,'current'))
        action,hidden=actor(rt,obs,900000+j)
        objective=metric_term(hidden,prior,track['pairs'])
        g_action,=torch.autograd.grad(action,hidden,retain_graph=True)
        g_metric,=torch.autograd.grad(objective,hidden)
        slots(g_metric)
        scales.append(dict(episode=track['episode'],action=float(g_action.float().norm()),metric=float(g_metric.float().norm())))
    assert all(min(r['action'],r['metric'])>0 for r in scales)
    return .15*median(r['action']/r['metric'] for r in scales),scales


def update(rt, train, opt, row, weight, inspect):
    rt.train_mode()
    index,track=row['index'],row['track']
    item=train.at(row['window'])
    assert item['split']=='train'
    opt.zero_grad(set_to_none=True)
    action,hidden=actor(rt,item,index)
    auxiliary=gradient=None
    if track:
        prior,seed=history(rt,train,track,index)
        if inspect:
            anchor_seed=rt.prepare_current(item['current'],100000+index,1)['z']
            assert torch.equal(anchor_seed,seed), 'view/augmentation changed the future noise sample'
        auxiliary=metric_term(hidden if weight else hidden.detach(),prior,track['pairs'])
        assert torch.isfinite(auxiliary)
        if inspect and weight:
            video=[v for v in rt.e.transformer.parameters() if v.requires_grad]
            g,*rest=torch.autograd.grad(auxiliary,[hidden,*video],retain_graph=True,allow_unused=True)
            slots(g)
            norm=sum(float(x.float().square().sum()) for x in rest if x is not None)**.5
            assert norm>0
            gradient=dict(video_lora_norm=norm,current_wrist=float(g.float().norm()),other_direct_slots=0.,past_detached=True,same_video_noise=True)
    total=action+(weight*auxiliary if weight and auxiliary is not None else 0.)
    total.backward()
    video_loss=None
    if item['future_valid'].all():
        video=rt.video_training_pass(item['current'],item['future_rgb'],110000+index)
        video.backward()
        video_loss=float(video.detach())
    value=torch.nn.utils.clip_grad_norm_([v for v in rt.model.parameters() if v.requires_grad],1.)
    assert torch.isfinite(value) and torch.isfinite(total)
    opt.step()
    return dict(step=index+1,key=item['key'],action=float(action.detach()),video=video_loss,
                metric=float(auxiliary.detach()) if auxiliary is not None else None,gradient=gradient,
                pairs=len(track['pairs']) if track else 0)


@torch.no_grad()
def validate(rt,p):
    rt.model.eval()
    held=Windows('validation')
    of_match=[]
    for j,track in enumerate(p['matching']['validation']):
        current=held.at(specification(track,'current'))
        past,_=history(rt,held,track,350000+j)
        hidden,meta=rt.action_conditioning_pass(current['current'],450000+j)
        assert not meta['GT_future_in_condition']
        logits,query,target=predicted_scores(hidden[17],past,track['pairs'])
        rank=(logits>=logits.gather(1,target[:,None])).sum(dim=-1)
        of_match.append(dict(episode=track['episode'],task=track['task'],pair_count=int(len(target)),query=query.tolist(),
                          match=target.tolist(),rank=rank.tolist(),mean_term=float(metric_term(hidden[17],past,track['pairs']))))
    actions=[]
    for j in range(p['held_action_budget']):
        obs=held.get(j)
        action=normalized_actions(rt.predict_action(obs['current'],154000+j),rt.adapter.stats)
        err=np.abs(action[:,:6]-obs['actions'][:,:6]); mask=obs['action_mask'][:,:6].astype(bool)
        actions.append(dict(key=obs['key'],mae=float(err[mask].mean()),first_four=float(err[:4][mask[:4]].mean())))
    match_ranks=[v for r in of_match for v in r['rank']]
    return dict(geometry=of_match,actions=actions,summary=dict(top1=sum(v==1 for v in match_ranks),
                top5=sum(v<=5 for v in match_ranks),pairs=len(match_ranks),mean_rank=mean(match_ranks),
                mean_track_loss=mean(r['mean_term'] for r in of_match),mean_action_error=mean(r['mae'] for r in actions),
                first_four_action_error=mean(r['first_four'] for r in actions)))


def roundtrip(rt,opt,training,plan):
    prior=state(rt,opt)
    example=Windows('validation').get(0)['current']
    action=rt.predict_action(example,19)
    buffer=io.BytesIO()
    torch.save(payload(rt,opt,START+UPDATES,training.coverage_report(),plan),buffer)
    with torch.no_grad():
        next(p for p in rt.model.parameters() if p.requires_grad).add_(.01)
        next(iter(opt.state.values()))['exp_avg'].add_(.02)
        torch.rand(3,device='cuda')
    buffer.seek(0)
    restore_memory(buffer,rt,plan,opt)
    assert same_values(state(rt,opt),prior) and np.array_equal(action,rt.predict_action(example,19))
    return dict(weights_adam_and_rng_exact=True,physical_action_exact=True)


def run():
    device=allocation()
    assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    assert checks()['history_detached']
    p=read(PLAN); launch=read(BASE/'qualification_lock.json')
    assert p['eligible'] and p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert launch['plan_sha256']==sha(PLAN) and all(sha(ROOT/name)==digest0 for name,digest0 in launch['sources'].items())
    assert all(sha(ROOT/k)==v for k,v in p['sources'].items())
    where=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    where.mkdir()
    rt=restore(where/'runtime',native_plan())
    ref, cp=pinned_model('none')
    opt=optimizer(rt)
    loaded=load(cp['receipt'],rt,ref,opt)
    assert loaded['step']==START and rt.teacher is None
    del loaded
    base=fingerprint(rt.model)
    initial=validate(rt,p)
    weight,cal=calibration(rt,p['calibration'])
    assert weight>0. and np.isfinite(weight)
    write(where/'initial.json',dict(validation=initial,weight=weight,calibration=cal,checkpoints=cp['sha256']))
    results={}
    for arm in ARMS:
        load(cp['receipt'],rt,ref,opt)
        assert fingerprint(rt.model)==base
        train=Windows('train')
        trace,grad=[],None
        with (where/f'{arm}_updates.jsonl').open('x',buffering=1) as stream:
            for row in p['schedule']:
                record=update(rt,train,opt,row,weight if arm=='metric_wrist' else 0.,grad is None and arm=='metric_wrist')
                trace.append(record)
                grad=grad or record['gradient']
                stream.write(json.dumps(record)+'\n')
                if len(trace)%16==0:
                    print('METRIC_WRIST_UPDATES',arm,len(trace),flush=True)
        summary=validate(rt,p)
        result=dict(updates=len(trace),labeled_updates=sum(r['pairs']>0 for r in trace),coverage=train.coverage_report(),
                    checkpoint_exact=roundtrip(rt,opt,train,p),weights=fingerprint(rt.model),validation=summary,
                    gradient=grad,trace_sha256=sha(where/f'{arm}_updates.jsonl'))
        write(where/f'{arm}_completed.json',result)
        results[arm]=result
    assert results['native_matched']['weights']!=results['metric_wrist']['weights']
    write(where/'completed.json',dict(utc=now(),job=os.environ['SLURM_JOB_ID'],node=device['NodeList'],plan=p['identity_sha256'],
          native_source=cp['sha256'],start=START,tests=checks(),armed_results=results,new_plus_rollouts=0,shared_assets_written=0))


if __name__=='__main__':
    run()
