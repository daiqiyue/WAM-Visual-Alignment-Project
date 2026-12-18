"""Matched clean updates with or without motion supervision reaching the native video memory."""

from argparse import ArgumentParser
import gc
import os
from pathlib import Path
from statistics import mean, median

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v100_native_relation_evaluation.inference import pinned_model
from v110_key_selected_evaluation.dispatch_ood import observe
from v92_checkpoint_io.checkpoint import load
from v124_future_noise_medoid.consensus import normalized_actions
from v124_future_noise_medoid.screen import checked as native_plan, restore
from v98_native_relation_qualification.runtime import optimizer
from v129_motion_correspondence.qualify import actor

from .mine import BASE, SIZE, motion_target
from .probe import TARGETS, external_tokens, measure, read


PLAN=BASE/'joint_plan.json'
FIRST, COUNT=5000, 64
ARMS=('readout_only','motion_alignment')


def targets_at(data,spec):
    _,images=data.episode(spec['episode_index'])
    raw=images['image']
    t=spec['frame']
    if not 8<=t<len(raw)-8:
        return None
    frames={t+d:cv2.resize(raw[t+d],(SIZE,SIZE),interpolation=cv2.INTER_AREA) for d in (-8,-4,0,4,8)}
    quiet,moved,_=motion_target(frames,t)
    return quiet.flatten(),moved.flatten()


def logits(head, memory):
    return head(external_tokens(memory)[1]).flatten()


def loss(head,memory,target):
    scores=logits(head,memory)
    quiet,moved=[torch.as_tensor(v,device=scores.device,dtype=torch.bool) for v in target]
    positive,negative=quiet&moved,quiet&~moved
    if not bool(positive.any()) or not bool(negative.any()):
        return None
    return .5*(F.softplus(-scores[positive]).mean()+F.softplus(scores[negative]).mean())


def tests():
    h=torch.randn(1,784,8,requires_grad=True)
    head=nn.Linear(8,1)
    labels=np.zeros(49,dtype=bool);labels[0]=True
    v=loss(head,h,(np.ones(49,dtype=bool), labels))
    assert v is not None
    d,=torch.autograd.grad(v,h)
    d=d.reshape(2,14,28,8)
    assert d[1,:,:14].abs().max()>0 and not d[0].any() and not d[1,:,14:].any()
    assert loss(head,h,(np.ones(49,dtype=bool),~np.ones(49,dtype=bool))) is None
    return dict(direct_gradient_only_external_future_slot=True, no_positive_frame_excluded=True)


def freeze():
    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    evidence=BASE/'verified_readout.json'
    verified=read(evidence)
    assert verified['independently_verified'] and observe(str(verified['GPU_job']))==('COMPLETED','0:0')
    met=verified['metrics']
    assert met['with_external_current_and_future']['pooled_average_precision']>met['with_external_current']['pooled_average_precision']
    p,model=pinned_model('none')
    assert model['step']==FIRST and p['identity_sha256']
    files=(Path(__file__),BASE/'JOINT_GPU.sbatch',BASE/'mine.py',BASE/'probe.py',TARGETS,evidence,
           ROOT/'alignment/v129_motion_correspondence/qualify.py',ROOT/'dataset_split_v3.json')
    choices=dict(utc=now(),native=model['sha256'],source={str(f):sha(f) for f in files},tests=tests(),
                 train=list(range(FIRST,FIRST+COUNT)), calibrate=list(range(FIRST+200,FIRST+240)),
                 weight_action_gradient_fraction=.15, clean_train_only=True, no_future_inputs_in_actor=True,
                 arms=ARMS, holdout=list(range(142)))
    choices['identity_sha256']=digest(choices)
    write(PLAN,choices)


def new_head():
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(133)
        torch.cuda.manual_seed_all(133)
        return nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,1)).cuda()


@torch.no_grad()
def validate(rt,head,records):
    rt.model.eval()
    windows=Windows('validation');maps=[]; maes=[]
    for j,row in enumerate(records):
        item=windows.at(row); c=item['current'];seed=600000+j
        h,p=rt.action_conditioning_pass(c,seed)
        assert not p['GT_future_in_condition']
        maps.append(logits(head,h[17]).cpu().numpy())
        action=normalized_actions(rt.predict_action(c,seed),rt.adapter.stats)
        valid=item['action_mask'][:,:6].astype(bool)
        maes.append(float(np.abs(action[:,:6]-item['actions'][:,:6])[valid].mean()))
    mask,y=(np.asarray([r[k] for r in records],dtype=bool) for k in ('past_quiet','future_motion'))
    return dict(metric=measure(y,mask,np.stack(maps)), sampled_continuous_MAE=mean(maes),
                validation_windows=len(records), validation_episodes=len({r['episode_index'] for r in records}), maes=maes)


def calibrate(rt,head,train,ids,gain):
    evidence=[]
    for i in ids:
        spec=train.spec(i);t=targets_at(train,spec)
        if t is None or not (t[0]&t[1]).any():
            continue
        rt.train_mode();action,h=actor(rt,train.get(i),i)
        extra=loss(head,h,t)
        if extra is None:
            continue
        g,v=(float(torch.autograd.grad(x,h,retain_graph=True)[0].float().norm()) for x in (action,extra))
        assert min(g,v)>0
        evidence.append(dict(index=i,native=g,auxiliary=v))
        if len(evidence)==8:
            break
    assert len(evidence)==8
    return gain*median(r['native']/r['auxiliary'] for r in evidence),evidence


def train(rt,head,indices,weight,track):
    data=Windows('train');opt=optimizer(rt)
    origin, model = pinned_model('none')
    warm = load(model['receipt'],rt,origin,opt)
    counters=[int(x['step']) for x in opt.state.values()]
    assert warm['step']==FIRST and counters and 0<min(counters)<=max(counters)==FIRST
    del warm
    # The reader probe uses the same auxiliary updates in both arms.
    reader=torch.optim.AdamW(head.parameters(),lr=2e-4,weight_decay=.001)
    grads=None
    updates=[]
    for i in indices:
        item=data.get(i);rt.train_mode();opt.zero_grad(set_to_none=True);reader.zero_grad(set_to_none=True)
        a,h=actor(rt,item,i)
        t=targets_at(data,data.spec(i))
        aux=None if t is None else loss(head,h if track else h.detach(),t)
        if aux is not None and track and grads is None:
            gradient,=torch.autograd.grad(aux,h,retain_graph=True)
            direct=gradient.float().reshape(2,14,28,2048)
            q=[v for v in rt.e.transformer.parameters() if v.requires_grad]
            ds=torch.autograd.grad(aux,q,allow_unused=True,retain_graph=True)
            grads=dict(future_exterior=float(direct[1,:,:14].norm()),current=float(direct[0].norm()),
                       wrist=float(direct[1,:,14:].norm()), video_LoRA=sum(float(x.float().square().sum()) for x in ds if x is not None)**.5)
            assert min(grads['future_exterior'],grads['video_LoRA'])>0 and grads['current']==grads['wrist']==0
        a.backward(retain_graph=aux is not None and track)
        if aux is not None:
            (aux*weight).backward()
            reader.step()
        video=None
        if item['future_valid'].all():
            video=rt.video_training_pass(item['current'],item['future_rgb'],110000+i)
            video.backward()
        norm=torch.nn.utils.clip_grad_norm_([v for v in rt.model.parameters() if v.requires_grad],1.)
        assert torch.isfinite(norm) and torch.isfinite(a) and (aux is None or torch.isfinite(aux))
        opt.step()
        updates.append(dict(index=i,action=float(a.detach()),video=float(video.detach()) if video is not None else None,
                            auxiliary=float(aux.detach()) if aux is not None else None))
    assert grads is not None or not track
    return updates,grads


def run():
    device=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in p['source'].items()) and p['tests']==tests()
    base=native_plan();assert p['native']==base['checkpoint_sha256']
    job=os.environ['SLURM_JOB_ID'];out=BASE/f'JOINT_GPU_{job}';out.mkdir()
    records=read(TARGETS)['validation']
    rt=restore(out/'calibrate',base)
    gain,proof=calibrate(rt,new_head(),Windows('train'),p['calibrate'],p['weight_action_gradient_fraction'])
    assert 0.<gain<1.
    del rt
    gc.collect()
    torch.cuda.empty_cache()
    results={}
    for arm in ARMS:
        runtime=restore(out/arm,base); head=new_head()
        logs,grad=train(runtime,head,p['train'],gain,arm=='motion_alignment')
        results[arm]=dict(updates=logs,gradient=grad,validation=validate(runtime,head,records))
        del runtime,head
        gc.collect()
        torch.cuda.empty_cache()
    write(out/'completed.json',dict(utc=now(),job=job,node=device['NodeList'],plan_sha256=p['identity_sha256'],
          status='matched_motion_gradient_and_clean_qualification',weight=gain, calibration=proof, results=results,
          saved_policy_checkpoints=0, new_rollouts=0, Plus_inputs=0))
    print({k:(v['gradient'],v['validation']['metric'], v['validation']['sampled_continuous_MAE']) for k,v in results.items()},flush=True)


if __name__=='__main__':
    cli=ArgumentParser();cli.add_argument('--freeze',action='store_true')
    freeze() if cli.parse_args().freeze else run()
