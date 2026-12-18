"""Clean paired screen for waypoint guidance of intact native action samples."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path
from statistics import mean
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v124_future_noise_medoid.consensus import choose, normalized_actions
from v124_future_noise_medoid import screen as native
from v135_video_noise_factorization.probe import RULES, sample_draws
from v136_wrist_local_tracking.probe import fingerprint
from v137_event_waypoint import mine as waypoint
from v137_event_waypoint.probe import pool


BASE=Path(__file__).resolve().parent
PLAN=BASE/'plan.json'
PAIR=RULES['future_only']
NAMES=('single','medoid','pose_guidance','waypoint_guidance')
FOLDS=5


@dataclass
class LinearReadout:
    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    def __call__(self, raw):
        x=np.atleast_2d(raw)
        return np.column_stack((np.ones(len(x)),(x-self.center)/self.scale))@self.weights


def fit(x, truth):
    center=x.mean(axis=0)
    scale=np.maximum(x.std(axis=0),.015)
    n,d=x.shape
    standard=np.column_stack((np.ones(n),(x-center)/scale))
    penalty=np.eye(d+1)*.08
    penalty[0,0]=0
    return LinearReadout(center,scale,np.linalg.solve(standard.T@standard/n+penalty,standard.T@truth/n))


def pick(norm, physical, target, fallback, active):
    if not active:
        return fallback
    # Keep an intact action sequence and its exact original gripper commands.
    allowed=np.equal(physical[:,:,6],physical[fallback,:,6]).all(axis=1)
    guidance=np.abs(norm[:,:,:6]-target).mean(axis=(1,2))
    deviation=np.abs(norm[:,:,:6]-norm[fallback,:,:6]).mean(axis=(1,2))
    score=np.where(allowed,guidance+.35*deviation,np.inf)
    winner=int(np.argmin(score))
    return winner if score[winner]<score[fallback] else fallback


def tests():
    a=np.zeros((3,8,7));a[0,:,:6]=.8;a[0,:,6]=1.;a[1,:,:6]=.7;a[2,:,:6]=.1;a[2,:,6]=1.
    target=np.zeros((8,6))
    assert pick(a,a,target,0,False)==0
    assert pick(a,a,target,0,True)==2 and pick(a,a,target,1,True)==1
    zero=np.zeros_like(a)
    assert pick(zero,zero,target,2,True)==2
    return dict(inactive_exact_fallback=True,restricts_to_original_gripper_sequence=True,tie_prefers_fallback=True)


def examples(payload):
    valid=payload['probe_train']
    by_demo={}
    rest=sorted((r for r in payload['full_train'] if r['waypoint'] is None),
                key=lambda r:digest(['v138_inactive',r['episode_index'],r['frame']]))
    for row in rest:
        by_demo.setdefault(row['episode_index'],row)
    return sorted(valid+list(by_demo.values()),key=lambda r:r['index'])


def freeze():
    assert not PLAN.exists()
    p=read(waypoint.OUT)
    q=native.checked()
    assert not p['Plus_access'] and p['train']['all_episodes']==308 and p['validation']['all_episodes']==71
    assert [r['index'] for r in p['full_validation']]==q['validation_indices']
    train=examples(p)
    assert len({r['index'] for r in train})==len(train) and len({r['episode_index'] for r in train})==308
    files=(Path(__file__),BASE/'SCREEN_GPU.sbatch',waypoint.OUT,native.PLAN,
           ROOT/'alignment/v137_event_waypoint/probe.py',ROOT/'alignment/v135_video_noise_factorization/probe.py')
    data=dict(utc=now(),native=q['checkpoint_sha256'],training=[r['index'] for r in train],validation=q['validation_indices'],
              clean_only=True,source={str(r):sha(r) for r in files},tests=tests(),
              planned_arms=list(NAMES),direct_eval_if='Waypoint guided beats the unchanged medoid and matched pose guidance on both full and first-four MAE.',
              noisy_video_draw_scope='inference qualification only; training readout from unchanged original clean images',
              confidence='lower-quartile score of active training anchors from an episode-isolated prediction')
    data['identity_sha256']=digest(data)
    write(PLAN,data)


def visual(runtime,current,seed,projection):
    states,meta=runtime.action_conditioning_pass(current,seed)
    assert not meta['GT_future_in_condition'] and meta['camera_order']==['external','wrist']
    h=states[17].float()
    return (pool(F.layer_norm(h,(h.shape[-1],)))[0]@projection).flatten().cpu().numpy()


def observation(current,task):
    return np.r_[np.sin(current.proprio),np.cos(current.proprio),np.eye(10)[task]]


@torch.no_grad()
def training_rows(runtime, train, projection):
    data=Windows('train')
    result=[]
    for j,row in enumerate(train,1):
        item=data.at(row)
        assert item['split']=='train' and item['episode_index']==row['episode_index']
        current=item['current']
        pose=observation(current,row['task_index'])
        feature=visual(runtime,current,900+row['index'],projection)
        x=np.r_[pose,feature]
        y=item['actions'][:,:6].ravel()
        w=np.asarray(row['waypoint'] if row['waypoint'] is not None else [0.,0.,0.])
        ok=bool(row['waypoint'] is not None)
        if ok:
            assert item['action_mask'][:,:6].all()
        result.append((pose,x,y,w,ok,row['episode_index']))
        if j%75==0:
            print('CLEAN_GUIDANCE_FEATURES',j,flush=True)
    return tuple(np.asarray(v) for v in zip(*result,strict=True))


def advisors(samples):
    poses, features, actions, target, valid, episodes=samples
    fold=np.asarray([int(digest(['v138_episode_fold',int(e)])[:12],16)%FOLDS for e in episodes])
    estimate=np.empty_like(target)
    confidence=np.empty(len(valid))
    for group in range(FOLDS):
        held=fold==group
        source=(~held)&valid
        assert not set(episodes[held])&set(episodes[~held]) and held.any() and source.any()
        estimate[held]=fit(features[source],target[source])(features[held])
        confidence[held]=fit(features[~held],valid[~held,None].astype(float))(features[held])[:,0]
    threshold=float(np.quantile(confidence[valid],.25))
    baseline=fit(poses[valid],actions[valid])
    guided=fit(np.column_stack((poses[valid],estimate[valid])),actions[valid])
    event=fit(features[valid],target[valid])
    gate=fit(features,valid[:,None].astype(float))
    return baseline,guided,event,gate,threshold


@torch.no_grad()
def run():
    dev=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(k)==v for k,v in p['source'].items()) and p['tests']==tests()
    q=native.checked()
    assert q['checkpoint_sha256']==p['native']
    job=os.environ['SLURM_JOB_ID']
    out=BASE/f'GPU_{job}'
    out.mkdir()
    runtime=native.restore(out/'runtime',q)
    keys=tuple(name for name,param in runtime.model.named_parameters() if param.requires_grad)
    assert len(keys)==336
    before=fingerprint(runtime.model,keys)
    runtime.model.eval().requires_grad_(False)
    projection=torch.randn((2048,16),generator=torch.Generator().manual_seed(138)).cuda()/4
    source=read(waypoint.OUT)
    train=examples(source)
    assert [r['index'] for r in train]==p['training']
    baseline,guided,event,gate,threshold=advisors(training_rows(runtime,train,projection))
    validation=Windows('validation')
    held=source['full_validation']
    reports=[]
    for row in held:
        item=validation.at(row)
        current=item['current']
        seed=900+row['index']
        start=monotonic()
        pose=observation(current,row['task_index'])
        actual_visual=visual(runtime,current,seed,projection)
        input_x=np.r_[pose,actual_visual]
        confidence=float(gate(input_x)[0,0])
        active=confidence>=threshold
        predicted=event(input_x)[0]
        ch_pose=baseline(pose).reshape(8,6)
        ch_event=guided(np.r_[pose,predicted]).reshape(8,6)
        blocks,_,_=sample_draws(runtime,current,seed,{'future_only':PAIR})
        raw=np.stack([blocks[pair] for pair in PAIR])
        md,_,_=choose(raw,runtime.adapter.stats)
        values=normalized_actions(raw,runtime.adapter.stats)
        picks=(0,md,pick(values,raw,ch_pose,md,active),pick(values,raw,ch_event,md,active))
        truth,mask=item['actions'],item['action_mask']
        errors={name:native.losses(values[i],truth,mask) for name,i in zip(NAMES,picks,strict=True)}
        reports.append(dict(index=row['index'],episode_index=row['episode_index'],active=active,confidence=confidence,
            actual_event=row['waypoint'] is not None,picks=dict(zip(NAMES,picks,strict=True)),errors=errors,elapsed=monotonic()-start))
        if len(reports)%20==0:
            write(out/'progress.json',dict(utc=now(),windows=len(reports)))
    assert [r['index'] for r in reports]==p['validation']
    assert before==fingerprint(runtime.model,keys) and runtime.teacher is None
    metrics={name:dict(full=mean(r['errors'][name][0] for r in reports),
                       first4=mean(r['errors'][name][1] for r in reports),
                       changed_from_medoid=sum(r['picks'][name]!=r['picks']['medoid'] for r in reports)) for name in NAMES}
    eligible=all(metrics['waypoint_guidance'][m]<metrics[c][m] for m in ('full','first4') for c in ('medoid','pose_guidance'))
    coeff=dict(threshold=threshold,random_projection=projection.cpu().numpy())
    for name,model in zip(('baseline','guided','event','gate'),(baseline,guided,event,gate),strict=True):
        coeff.update({f'{name}_{key}':getattr(model,key) for key in ('center','scale','weights')})
    np.savez_compressed(out/'clean_readout.npz',**coeff)
    frequency=Counter((r['active'],r['actual_event']) for r in reports)
    write(out/'completed.json',dict(utc=now(),job=job,node=dev['NodeList'],plan_sha256=p['identity_sha256'],
        metrics=metrics,report=reports,threshold=threshold,eligible_for_direct_comparison=eligible,
        gate_counts={str(k):v for k,v in frequency.items()},weights_identical=True,policy_updates=0,Plus_cases=0,
        artifact_sha256=sha(out/'clean_readout.npz')))
    print(metrics,'eligible',eligible,flush=True)


if __name__=='__main__':
    cli=ArgumentParser();cli.add_argument('--freeze',action='store_true')
    freeze() if cli.parse_args().freeze else run()
