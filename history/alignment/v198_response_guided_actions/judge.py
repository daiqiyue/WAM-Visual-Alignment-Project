"""Rank a frozen policy's proposals using only clean-fitted response models."""

import subprocess
import sys

import numpy as np

from v33.common import now, sha, write
from v195_clean_action_response import screen as physical
from v197_visual_control_interaction import audit as data, model

from .probe import BASE, checked


RESPONSE_ARMS = {'state_response': (False, None), 'visual_additive': (True, None),
                 'visual_interaction': (True, 'visual')}


def eligible(candidates):
    assert candidates.ndim==4 and candidates.shape[1:]==(3,8,7)
    return (candidates[:,:,:,6]==candidates[:,:1,:,6]).all(axis=-1)


def primary_medoid(normalized, allowed):
    delta=np.abs(normalized[:,:,None,:,:6]-normalized[:,None,:,:,:6]).mean(axis=(3,4))
    return np.argmin(np.where(allowed,(delta*allowed[:,None,:]).sum(axis=-1),np.inf),axis=1)


def expand_query(train, holdout, proposal_keys):
    names=sorted({r[3] for r in train['keys']})
    slots={name:i for i,name in enumerate(names)}
    inventory={task:sorted({r[3] for r in train['keys'] if r[2]==task}) for task in range(10)}
    original={tuple(r[:2]):i for i,r in enumerate(holdout['keys'])}
    rows, clip_ids = [], []
    for clip, key in enumerate(proposal_keys):
        i=original[tuple(key)]
        task=holdout['keys'][i][2]
        assert inventory[task]
        for object_id in inventory[task]:
            s=holdout['state'][i].copy()
            assert s[task]==1. and s[:10].sum()==1.
            s[10:10+len(names)]=0.
            s[10+slots[object_id]]=1.
            rows.append((s,holdout['visual'][i]))
            clip_ids.append(clip)
    state,vision=(np.stack(x) for x in zip(*rows,strict=True))
    return dict(state=state,visual=vision),np.asarray(clip_ids)


def response_choice(train, query, group, candidates, allowed, *, use_visual, interaction_source):
    def state(d):
        return np.column_stack((d['state'],d['visual'])) if use_visual else d['state']

    train_episodes=np.asarray([r[0] for r in train['keys']])
    desired=model.predict(model.fit_response(state(train),train['target'],train_episodes),state(query))
    magnitude=np.linalg.norm(desired,axis=1)
    weights=np.where(magnitude>=.02,magnitude,0.)
    costs=[]
    for proposal in range(3):
        x,design=model.designs(train,query,train['actions'],candidates[group,proposal],
                               use_visual=use_visual,interaction_source=interaction_source)
        if proposal==0:
            learned=model.fit_response(x,train['target'],train_episodes)
        displacement=model.predict(learned,design)
        cost=weights*np.linalg.norm(displacement-desired,axis=1)**2
        costs.append(np.bincount(group,weights=cost,minlength=len(candidates)))
    total=np.asarray(costs).T
    choices=np.argmin(np.where(allowed,total,np.inf),axis=1)
    activated=np.bincount(group,weights=weights,minlength=len(candidates))>0
    assert np.array_equal(choices[~activated],np.zeros((~activated).sum(),dtype=int))
    return choices,activated


def summarize(plan, train, holdout, keys, candidates, stats):
    from v124_future_noise_medoid.consensus import normalized_actions

    query,group=expand_query(train,holdout,keys)
    normalized=normalized_actions(candidates,stats)
    allowed=eligible(candidates)
    choice=dict(native=np.zeros(len(keys),dtype=int),medoid=primary_medoid(normalized,allowed))
    activation={}
    for name,(visual,cross) in RESPONSE_ARMS.items():
        select,active=response_choice(train,query,group,candidates,allowed,use_visual=visual,interaction_source=cross)
        choice[name]=select
        activation[name]=int(active.sum())
    original={}
    for i,k in enumerate(holdout['keys']):
        key=tuple(k[:2]); action=holdout['actions'][i]; moving=bool(holdout['moving'][i])
        if key in original:
            assert np.array_equal(original[key][0],action)
            moving=moving or original[key][1]
        original[key]=(action,moving)
    targets=normalized_actions(np.stack([original[tuple(k)][0] for k in keys]),stats)
    motion=np.asarray([original[tuple(k)][1] for k in keys]); episodes=keys[:,0]
    per_chunk=np.abs(normalized[:,:,:,:6]-targets[:,None,:,:6])
    full=per_chunk.mean(axis=(2,3)); early=per_chunk[:,:,:4].mean(axis=(2,3))
    line=np.arange(len(keys))
    choice['expert_lower_bound']=np.argmin(np.where(allowed,(full+early)/2,np.inf),axis=1)
    assert all(allowed[line,q].all() for q in choice.values())
    scores={}
    for name,q in choice.items():
        scores[name]={}
        for phase,mask in [('moving',motion),('static',~motion),('all',np.ones(len(keys),dtype=bool))]:
            eids=np.unique(episodes[mask])
            errors=[]
            for error in (full,early):
                result=error[line,q]
                errors.append(float(np.mean([result[(episodes==ep)&mask].mean() for ep in eids])))
            scores[name][phase]=dict(windows=int(mask.sum()),episodes=len(eids),full=errors[0],first_four=errors[1],
                                     changed_from_native=int((q[mask]!=0).sum()))
    method='visual_interaction'
    controls=('native','medoid','state_response','visual_additive')
    motion_ok=all(scores[method]['moving'][metric]<=plan['qualifying_margin']*min(scores[c]['moving'][metric] for c in controls)
                  for metric in ('full','first_four'))
    static_ok=all(scores[method]['static'][metric]<=1.01*scores['native']['static'][metric] for metric in ('full','first_four'))
    return dict(metrics=scores,qualified=bool(motion_ok and static_ok),moving_criterion=bool(motion_ok),static_criterion=bool(static_ok),
                activation=activation,choices={name:a.tolist() for name,a in choice.items()},
                observed_proposal_disagreement=int(np.any(candidates!=candidates[:,:1],axis=(1,2,3)).sum()),
                matched_gripper_options=np.bincount(allowed.sum(axis=1),minlength=4).tolist())


def main(job, array):
    p=checked()
    status=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobID,State,ExitCode'],text=True).strip()
    assert status==f'{job}|COMPLETED|0:0'
    source=BASE/f'GPU_{job}'/'completed.json'; report=physical.read(source)
    assert report['plan']==p['identity_sha256'] and report['job']==job and report['only_original_clean_observations']
    assert report['policy_updates']==report['new_rollouts']==0 and report['unchanged_policy'] and report['shared_video_forward']
    assert len(report['fixtures_matched'])==2 and sha(report['source'])==report['sha256']
    _,train,holdout,sources=data.load_inputs(array)
    with np.load(report['source'],allow_pickle=False) as raw:
        keys=raw['keys']; candidate=raw['actions']; stats={k:raw[k] for k in ('min','max','mask')}
    assert np.array_equal(keys,p['keys']) and candidate.shape==(len(keys),3,8,7) and np.isfinite(candidate).all()
    result=summarize(p,train,holdout,keys,candidate,stats)
    dest=BASE/'verified.json'
    assert not dest.exists()
    write(dest,dict(utc=now(),plan=p['identity_sha256'],job=job,array=array,only_original_clean=True,
                    no_future_or_object_coordinates_in_ranker=True,policy_updates=0,new_rollouts=0,
                    sources={str(source):sha(source),**sources},**result))
    print(result['metrics'],result['qualified'],flush=True)


if __name__=='__main__':
    main(*sys.argv[1:])
