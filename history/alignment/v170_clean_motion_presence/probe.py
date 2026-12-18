"""Compare direct clean motion regression with a separate prediction of movement presence."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial.transform import Rotation

from v33.common import ROOT, allocation, digest, now, sha, write
from v166_clean_object_motion_readout import probe as narrow


BASE=Path(__file__).resolve().parent
PLAN=BASE/'plan.json'
EXPANSION=ROOT/'alignment/v169_clean_object_coverage'
EXTENSION=ROOT/'alignment/v165_clean_transport_registration'
SPLIT=ROOT/'dataset_split_v3.json'
MODELS=('pose_linear','reader_linear','pose_gated','reader_gated')
MAX_PER_PHASE=8


def logistic(train,moves,query):
    x=np.column_stack((np.ones(len(train)),train))
    q=np.column_stack((np.ones(len(query)),query))

    def objective(w):
        logit=x@w
        loss=np.logaddexp(0.,logit).mean()-np.mean(moves*logit)+.04*np.dot(w[1:],w[1:])
        grad=x.T@(expit(logit)-moves)/len(x)
        grad[1:]+=.08*w[1:]
        return loss,grad

    result=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    assert result.success and np.isfinite(result.x).all(), result.message
    return expit(q@result.x)


def tests():
    x=np.linspace(-2.,2.,80)[:,None]; moves=(x[:,0]>0).astype(float)
    p=logistic(x,moves,np.array([[-2.],[0.],[2.]]))
    assert p[0]<.1 and abs(p[1]-.5)<1e-5 and p[2]>.9
    return dict(known_phase_separation=True,output_is_probability=True)


def read(path):
    return narrow.read(path)


def sources():
    combined=read(EXPANSION/'verified.json'); design=read(EXPANSION/'design.json'); existing=read(EXTENSION/'plan.json')
    assert combined['original_clean_only'] and combined['no_policy_updates'] and combined['design']==design['identity_sha256']
    assert existing['only_original_clean'] and existing['no_policy_updates']
    output={}; unavailable=[]
    for record in design['tasks']:
        key=record['task']; data=combined['tasks'][key]
        if not data['completed']:
            unavailable.append(key);continue
        actual=Path(data['source']);assert sha(actual)==data['sha256'];output[key]=actual
    jobs=read(EXTENSION/'submission.json')
    for task,num in (('moka',3),('basket',7)):
        physical=EXTENSION/f'{task}_{jobs[task]}'/'completed.json'
        assert read(physical)['plan']==existing['identity_sha256']
        output[f't{num:02d}']=physical
    return output,unavailable


def freeze():
    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    specs={r['episode_index']:r for r in read(SPLIT)['episodes']}
    receipts,unavailable=sources()
    labels={'train':[],'validation':[]};coverage={}; observed=set()
    paths=[Path(__file__),SPLIT,EXPANSION/'verified.json',EXTENSION/'plan.json',Path(narrow.__file__),BASE/'audit.py']
    for group,receipt in sorted(receipts.items()):
        d=read(receipt);assert d['original_clean_only'] and d['no_training'] and d['novel_policy_rollouts']==0
        paths.append(receipt)
        outcomes,selected=defaultdict(list),defaultdict(list)
        for result in d['results']:
            f=receipt.parent/f"episode_{result['episode']}.json"
            assert sha(f)==result['sha256'];paths.append(f)
            ep=read(f); spec=specs[ep['episode']]; split=ep['split']
            assert spec['split']==split and group==f"t{spec['task_index']:02d}" and spec['episode_index'] not in observed
            observed.add(spec['episode_index'])
            available,_=narrow.schedule(group,ep,spec)
            for phase in (False,True):
                candidates=sorted((row for row in available if row['moves']==phase),key=lambda row:digest([170,row['window'],row['object']]))
                selected[split].extend(candidates[:MAX_PER_PHASE]);labels[split].extend(candidates[:MAX_PER_PHASE])
            outcomes[split].extend(available)
        coverage[group]={s:dict(available=narrow.counts(outcomes[s]),selected=narrow.counts(selected[s])) for s in labels}
        coverage[group]['rejected_replays']=dict(Counter(r['split'] for r in d['rejected']))
    train,valid=({r['window']['episode_index'] for r in labels[k]} for k in labels)
    assert not train&valid
    assert all({row['moves'] for row in v}=={False,True} for v in labels.values())
    payload=dict(utc=now(),original_clean_only=True,coverage=coverage,rows=labels,unavailable_tasks=unavailable,
                 tests=tests(),policy_updates=0,movement_threshold_m=.02,max_per_episode_per_phase=MAX_PER_PHASE,
                 primary='paired moving and still episode-macro displacement error; four prespecified readouts',
                 sources={str(f):sha(f) for f in paths})
    payload['identity_sha256']=digest(payload);write(PLAN,payload)
    print({k:(len(v),len({r['window']['episode_index'] for r in v})) for k,v in labels.items()},flush=True)


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v124_future_noise_medoid.screen import checked as base_plan,restore
    from v128_clean_motion_prior.retrieval import pose
    from v137_event_waypoint.mine import fit
    from v157_clean_carried_regions.probe import assert_reader
    from v168_clean_object_motion_alignment.qualify import pool

    device=allocation();assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=read(PLAN);assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and all(sha(f)==h for f,h in p['sources'].items())
    job=os.environ['SLURM_JOB_ID'];out=BASE/f'GPU_{job}';out.mkdir()
    rt=restore(out/'runtime',base_plan());rt.model.eval();original=fingerprint(rt.model)
    z=torch.randn((2048,32),generator=torch.Generator().manual_seed(16600)).cuda()/32**.5
    names=sorted({r['object'] for r in p['rows']['train']});identity={k:v for k,v in zip(names,np.eye(len(names)),strict=True)}

    @torch.no_grad()
    def extract(split):
        ds=Windows(split); rows=[]; blind=[]; visual=[]; truth=[]; cache={}
        for row in p['rows'][split]:
            if row['object'] not in identity:
                continue
            w=row['window'];key=(w['episode_index'],w['frame']);seed=166000+key[0]*10000+key[1]
            if key not in cache:
                item=ds.at(w);hidden,meta=rt.action_conditioning_pass(item['current'],seed)
                assert not meta['GT_future_in_condition'] and meta['camera_order']==['external','wrist']
                memory=rt.memories(hidden,item['current'])[0]
                if not cache:assert_reader(rt,item,seed,memory)
                cache[key]=(item['current'].proprio.copy(),pool(memory,z).cpu().numpy())
                if len(cache)%250==0:print(split,len(cache),'original RGB windows',flush=True)
            proprio,feature=cache[key]
            blind.append(np.r_[pose(proprio[None])[0],np.eye(10)[w['task_index']],identity[row['object']]])
            visual.append(feature); rows.append(row)
            body=Rotation.from_rotvec(proprio[3:6]).inv().apply(row['world_delta'])
            truth.append(np.r_[body,row['moves']])
        return np.stack(blind),np.stack(visual),np.stack(truth),rows

    a,b=extract('train'),extract('validation'); pred={}
    target=a[2]; moves=target[:,3].astype(bool)
    for use_vision,kind in ((False,'pose'),(True,'reader')):
        x,y=(np.concatenate((r[0],r[1]),axis=1) if use_vision else r[0] for r in (a,b))
        pred[f'{kind}_linear']=fit(x,target,y).tolist()
        mid=x.mean(axis=0);scale=np.maximum(x.std(axis=0),.015)
        probability=logistic((x-mid)/scale,moves,(y-mid)/scale)
        vector=fit(x[moves],target[moves,:3],y)
        pred[f'{kind}_gated']=np.c_[vector*probability[:,None],probability].tolist()
    assert fingerprint(rt.model)==original and rt.teacher is None
    write(out/'completed.json',dict(job=job,utc=now(),node=device['NodeList'],plan=p['identity_sha256'],training_original_clean=True,
                                    models=pred,validation=b[3],truth=b[2].tolist(),weights_unchanged=True,policy_updates=0,new_rollouts=0))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--prepare',action='store_true');cli.add_argument('--tests',action='store_true');a=cli.parse_args()
    if a.tests:print(tests())
    elif a.prepare:freeze()
    else:run()
