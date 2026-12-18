"""Compare clean temporal appearance metrics to a pose-and-coordinate predictor."""

import subprocess
import sys

import numpy as np

from v33.common import digest,now,sha,write
from v182_joint_object_localization.probe import ridge,predict
from v204_local_foreground_alignment.fit import paired_scores,score_fit,weight_by_episode

from .data import BASE,DIM,checked,read


def load_arm(p,split,job,node):
    path=BASE/f'GPU_{job}_{split}'/'completed.json'
    evidence=read(path);rows=p['records'][split]
    assert evidence['plan']==p['identity_sha256'] and evidence['job']==job and evidence['node']==node
    assert evidence['split']==split and evidence['rows']==digest(rows)
    assert evidence['exact_native_policy'] and evidence['original_clean_only'] and evidence['no_training_updates'] and evidence['new_rollouts']==0
    assert sha(evidence['data'])==evidence['sha256']
    with np.load(evidence['data'],allow_pickle=False) as f:
        packed=dict(f)
    raw,shifted,prop=(packed[k] for k in ('raw','misregistered','proprio'))
    n=len(rows)
    assert raw.shape==(n,4,DIM) and shifted.shape==(n,DIM) and prop.shape[:2]==(n,2)
    assert np.isfinite(raw).all() and np.isfinite(shifted).all() and np.isfinite(prop).all()
    centers=np.asarray([[c if c is not None else [np.nan,np.nan] for c in r['centers']] for r in rows])
    task=np.asarray([w['window']['task_index'] for w in rows])
    episode=np.asarray([w['window']['episode_index'] for w in rows])
    view=np.asarray([w['camera'] for w in rows])
    hand=prop[:,1]-prop[:,0]
    horizon=np.asarray([(w['end']-w['window']['frame'])/24 for w in rows])
    geometry=np.column_stack((centers[:,0],prop[:,0],hand,horizon,hand*np.asarray(view[:,None]),
                              np.eye(20)[2*task+view]))
    return dict(rows=rows,episode=episode,view=view,geometry=geometry,centers=centers,raw=raw,shifted=shifted,
                weight=weight_by_episode(episode,np.ones(n)),
                hashes={str(path):sha(path),evidence['data']:evidence['sha256']})


def fit_geometry(train,val):
    x,y,w=train['geometry'],train['centers'][:,1],train['weight']
    ordered=np.unique(train['episode'])
    fold=np.searchsorted(ordered,train['episode'])%5
    train_prediction=np.empty_like(y)
    for k in range(5):
        hold=fold==k
        train_prediction[hold]=predict(x[hold],ridge(x[~hold],y[~hold],w[~hold],.10))
    return train_prediction,predict(val['geometry'],ridge(x,y,w,.10))


def margin(y,c,reject):
    return (np.square(y-c[:,reject]).sum(axis=-1)-np.square(y-c[:,1]).sum(axis=-1))


def split_scores(columns,raw,shifted,coefs,geometry,geometry_base):
    pair=raw[:,1]-raw[:,columns]
    return dict(geometry=geometry_base,geometry_and_visual=geometry*coefs[0]+(raw[:,0]*pair)@coefs[1:],
                shifted=geometry*coefs[0]+(shifted*pair)@coefs[1:],cosine=(raw[:,0]*pair).sum(axis=-1))


def run(array):
    p=checked()
    log=subprocess.check_output(['sacct','-X','-j',array,'-n','-P','-o','JobIDRaw,JobID,State,ExitCode,NodeList'],text=True)
    jobs={}
    for line in log.splitlines():
        raw,label,state,code,node=line.split('|')
        if label.startswith(array+'_'):
            assert state=='COMPLETED' and code=='0:0'
            jobs[int(label.rsplit('_',1)[1])]=raw,node
    assert set(jobs)=={0,1}
    train,val=(load_arm(p,split,*jobs[i]) for i,split in enumerate(('train','validation')))
    assert not set(train['episode']) & set(val['episode'])
    pred,q=fit_geometry(train,val)
    g=margin(pred,train['centers'],2)
    z=margin(q,val['centers'],2)
    orig=train['raw']
    fit=score_fit(np.column_stack((g,orig[:,0]*(orig[:,1]-orig[:,2]))),train['weight'])
    scores=split_scores(2,val['raw'],val['shifted'],fit,z,z)
    primary=paired_scores(scores,val['episode'],val['weight'])
    result={}
    for view in range(2):
        choose=val['view']==view
        result[str(view)]=paired_scores({k:v[choose] for k,v in scores.items()},val['episode'][choose],val['weight'][choose])
    choose=np.asarray([r['other'] is not None for r in val['rows']])
    different={}
    if choose.any():
        weaker=margin(q[choose],val['centers'][choose],3)
        alternative=split_scores(3,val['raw'][choose],val['shifted'][choose],fit,weaker,weaker)
        different=dict(cases=int(choose.sum()),episodes=len(set(val['episode'][choose])),
                       scores=paired_scores(alternative,val['episode'][choose],val['weight'][choose]))
    gate=primary['paired_against_combined']['geometry']
    test=dict(utc=now(),job=array,plan=p['identity_sha256'],coverage=p['coverage'],training_targets_only=True,
              original_clean_only=True,primary=primary,by_camera=result,other_object=different,
              qualify_temporal_alignment=bool(gate['difference']>=.03 and gate['episode95'][0]>0
                       and primary['paired_against_combined']['shifted']['episode95'][0]>0),
              sources={**train['hashes'],**val['hashes']},new_rollouts=0,policy_updates=0)
    output=BASE/'verified.json';assert not output.exists()
    np.savez(BASE/'clean_temporal_metric.npz',coefficients=fit)
    write(output,test)
    print(primary,different,flush=True)


if __name__=='__main__':
    run(sys.argv[1])
