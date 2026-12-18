"""Fit on original clean demonstrations and score finger-contact locations on held-out ones."""

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from v33.common import digest,now,sha,write
from v166_clean_object_motion_readout.probe import slurm_done
from v182_joint_object_localization.probe import ridge,predict
from v204_local_foreground_alignment.fit import weight_by_episode

from .probe import BASE,DIM,checked,read
from .spatial import compare as spatial_compare


def load(artifact,rows):
    assert artifact['rows']==digest(rows) and sha(artifact['path'])==artifact['sha256']
    with np.load(artifact['path'],allow_pickle=False) as x:
        result=dict(x)
    assert result['visual'].shape==result['shifted'].shape==(len(rows),DIM)
    assert result['dense'].shape==(len(rows),196,DIM)
    assert result['geometry'].ndim==2 and len(result['geometry'])==len(rows)
    result['labels']=np.array([r['left']+r['right'] for r in rows])
    result['episode']=np.array([r['episode'] for r in rows])
    assert all(np.isfinite(v).all() for v in result.values())
    return result


def scores(train,held):
    weight=weight_by_episode(train['episode'],np.ones(len(train['episode'])))
    x,y=train['geometry'],train['labels']
    n=np.unique(train['episode'])
    folds=np.searchsorted(n,train['episode'])%min(5,len(n))
    residual=np.empty_like(y)
    for part in sorted(set(folds)):
        m=folds==part
        residual[m]=y[m]-predict(x[m],ridge(x[~m],y[~m],weight[~m],.1))
    geo_fit=ridge(x,y,weight,.1)
    visual_fit=ridge(train['visual'],residual,weight,.25)
    g=predict(held['geometry'],geo_fit)
    raw=g+predict(held['visual'],visual_fit)
    shifted=g+predict(held['shifted'],visual_fit)
    return dict(geometry=g,geometry_and_visual=raw,shifted_visual=shifted),geo_fit,visual_fit


def summarize(scores,held,rows):
    y=held['labels'].reshape(-1,2,2)
    errors={a:256*np.linalg.norm(value.reshape(-1,2,2)-y,axis=-1) for a,value in scores.items()}
    baseline,signal=(errors[a].mean(axis=1) for a in ('geometry','geometry_and_visual'))
    daily=defaultdict(list)
    for i,ep in enumerate(held['episode']):
        daily[int(ep)].append(i)
    ep_scores={k:np.asarray([v[ids].mean(axis=0) for ids in daily.values()]) for k,v in errors.items()}
    gain=np.array([(signal[ids]-baseline[ids]).mean() for ids in daily.values()])
    samples=np.random.default_rng(213).integers(0,len(gain),size=(10000,len(gain)))
    return dict(pairs=len(rows),episodes=len(daily),mean_pixel_error_each_finger={k:v.mean(axis=0).tolist() for k,v in ep_scores.items()},
                paired_visual_minus_geometry_px=float(gain.mean()),paired_episode95=np.quantile(gain[samples].mean(axis=1),[.025,.975]).tolist(),
                examples=[dict(episode=e['episode'],task=e['task'],frame=e['frame'],object=e['object'],delay=e['event']-e['frame'],
                          error_px={name:values[i].tolist() for name,values in errors.items()}) for i,e in enumerate(rows)])


def run(job):
    slurm_done(job)
    p=checked()
    path=BASE/f'GPU_{job}'/'completed.json'
    receipt=read(path)
    assert receipt['plan']==p['identity_sha256'] and receipt['job']==job
    assert receipt['unchanged_native_model'] and receipt['original_clean_only'] and receipt['policy_updates']==receipt['new_rollouts']==0
    t,v=(load(receipt['assets'][k],p['records'][k]) for k in ('train','validation'))
    assert not set(t['episode']) & set(v['episode'])
    estimates,geo,vision=scores(t,v)
    result=summarize(estimates,v,p['records']['validation'])
    spatial=spatial_compare(t,v,p['records']['train'],p['records']['validation'])
    model=BASE/'contact_readout.npz'
    assert not model.exists()
    np.savez(model,**{f'geometry_{i}':m for i,m in enumerate(geo)},**{f'vision_{i}':m for i,m in enumerate(vision)})
    write(BASE/'verified.json',dict(utc=now(),plan=p['identity_sha256'],job=job,original_clean_only=True,coverage=p['coverage'],
                visual_forward_has_no_contact_labels=True, diagnostic_readouts_share_registered_object_mask=True,
                fit_sha256=sha(model),receipt_sha256=sha(path),scores=result, spatial_heatmap=spatial,
                new_rollouts=0,policy_updates=0))
    print({k:v for k,v in result.items() if k!='examples'},flush=True)
    print(spatial,flush=True)


if __name__=='__main__':
    run(sys.argv[1])
