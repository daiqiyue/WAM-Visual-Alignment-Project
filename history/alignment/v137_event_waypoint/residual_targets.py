"""Build visual supervision after subtracting an episode-isolated pose prior."""

from collections import Counter
import os
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read

from .mine import BASE, FIRST, LAST, OUT, fit


DATA=BASE/'pose_residual_targets.npz'
RECEIPT=BASE/'pose_residual_targets.json'
FOLDS=5


def rows_as_arrays(rows):
    valid=np.asarray([row['waypoint'] is not None for row in rows])
    observed=np.asarray([row['observed'] for row in rows if row['observed'] is not None])
    values=np.asarray([row['waypoint'] for row in rows if row['waypoint'] is not None])
    episodes=np.asarray([row['episode_index'] for row in rows])
    assert len(observed)==len(values)==valid.sum() and np.isfinite(observed).all() and np.isfinite(values).all()
    return observed,values,valid,episodes


def estimates(train, val):
    x,y,valid,episodes=rows_as_arrays(train)
    z,v,valid_val,eps_val=rows_as_arrays(val)
    assert not set(episodes)&set(eps_val)
    # All windows and repeated windows of one demonstration use one fold.
    folds=np.asarray([int(digest(['v137_pose_holdout_fold',int(e)])[:12],16)%FOLDS for e in episodes])
    selected_folds=folds[valid]
    output=np.empty_like(y)
    distinct={}
    for fold in range(FOLDS):
        query=selected_folds==fold; reference=~query
        assert query.any() and not set(episodes[valid][query])&set(episodes[valid][reference])
        output[query]=fit(x[reference],y[reference],x[query])
        distinct[fold]=dict(excluded_episodes=len(set(episodes[valid][query])), windows=int(query.sum()))
    output_val=fit(x,y,z)
    targets=np.zeros((len(train),3),dtype=np.float32)
    targets[valid]=(y-output).astype(np.float32)
    targets_val=np.zeros((len(val),3),dtype=np.float32)
    targets_val[valid_val]=(v-output_val).astype(np.float32)
    scale=np.sqrt(np.mean(targets[valid].astype(np.float64)**2,axis=0))
    assert (scale>.005).all()
    return dict(train=targets,validation=targets_val,train_mask=valid,validation_mask=valid_val,
                train_folds=folds,scale=scale.astype(np.float32)), distinct


def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not RECEIPT.exists() and not DATA.exists()
    source=read(OUT)
    assert source['identity_sha256']==digest({k:v for k,v in source.items() if k!='identity_sha256'})
    assert not source['Plus_access']
    train,val=(source[f'full_{s}'] for s in ('train','validation'))
    assert [r['index'] for r in train]==list(range(FIRST,LAST)) and [r['index'] for r in val]==list(range(142))
    values,folds=estimates(train,val)
    temp=DATA.with_suffix('.tmp.npz');assert not temp.exists()
    np.savez_compressed(temp,**values)
    with np.load(temp,allow_pickle=False) as check:
        assert all(np.array_equal(check[key],value) for key,value in values.items())
    temp.replace(DATA)
    errors={}
    for split in ('train','validation'):
        active=values[f'{split}_mask'];dist=np.linalg.norm(values[split][active],axis=1)
        errors[split]=dict(valid=int(active.sum()),mean_pose_prior_EPE=float(dist.mean()),median_pose_prior_EPE=float(np.median(dist)))
    receipt=dict(utc=now(),job=os.environ['SLURM_JOB_ID'],targets_sha256=sha(OUT),array_sha256=sha(DATA),
                 protocol='Fit on the other four groups for each training demonstration, all clean train groups for validation.',
                 train_episode_folds=folds,clean_train_only=True,actual_future_only_in_label=True,errors=errors,scale=values['scale'].tolist(),
                 prepared_only=True,policy_updates=0,Plus_frames=0)
    receipt['identity_sha256']=digest(receipt)
    write(RECEIPT,receipt)
    print(errors,folds,flush=True)


if __name__=='__main__':
    run()
