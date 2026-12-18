"""Measure clean demo action information in track labels with fixed controls."""

from collections import defaultdict
import os
from pathlib import Path

import numpy as np
import pandas as pd

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read

from .mine import BASE, GRID, OFFSETS, TARGETS


OUTPUT = BASE/'clean_track_action_signal.json'
ARMS = {'pose_task_and_support': (0,1), 'plus_common_warp': (0,1,2), 'plus_local_motion': (0,1,3),
        'plus_common_and_local': (0,1,2,3)}


def tables(rows, data):
    by_episode=defaultdict(list)
    for row in rows:
        by_episode[row['episode_index']].append(row)
    supported={e['episode_index']:e for e in data.episodes}
    assert set(by_episode)==set(supported)
    lo, hi=(np.asarray(data.stats[i]) for i in ('min','max'))
    action_mask=np.asarray(data.stats.get('mask',np.ones(7,dtype=bool)))
    points, outputs, episodes = [], [], []
    for episode, requested in sorted(by_episode.items()):
        frame_table=pd.read_parquet(data.root/'data/chunk-000'/f'episode_{episode:06d}.parquet', columns=['action','observation.state'])
        assert len(frame_table)==supported[episode]['length']
        for r in requested:
            t=r['frame'];task=r['task_index']
            assert r['split']==data.split and task==supported[episode]['task_index'] and t+7<len(frame_table)
            proprio=np.asarray(frame_table.iloc[t]['observation.state'])
            base=np.r_[np.sin(proprio),np.cos(proprio),np.eye(10)[task],t/(len(frame_table)-1)]
            labels=[r['labels'][str(offset)]['value'] for offset in OFFSETS]
            binary=np.concatenate([np.asarray(a['support'])>0 if a else np.zeros(GRID**2) for a in labels])
            global_flow=np.concatenate([np.asarray(a['global_flow']).ravel() if a else np.zeros(GRID**2*2) for a in labels])
            residual=np.concatenate([np.asarray(a['residual']).ravel() if a else np.zeros(GRID**2*2) for a in labels])
            points.append((base,binary,global_flow,residual))
            action=np.stack(frame_table.iloc[t:t+8]['action'].to_numpy())
            action=np.where(action_mask,2*(action-lo)/np.maximum(hi-lo,1e-6)-1,action)
            outputs.append(action[:,:6].flatten())
            episodes.append(episode)
    return [np.stack(v) for v in zip(*points,strict=True)], np.stack(outputs), np.asarray(episodes)


def ridge(train, y, test):
    # Identical train-only transform and regularization for every arm.
    mean=train.mean(axis=0)
    scale=np.maximum(train.std(axis=0),.05)
    x=np.column_stack([np.ones(len(train)),(train-mean)/scale])
    z=np.column_stack([np.ones(len(test)),(test-mean)/scale])
    n, d=x.shape
    penalty=np.eye(d)*.10
    penalty[0,0]=0.
    weights=np.linalg.solve(x.T@x/n+penalty,x.T@y/n)
    return z@weights


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not OUTPUT.exists()
    targets=read(TARGETS)
    assert targets['identity_sha256']==digest({k:v for k,v in targets.items() if k!='identity_sha256'})
    assert targets['clean_only'] and all(sha(p)==h for p,h in targets['sources'].items())
    tr,y_tr,ep_train=tables(targets['dataset']['train'],Windows('train'))
    va,y_val,ep_val=tables(targets['dataset']['validation'],Windows('validation'))
    assert (len(y_tr),len(y_val))==(924,142) and len(np.unique(ep_train))==308 and len(np.unique(ep_val))==71
    assert not set(ep_train)&set(ep_val)
    metrics={}
    for name,indices in ARMS.items():
        train,test=(np.concatenate([features[i] for i in indices],axis=1) for features in (tr,va))
        predict=ridge(train,y_tr,test)
        err=np.abs(predict-y_val).reshape(len(y_val),8,6)
        rows=[float(v) for v in err.mean((1,2))]
        metrics[name]=dict(action_MAE=float(err.mean()), first4_MAE=float(err[:,:4].mean()),windows=rows)
    before=np.asarray(metrics['plus_common_warp']['windows']);after=np.asarray(metrics['plus_common_and_local']['windows'])
    unique=np.unique(ep_val)
    delta=np.asarray([(after[ep_val==e]-before[ep_val==e]).mean() for e in unique])
    positions=np.random.default_rng(136).integers(len(unique),size=(10000,len(unique)))
    ci=np.quantile(delta[positions].mean(axis=1),[.025,.975])
    result=dict(utc=now(),job=os.environ['SLURM_JOB_ID'],train_windows=len(y_tr),validation_windows=len(y_val),
        sources={str(p):sha(p) for p in (Path(__file__), TARGETS, ROOT/'dataset_split_v3.json')},
        scope='Clean teacher information diagnostic, future track labels are not deployable inputs, no policy updates or rollout',
        common_vs_common_plus_local=dict(equal_episode_MAE_delta=float(delta.mean()),episode_bootstrap_95=ci.tolist(),
            episodes_with_improved_MAE=int((delta<0).sum())),metrics=metrics)
    write(OUTPUT,result)
    print({name:(p['action_MAE'],p['first4_MAE']) for name,p in metrics.items()},result['common_vs_common_plus_local'],flush=True)


if __name__=='__main__':
    main()
