"""Measure the association of the clean waypoint target with expert actions."""

import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from v6.data import Windows
from v33.common import digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v128_clean_motion_prior.retrieval import read_episode

from .mine import BASE, OUT, fit


DEST=BASE/'clean_waypoint_action_signal.json'
ARMS=('pose_task_history','plus_waypoint','plus_waypoint_and_event_type_delay')


def inputs(data, rows):
    map_episode={r['episode_index']:r for r in data.episodes}
    episode_data={}
    x, extra, event, y = [], [], [], []
    lo,hi=(np.asarray(data.stats[k]) for k in ('min','max'))
    apply=np.asarray(data.stats.get('mask',np.ones(7,dtype=bool)))
    for row in rows:
        assert row['split']==data.split and row['delay']>=9
        key=row['episode_index'];t=row['frame'];end=t+row['delay']
        if key not in episode_data:
            episode_data[key]=read_episode(data,map_episode[key])
        states, actions=episode_data[key]
        assert t+8<=end<len(states)
        recent=actions[t:t+8]
        normalized=np.where(apply,2*(recent-lo)/np.maximum(hi-lo,1e-6)-1,recent)
        x.append(row['observed']);extra.append(row['waypoint'])
        event.append([row['delay']/64., row['kind']=='close']);y.append(normalized[:,:6].ravel())
    return tuple(np.asarray(v) for v in (x,extra,event,y))


def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not DEST.exists()
    source=read(OUT)
    assert source['identity_sha256']==digest({k:v for k,v in source.items() if k!='identity_sha256'})
    assert not source['Plus_access']
    a,b=(source[f'probe_{name}'] for name in ('train','validation'))
    assert not {r['episode_index'] for r in a}&{r['episode_index'] for r in b}
    train,val=(inputs(Windows(split),rows) for split,rows in (('train',a),('validation',b)))
    metrics={}
    for i,arm in enumerate(ARMS,1):
        x,z=(np.column_stack(v[:i]) for v in (train,val))
        estimate=fit(x,train[-1],z)
        err=np.abs(estimate-val[-1]).reshape(len(b),8,6)
        metrics[arm]=dict(continuous_MAE=float(err.mean()),first4_continuous_MAE=float(err[:,:4].mean()),
                          translational_command_MAE=float(err[:,:,:3].mean()),window_MAE=err.mean((1,2)).tolist())
    change=np.asarray(metrics[ARMS[1]]['window_MAE'])-np.asarray(metrics[ARMS[0]]['window_MAE'])
    by_episode=defaultdict(list)
    for row,value in zip(b,change,strict=True):
        by_episode[row['episode_index']].append(value)
    units=np.array([np.mean(x) for x in by_episode.values()]);n=len(units)
    draws=np.random.default_rng(137).integers(n,size=(10000,n))
    comparison=dict(delta=float(units.mean()),lower_error_episodes=int((units<0).sum()),episodes=n,
                    bootstrap_95=np.quantile(units[draws].mean(axis=1),[.025,.975]).tolist())
    write(DEST,dict(utc=now(),job=os.environ['SLURM_JOB_ID'],source_sha256=sha(OUT),script_sha256=sha(__file__),
         train_windows=len(a),validation_windows=len(b),scope='clean demonstration association using recorded future state, not policy input or rollout',
         metrics=metrics,waypoint_vs_pose=comparison,Plus_frames=0,new_updates=0))
    print({arm:vals['continuous_MAE'] for arm,vals in metrics.items()},comparison,flush=True)


if __name__=='__main__':
    run()
