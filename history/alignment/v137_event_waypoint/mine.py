"""Mine the next sustained gripper-switch waypoint from unmodified demos."""

from collections import Counter, defaultdict
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write
from v128_clean_motion_prior.retrieval import motion, pose, read_episode


BASE = Path(__file__).resolve().parent
OUT = BASE/'targets.json'
FIRST, LAST = 5000, 10000
HOLD, MIN_LEAD, MAX_LEAD = 4, 9, 64


def transitions(action):
    closed = action[:, 6] < .5
    assert np.isin(action[:, 6], (0.,1.)).all()
    changes = np.flatnonzero(closed[1:] != closed[:-1]) + 1
    return np.asarray([t for t in changes if t >= HOLD and t + HOLD <= len(closed)
                       and np.all(closed[t-HOLD:t] != closed[t]) and np.all(closed[t:t+HOLD] == closed[t])], dtype=np.int64)


def local_xyz(state, anchor, target):
    rotation = Rotation.from_rotvec(state[anchor,3:6])
    return rotation.inv().apply(state[target,:3] - state[anchor,:3])


def available(steps, anchor):
    i = np.searchsorted(steps, anchor, side='right')
    if i == len(steps):
        return None, 'no_future_switch'
    step = int(steps[i])
    if step-anchor<MIN_LEAD:
        return None, 'nearest_switch_too_close'
    if step-anchor>MAX_LEAD:
        return None, 'nearest_switch_too_far'
    return step, None


def checks():
    a=np.zeros((64,7),dtype=np.float32);a[:,6]=1.;a[6,6]=0.;a[14:31,6]=0.
    events=transitions(a)
    assert events.tolist()==[14,31] and available(events,5)==(14,None) and available(events,6)[1]=='nearest_switch_too_close'
    assert available(events,31)[1]=='no_future_switch'
    state=np.zeros((64,8));state[5,5]=np.pi/2;state[14,0]=1.
    assert np.allclose(local_xyz(state,5,14),[0.,-1.,0.])
    return {'one_step_glitch_excluded':True,'nearest_switch_not_skipped':True,
            'local_end_effector_coordinates_checked':True,'no_imputed_terminal_event':True}


def record(data, indices):
    specs = [data.spec(i) for i in indices]
    requested=defaultdict(list)
    for index,spec in zip(indices,specs,strict=True):
        requested[spec['episode_index']].append((index,spec['frame']))
    results=[]
    for episode in data.episodes:
        ep=episode['episode_index'];task=episode['task_index']
        state,actions=read_episode(data,episode)
        events=transitions(actions)
        for index,frame in requested[ep]:
            step,fail=available(events,frame)
            row=dict(index=index,episode_index=ep,frame=frame,task_index=task,split=data.split,
                     reason=fail,waypoint=None,delay=None,kind=None,observed=None)
            if step is not None:
                past=np.array([max(0,frame-4),max(0,frame-8)])
                now_index=np.full(2,frame)
                observed=np.r_[pose(state[frame:frame+1])[0],motion(state[now_index],state[past]).ravel(),
                               frame>=4,frame>=8,np.eye(10)[task]]
                row.update(waypoint=local_xyz(state,frame,step).tolist(),delay=step-frame,
                           kind='close' if actions[step,6]<.5 else 'open',observed=observed.tolist(),
                           absolute_event_xyz=state[step,:3].tolist())
            results.append(row)
    assert len(results)==len(specs) and {r['episode_index'] for r in results}==set(requested)
    return sorted(results,key=lambda row:row['index'])


def support(rows):
    valid=[r for r in rows if r['waypoint'] is not None]
    return dict(windows=len(rows),eligible=len(valid),eligible_episodes=len({r['episode_index'] for r in valid}),
                all_episodes=len({r['episode_index'] for r in rows}), by_kind=Counter(r['kind'] for r in valid),
                by_task=Counter(r['task_index'] for r in valid),missing=Counter(r['reason'] for r in rows if r['reason']),
                median_lead=float(np.median([r['delay'] for r in valid])),
                median_xyz_distance=float(np.median([np.linalg.norm(r['waypoint']) for r in valid])))


def fit(train, y, test):
    mean=train.mean(axis=0)
    scale=np.maximum(train.std(axis=0),.015)
    x=np.column_stack((np.ones(len(train)),(train-mean)/scale))
    z=np.column_stack((np.ones(len(test)),(test-mean)/scale))
    n,d=x.shape
    penalty=np.eye(d)*.08
    penalty[0,0]=0.
    return z@np.linalg.solve(x.T@x/n+penalty,x.T@y/n)


def measure(pred, truth, rows):
    errors=np.linalg.norm(pred-truth,axis=1)
    by_episode={}
    for row,error in zip(rows,errors,strict=True):
        by_episode.setdefault(row['episode_index'],[]).append(float(error))
    kind={k:float(np.mean([e for r,e in zip(rows,errors,strict=True) if r['kind']==k])) for k in ('open','close') if any(r['kind']==k for r in rows)}
    return dict(mean_endpoint_error=float(errors.mean()),median_endpoint_error=float(np.median(errors)),
                mean_per_episode=float(np.mean([np.mean(v) for v in by_episode.values()])),
                fraction_within_0p02=float((errors<.02).mean()),by_kind=kind,errors=errors.tolist())


def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not OUT.exists()
    test=checks()
    train=record(Windows('train'),range(FIRST,LAST))
    val=record(Windows('validation'),range(142))
    assert not {r['episode_index'] for r in train}&{r['episode_index'] for r in val}
    train_support=support(train);val_support=support(val)
    assert train_support['all_episodes']==308 and val_support['all_episodes']==71
    # Balance visual feature extraction over demonstrations, without using
    # target direction or position to select rows.
    chosen=defaultdict(set)
    reduced=[]
    for row in sorted((r for r in train if r['waypoint'] is not None),
                      key=lambda r:digest(['v137_fit',r['episode_index'],r['frame']])):
        frames=chosen[row['episode_index']]
        if len(frames)<2 and row['frame'] not in frames:
            frames.add(row['frame']);reduced.append(row)
    usable=[r for r in val if r['waypoint'] is not None]
    x,y,z,v=[np.asarray([r[key] for r in rows]) for rows,key in
             ((reduced,'observed'),(reduced,'waypoint'),(usable,'observed'),(usable,'waypoint'))]
    naive=np.mean(y,axis=0)*np.ones_like(v)
    baseline={'train_mean':measure(naive,v,usable),'pose_task_history':measure(fit(x,y,z),v,usable)}
    proof=dict(utc=now(),job=os.environ['SLURM_JOB_ID'],status='clean_waypoint_targets_and_pose_baseline',
              labels='EEF displacement in current tool frame to the logged onset of the next sustained open or close command',
              training_source='unmodified clean LIBERO-10 trajectories only', tests=test, Plus_access=False,
              input_uses_future_pose=False, diagnostic_is_not_rollout=True, train=support(train),validation=support(val),
              source_hashes={str(path):sha(path) for path in (Path(__file__),ROOT/'dataset_split_v3.json',ROOT/'alignment/v6/data.py',
                                                            ROOT/'alignment/v128_clean_motion_prior/retrieval.py')},
              probe_train=sorted(reduced,key=lambda r:r['index']),probe_validation=usable,full_train=train,full_validation=val,
              cpu_baseline=baseline)
    proof['identity_sha256']=digest(proof)
    write(OUT,proof)
    print(train_support,val_support,{k:round(v['mean_endpoint_error'],5) for k,v in baseline.items()},flush=True)


if __name__=='__main__':
    run()
