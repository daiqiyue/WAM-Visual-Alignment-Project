"""Measure geometry-only localization and oracle action association on original clean data."""

from pathlib import Path

import numpy as np

from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v137_event_waypoint.mine import fit
from v141_clean_carry_targets.action_signal import commands
from v141_clean_carry_targets.pose_probe import input_vector, LABEL
from v142_projected_grasp.camera_geometry import BASE


GEOM=BASE/'completed.json'


def joined(original, geometry, split):
    events={(r['episode'],r['anchor']):r for r in original['per_event'][split]}
    rows, locs, grip=[],[],[]
    for point in geometry['rows'][split]:
        at=point['projections']['wrist']
        if not at['close_grip']['in_geometric_frustum']:
            continue
        a=events[point['episode'],point['anchor']]
        assert a['task']==point['task'] and a['close_step']==point['close'] and a['split']==split
        rows.append(a)
        locs.append(at['close_grip']['xy']);grip.append(at['current_grip']['xy'])
    assert len(rows)==len(geometry['rows'][split])-(4 if split=='train' else 0)
    return rows,np.asarray(locs),np.asarray(grip)


def summarize_location(estimates, observed):
    error=7*np.linalg.norm(estimates-observed,axis=1)
    return dict(mean_error_tokens=float(error.mean()),median_error_tokens=float(np.median(error)),
                within_one_token=int((error<=1).sum()), rows=error.tolist())


def summarize_action(estimate,truth,episode,baseline):
    errors=np.abs(estimate-truth).reshape(-1,8,6)
    current={'full':errors.mean(axis=(1,2)), 'prefix4':errors[:,:4].mean(axis=(1,2))}
    summary={}
    ids=np.unique(episode); rng=np.random.default_rng(142); indices=rng.integers(0,len(ids),(10000,len(ids)))
    for k,e in current.items():
        delta=e-(baseline[k] if baseline is not None else e)
        paired=np.array([delta[episode==key].mean() for key in ids])
        summary[k]=dict(MAE=float(e.mean()),pair_differences=float(paired.mean()),improved_episodes=int((paired<0).sum()),
                        descriptive_95=np.quantile(paired[indices].mean(axis=1),[.025,.975]).tolist(),per_event=e.tolist())
    return current,summary


def main():
    source,labels=read(GEOM),read(LABEL)
    assert source['used_original_clean_proprio_only'] and not source['used_Plus'] and not labels['Plus_data_read']
    train,valid=(joined(labels,source,s) for s in ('train','validation'))
    x,y,_=train; z,v,repeated=valid
    assert not {r['episode'] for r in x}&{r['episode'] for r in z}
    pose_train,pose_val=(input_vector(r,'task_elapsed_pose') for r in (x,z))
    prediction=fit(pose_train,y,pose_val).clip(-1,1)
    locations=dict(repeat_current_end_effector=summarize_location(repeated,v),task_elapsed_pose=summarize_location(prediction,v))
    train_act,val_act=(commands(rows,split).reshape(-1,48) for rows,split in ((x,'train'),(z,'validation')))
    episodes=np.array([r['episode'] for r in z])
    base,base_summary=summarize_action(fit(pose_train,train_act,pose_val),val_act,episodes,None)
    _,oracle=summarize_action(fit(np.column_stack((pose_train,y)),train_act,np.column_stack((pose_val,v))),val_act,episodes,base)
    out=BASE/'pose_action_control.json'; assert not out.exists()
    write(out,dict(utc=now(),status='clean_only_pose_and_oracle_controls_complete',train_events=len(x),held_events=len(z),
                   train_episodes=len({r['episode'] for r in x}),validation_episodes=len(np.unique(episodes)),
                   position_coordinates='raw ideal wrist camera coordinates, sign-invariant for distance',
                   locations=locations,action=dict(pose_only=base_summary,oracle_actual_future_xy=oracle),
                   note='The action oracle reveals actual future xy only for comparison; this is not a deployable input.',
                   split_episodes_disjoint=True,new_policy_updates=0,new_rollouts=0,read_Plus=False,
                   sources={str(p):sha(p) for p in (GEOM,LABEL,Path(__file__))},index=[[r['episode'],r['anchor']] for r in z]))
    print({n:{k:v for k,v in x.items() if k!='rows'} for n,x in locations.items()},flush=True)
    print({n:{k:{a:b for a,b in m.items() if a!='per_event'} for k,m in x.items()} for n,x in [('pose',base_summary),('oracle',oracle)]},flush=True)


if __name__=='__main__':
    main()
