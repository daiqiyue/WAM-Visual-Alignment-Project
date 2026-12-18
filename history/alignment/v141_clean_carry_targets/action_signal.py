"""Test action association of the clean carry labels with an oracle label reveal."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from v6.data import Windows
from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v128_clean_motion_prior.retrieval import read_episode
from v137_event_waypoint.mine import fit
from v141_clean_carry_targets.pose_probe import BASE, LABEL, input_vector


ARMS=('observed_pose_task_elapsed','oracle_carry','oracle_lift_and_aperture')


def commands(rows, split):
    dataset=Windows(split)
    grouping=defaultdict(list)
    for index,row in enumerate(rows):
        assert row['split']==split
        grouping[row['episode']].append((index,row))
    action=np.empty((len(rows),8,6))
    covered=set()
    for episode in dataset.episodes:
        key=episode['episode_index']
        if key not in grouping:continue
        _, original=read_episode(dataset,episode)
        covered.add(key)
        for index,row in grouping[key]:
            start=row['anchor']
            assert row['close_step']-start==8
            assert np.all(original[start:start+8,6]>.5)
            action[index]=original[start:start+8,:6]
    assert covered==set(grouping) and np.isfinite(action).all()
    return action


def supervision(rows,name):
    if name==ARMS[1]:return np.asarray([r['large_lift_and_retained_aperture'] for r in rows],float)[:,None]
    assert name==ARMS[2]
    return np.asarray([[r['lift_metres'],r['settled_aperture']] for r in rows])


def run():
    lab=read(LABEL)
    assert lab['clean_only'] and not lab['Plus_data_read'] and lab['episodes']['disjoint']
    train,val=(lab['per_event'][key] for key in ('train','validation'))
    x,z=(input_vector(rows,'task_elapsed_pose') for rows in (train,val))
    target,validation=(commands(rows,split) for rows,split in ((train,'train'),(val,'validation')))
    preds={}
    labels=np.asarray([r['large_lift_and_retained_aperture'] for r in val])
    episode=np.asarray([r['episode'] for r in val]); ids=np.unique(episode)
    rng=np.random.default_rng(141)
    draw=rng.integers(len(ids),size=(10000,len(ids)))
    for name in ARMS:
        obs,held=(x,z) if name==ARMS[0] else (np.column_stack((x,supervision(train,name))),np.column_stack((z,supervision(val,name))))
        preds[name]=np.abs(fit(obs,target.reshape(-1,48),held).reshape(-1,8,6)-validation)
    metrics={}; children={};
    for name, arr in preds.items():
        each={k:v for k,v in [('all',arr.mean(axis=(1,2))),('first4',arr[:,:4].mean(axis=(1,2))),
                                ('translation',arr[:,:,:3].mean(axis=(1,2))),('rotation',arr[:,:,3:].mean(axis=(1,2)))]}
        if name==ARMS[0]:children=each
        report={}
        for metric, errors in each.items():
            delta=errors-children[metric]
            by_episode=np.asarray([delta[episode==i].mean() for i in ids]);interval=np.quantile(by_episode[draw].mean(axis=1),[.025,.975]).tolist()
            report[metric]=dict(MAE=float(errors.mean()),paired_episodes_better=int((by_episode<0).sum()),
                                paired_episode_mean=float(by_episode.mean()),episode_bootstrap_descriptive_95=interval,
                                positive_MAE=float(errors[labels].mean()),negative_MAE=float(errors[~labels].mean()),per_event=errors.tolist())
        metrics[name]=report
    out=BASE/'clean_action_signal.json';assert not out.exists()
    write(out,dict(utc=now(),status='clean_oracle_action_association_measured',source={str(p):sha(p) for p in (LABEL,Path(__file__))},
                   future_values_only_revealed_for_diagnostic_upper_bound=True,fit_and_validation_from_original_clean=True,
                   no_Plus_read=True,training_events=len(train),validation_events=len(val),validation_episodes=len(ids),
                   label_source='Known future labels revealed only to these standalone regressions; a real policy cannot access them.',
                   metrics=metrics,index=[[r['episode'],r['anchor']] for r in val],new_policy_updates=0,new_rollouts=0))
    print({k:{m:{v:t for v,t in vals.items() if v!='per_event'} for m,vals in row.items()} for k,row in metrics.items()},flush=True)


if __name__=='__main__':
    run()
