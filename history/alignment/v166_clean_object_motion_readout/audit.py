"""Independently summarize frozen readout motion error by original episode."""

from collections import defaultdict
from math import dist
from random import Random
from statistics import mean
import sys

from v33.common import now, sha, write
from .probe import BASE, GROUPS, MODELS, PLAN, read, slurm_done


def auc(pairs):
    positive=[pred for pred,move in pairs if move]
    negative=[pred for pred,move in pairs if not move]
    if not positive or not negative:
        return None
    return sum((p>n)+.5*(p==n) for p in positive for n in negative)/(len(positive)*len(negative))


def interval(deltas):
    if len(deltas)<2:
        return None
    rng=Random(166)
    estimates=sorted(mean(rng.choices(deltas,k=len(deltas))) for _ in range(10_000))
    return [estimates[250],estimates[9749]]


def run(job):
    slurm_done(job)
    p=read(PLAN); folder=BASE/f'GPU_{job}'; input_path=folder/'completed.json'
    if not input_path.exists():
        assert (folder/'insufficient.json').exists()
        result=dict(job=job,utc=now(),status='insufficient_labels',source=sha(folder/'insufficient.json'))
    else:
        evidence=read(input_path)
        assert evidence['plan']==p['identity_sha256'] and evidence['no_policy_updates'] and evidence['teacher_absent']
        known={r['object'] for r in p['rows']['train']}
        rows=[r for r in p['rows']['validation'] if r['object'] in known]
        assert rows==evidence['validation'] and evidence['new_rollouts']==0
        errors=defaultdict(dict); by_group={}
        for group in ('all',*GROUPS):
            by_group[group]={}
            selected=[i for i,row in enumerate(rows) if group=='all' or row['group']==group]
            for name in MODELS:
                prediction=evidence['models'][name]
                assert len(prediction)==len(evidence['truth'])==len(rows)
                move,still=defaultdict(list),defaultdict(list)
                pairs=[]
                for i in selected:
                    actual=evidence['truth'][i]; assert bool(actual[3])==rows[i]['moves']
                    episode=rows[i]['window']['episode_index']
                    forecast=prediction[i];assert len(forecast)==len(actual)==4
                    (move if actual[3] else still)[episode].append(dist(actual[:3],forecast[:3]))
                    pairs.append((forecast[3],bool(actual[3])))
                moved={k:mean(v) for k,v in move.items()}
                errors[group][name]=moved
                by_group[group][name]=dict(windows=len(selected),moving_episodes=len(move),still_episodes=len(still),
                    moving_error_m=mean(moved.values()) if moved else None,
                    still_error_m=mean(mean(v) for v in still.values()) if still else None, motion_auc=auc(pairs))
            reference=errors[group]['pose_task']
            for name in MODELS[1:]:
                deltas=[v-reference[k] for k,v in errors[group][name].items()]
                by_group[group][name]['moving_delta_vs_pose_m']=mean(deltas) if deltas else None
                by_group[group][name]['paired_episode_description_95_m']=interval(deltas)
        result=dict(job=job,utc=now(),status='verified_frozen_current_readout',metrics=by_group,source=sha(input_path),
                    training_updates=0,scored_rollouts=0)
    output=BASE/'verified.json'
    assert not output.exists()
    write(output,result)
    print(result.get('metrics',result['status']),flush=True)


if __name__=='__main__':
    run(sys.argv[1])
