"""Compute task and robot-state baselines for the clean carry proxy."""


import numpy as np
from scipy.stats import rankdata

from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v137_event_waypoint.mine import fit
from v141_clean_carry_targets.mine import BASE


LABEL = BASE/'completed.json'
PROOF = BASE/'pose_probe.json'
BASELINES = ('task','task_elapsed','task_elapsed_pose')


def input_vector(rows, name):
    task = np.eye(10)[[r['task'] for r in rows]]
    if name == 'task':
        return task
    timestamps = np.asarray([r['anchor'] for r in rows],dtype=float)
    elapsed = (timestamps / (timestamps + 64.))[:,None]
    if name == 'task_elapsed':
        return np.column_stack((task,elapsed))
    assert name=='task_elapsed_pose'
    state = np.asarray([r['observed_state_and_pose_change'] for r in rows])
    return np.column_stack((task,elapsed,state))


def contrast(rows, estimates, pairs):
    assert len(rows)==len(estimates) and np.isfinite(estimates).all()
    labels = np.asarray([r['large_lift_and_retained_aperture'] for r in rows],dtype=bool)
    predicted = estimates>=.5
    ranked = rankdata(estimates,method='average')
    positive, negative = int(labels.sum()),int((~labels).sum())
    auc = (ranked[labels].sum()-positive*(positive+1)/2)/(positive*negative)
    indexed={(r['episode'],r['anchor']):score for r,score in zip(rows,estimates,strict=True)}
    differences=[]
    for r in pairs:
        left=(r['positive_episode'],r['positive_anchor']); right=(r['negative_episode'],r['negative_anchor'])
        differences.append(float(indexed[left]-indexed[right]))
    return dict(accuracy=float((predicted==labels).mean()),AUROC=float(auc),
                balanced_accuracy=float(.5*((predicted[labels]).mean()+(~predicted[~labels]).mean())),
                matched_pair_wins=sum(x>0 for x in differences),matched_pair_ties=sum(x==0 for x in differences),
                matched_pair_losses=sum(x<0 for x in differences),matched_pair_count=len(differences),
                heldout_pose_scores=estimates.tolist())


def main():
    x = read(LABEL)
    assert x['clean_only'] and not x['Plus_data_read'] and x['no_policy_updates']
    train,val = (x['per_event'][split] for split in ('train','validation'))
    assert not {r['episode'] for r in val}&{r['episode'] for r in train}
    y=np.asarray([r['large_lift_and_retained_aperture'] for r in train],dtype=float)
    held_pairs=x['metrics']['validation']['nearest_opposite_pairs']
    out={}
    for name in BASELINES:
        estimate=fit(input_vector(train,name),y,input_vector(val,name))
        out[name]=contrast(val,estimate,held_pairs)
    assert not PROOF.exists()
    write(PROOF,dict(utc=now(),source_sha256=sha(LABEL),validation_events=len(val),validation_episodes=71,training_events=len(train),
                     clean_only=True,observed_elapsed_without_future_length=True,source_code_sha256=sha(__file__),
                     metrics=out,no_policy_updates=True))
    print({a:{k:v for k,v in scores.items() if k!='heldout_pose_scores'} for a,scores in out.items()},flush=True)


if __name__=='__main__':
    main()
