"""Fit a small clean time-to-loss baseline with explicit observation censoring."""
from collections import Counter,defaultdict
from pathlib import Path
import json

import numpy as np

from clean_censoring_probe import HERE, ARMS, checked_data, folds, read, write
from continue_native import filehash
from phase_supervision import collect,unpack

HORIZON=24
MODEL="observed_time_hazard"


def window(state,start):
    last=min(start+HORIZON,len(state))
    assert np.array_equal(state[start],[1,1,0])
    for j in range(start+1,last):
        qualified,truth,contact=state[j]
        tick=j-start
        if not qualified:
            return tick-1,None
        if not truth or contact:
            return tick,tick
    return last-start-1,None


def followups(records):
    keys={key(r) for r in records}
    outcome={}
    sources=None
    for episode,sources in collect(7734195,7734165):
        size=episode["sampled_frames"]
        for event in episode["events"]:
            goal=tuple(event["goal"])
            state=unpack(event["runs"],size)
            for point in range(0,size,8):
                k=(episode["task"],episode["episode"],point,goal)
                if k in keys:
                    outcome[k]=window(state,point)
    assert keys==outcome.keys()
    for r in records:
        observed,loss=outcome[key(r)]
        comparable=(False if loss is not None else True if observed==HORIZON-1 else None)
        assert comparable is r["persistence"]["24"]
    return outcome,sources


def key(row):
    return row["task"],row["episode"],row["original_observation_index"],tuple(row["goal"])


def tick_features(ticks):
    return np.eye(3)[np.digitize(ticks,(2,8))]


def fit_predict(records,X,windows):
    from sklearn.linear_model import LogisticRegression

    episodes=np.array([r["episode"] for r in records])
    assignment=folds(records)
    partition=np.array([assignment[e] for e in episodes])
    output={}
    for fold in range(5):
        train=partition!=fold
        test=[i for i,r in enumerate(records) if partition[i]==fold and r["persistence"]["24"] is not None]
        count=Counter(episodes[train])
        w=np.array([1/count[e] if e in count else 0 for e in episodes])
        center=np.average(X[train],axis=0,weights=w[train])
        scale=np.sqrt(np.average((X[train]-center)**2,axis=0,weights=w[train]))
        Z=(X-center)/np.where(scale<1e-6,1,scale)
        values=[]
        labels=[]
        weights=[]
        for i,r in enumerate(records):
            if not train[i]:
                continue
            duration,event=windows[key(r)]
            if duration==0:
                continue
            ticks=np.arange(1,duration+1)
            values.append(np.c_[np.repeat(Z[i][None],duration,axis=0),tick_features(ticks)])
            labels.extend(t==event for t in ticks)
            weights.extend([w[i]]*duration)
        normalized=np.array(weights)
        normalized*=w[train].sum()/normalized.sum()
        predictor=LogisticRegression(C=.25,solver="lbfgs",max_iter=1000,random_state=7)
        predictor.fit(np.concatenate(values),np.array(labels),sample_weight=normalized)
        grid=tick_features(np.arange(1,HORIZON))
        for i in test:
            assert episodes[i] not in count
            trial=np.c_[np.repeat(Z[i][None],len(grid),axis=0),grid]
            hazard=predictor.predict_proba(trial)[:,1]
            output[key(records[i])]=float(np.prod(1-hazard))
    return output


def compare(old,estimates):
    from sklearn.metrics import average_precision_score

    known={ (r["task"],r["episode"],r["t"],tuple(r["goal"])):r for r in old["rows"]}
    assert set(known)==set(estimates)
    ordered=[*known]
    truth=np.array([int(known[k]["kept"]) for k in ordered])
    episodes=np.array([k[1] for k in ordered])
    groups=Counter(episodes)
    w=np.array([1/groups[e] for e in episodes])
    metrics={}
    for name in (*ARMS,MODEL):
        score=np.clip([estimates[k] if name==MODEL else known[k]["score"][name] for k in ordered],1e-8,1-1e-8)
        metrics[name]=dict(brier=float(np.average((truth-score)**2,weights=w)),
                           log_loss=float(np.average(-truth*np.log(score)-(1-truth)*np.log1p(-score),weights=w)),
                           mean_predicted=float(np.average(score,weights=w)),
                           average_precision_observed_losses=float(average_precision_score(1-truth,1-score,sample_weight=w)),
                           mean_when_observed_loss=float(np.average(score[truth==0],weights=w[truth==0])))
    return metrics


def run():
    previous=HERE/"clean_censoring_probe_verified.json"
    old=read(previous)
    records,X,assets=checked_data()
    outcome,sources=followups(records)
    estimates=fit_predict(records,X,outcome)
    results=compare(old,estimates)
    exposures=Counter("observed_loss" if e else "through_horizon" if d==HORIZON-1 else "censored" for d,e in outcome.values())
    write(HERE/"clean_survival_probe_verified.json",dict(
        original_probe=filehash(previous),raw_sources=sources,feature_assets=assets,
        results=results,observable_eval_cases=len(estimates),exposure_counts=dict(exposures),
        head_type="pose and role logistic hazard with three time bins",
        training_policy_updates=0,plus_training_inputs=0,protected_cases_read=0,
        predictions=[dict(task=k[0],episode=k[1],time=k[2],goal=k[3],score=v) for k,v in estimates.items()]))
    print(json.dumps(results,indent=2))
    print(dict(exposures))


if __name__=="__main__":
    run()
