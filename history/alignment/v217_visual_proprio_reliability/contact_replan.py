"""Re-fit the grasp-state readout at the policy's actual eight-step observation rate."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.special import expit

from v33.common import ROOT, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe

from . import contact_observability as probe


def replan_features(states, t, prior_close):
    current, previous, older=states[t],states[t-8],states[t-16]
    aperture=lambda state: state[6]-state[7]
    return [aperture(current),aperture(current)-aperture(previous),aperture(current)-aperture(older),
            abs(current[6]+current[7]),np.linalg.norm(current[:3]-previous[:3]),current[2]-previous[2],np.log1p(prior_close)]


def run():
    source=probe.BASE/"verified_contact_readout.json"
    old=probe.read(source)
    plan=probe.checked()
    jobs=probe.read(probe.BASE/"submission.json")
    assert observe(jobs["fit_cpu"])==("COMPLETED","0:0") and old["plan"]==plan["identity_sha256"]
    assert old["only_original_clean"] and old["policy_updates"]==old["scored_rollouts"]==0
    split=probe.read(ROOT/"dataset_split_v3.json")
    dataset=ROOT/"phase1/assets"/split["repo_id"]/"data/chunk-000"
    groups=defaultdict(list)
    for filename, fingerprint in old["source_sha256"].items():
        assert sha(filename)==fingerprint
        for row in probe.read(filename)["rows"]:
            if row["frame"]>=16 and row["frame"]%8==0:
                groups[row["episode"]].append(row)
    adjusted=[]
    for ep,rows in groups.items():
        table=pq.read_table(dataset/f"episode_{ep:06d}.parquet",columns=["observation.state","action"])
        states,actions=(np.asarray(table[name].to_pylist()) for name in ("observation.state","action"))
        assert states.shape==(len(actions),8) and np.isfinite(states).all() and np.isin(actions[:,6],(0,1)).all()
        for row in rows:
            t=row["frame"]
            opens=np.flatnonzero(actions[:t,6]==1)
            prior_close=t-1-int(opens[-1]) if len(opens) else t
            assert prior_close>=6 and np.isclose(np.log1p(prior_close),row["x"][-1])
            x8=replan_features(states,t,prior_close)
            assert np.isclose(x8[0],row["x"][0])
            adjusted.append(dict(row,replan=x8))
    train=[row for row in adjusted if row["split"]=="train"]
    held=[row for row in adjusted if row["split"]=="validation"]
    counts=Counter(row["episode"] for row in train)
    assert not counts.keys() & {row["episode"] for row in held}
    weights=np.asarray([1/counts[row["episode"]] for row in train])
    train_y,held_y=(np.asarray([row["held"] for row in part]) for part in (train,held))
    assert set(train_y)==set(held_y)=={0,1}
    features=(("aperture_only","x",1),("fine_history_reference","x",7),("replan_history","replan",7))
    results,scores={},{}
    for name,key,width in features:
        x,val=(np.asarray([row[key][:width] for row in part]) for part in (train,held))
        center=np.average(x,axis=0,weights=weights)
        scale=np.maximum(np.sqrt(np.average((x-center)**2,axis=0,weights=weights)),1e-6)
        param=probe.logistic((x-center)/scale,train_y,weights)
        prob=expit(((val-center)/scale)@param[1:]+param[0])
        scores[name]=prob
        results[name]=dict(**probe.metrics(held_y,prob),center=center.tolist(),scale=scale.tolist(),
                           coefficient=param[1:].tolist(),bias=float(param[0]),fixed_decision_threshold=.5,
                           empty_grip_detection=float((prob[held_y==0]<.5).mean()),
                           stable_grip_detection=float((prob[held_y==1]>=.5).mean()))
    membership=defaultdict(list)
    for i,row in enumerate(held):
        membership[row["episode"]].append(i)
    episodes=list(membership.values())
    metric_names=("roc_auc","balanced_accuracy")
    rng=np.random.default_rng(2178)
    draws=[]
    for choices in rng.integers(len(episodes),size=(2000,len(episodes))):
        indices=np.concatenate([episodes[i] for i in choices]);y=held_y[indices]
        if len(set(y))<2:
            continue
        a,b=(probe.metrics(y,scores[name][indices]) for name in ("aperture_only","replan_history"))
        draws.append([b[k]-a[k] for k in metric_names])
    out=probe.BASE/"replan_readback.json"
    assert not out.exists()
    write(out,dict(utc=now(),source_sha256=sha(source),source_job=jobs["fit_cpu"],original_clean_only=True,
                   training_episodes=len(counts),held_episodes=len(episodes),training_windows=len(train),held_windows=len(held),
                   held_empty_windows=int((held_y==0).sum()),coverage_step=8,fit_results=results,
                   paired_episode_bootstrap_95pct=dict(zip(metric_names,np.percentile(draws,[2.5,97.5],axis=0).T.tolist())),
                   held_rows=[dict(episode=row["episode"],frame=row["frame"],held=row["held"],
                              score={name:float(value[i]) for name,value in scores.items()}) for i,row in enumerate(held)],
                   policy_updates=0,new_rollouts=0))
    print(out,{k:{name:v[name] for name in metric_names} for k,v in results.items()},flush=True)


if __name__=="__main__":
    run()
