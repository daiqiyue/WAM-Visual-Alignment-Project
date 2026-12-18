"""Compare masked and imputed labels in an episode-disjoint clean calibration probe."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import numpy as np

from continue_native import HERE, filehash, read, write
from clean_phase_recovery import BANK

TARGET_HORIZON="24"
ARMS=("censored_as_negative","mask_censored")


def checked_data():
    receipt=read(HERE/"clean_phase_supervision_receipt.json")
    source=Path(receipt["file"])
    assert filehash(source)==receipt["file_sha256"]
    assert receipt["training_split"]=="original clean only" and receipt["plus_inputs"]==0
    with gzip.open(source,"rt") as stream:
        records=[r for r in map(json.loads,stream) if r["at_risk_for_detached_persistence"]]
    assert sum(r["persistence"][TARGET_HORIZON] is None for r in records)==receipt["counts"]["24/censored"]
    roles=sorted({tuple(r["goal"]) for r in records})
    names={key:i for i,key in enumerate(roles)}
    task_indices=np.eye(10)
    role_indices=np.eye(len(roles))
    features={}
    files={str(source):filehash(source)}
    for task in range(10):
        bank=BANK/f"task_{task}"
        data=bank/"library.npz"
        spec=read(bank/"verified.json")
        assert filehash(data)==spec["bank"]
        files[str(data)]=spec["bank"]
        selected=[(i,r) for i,r in enumerate(records) if r["task"]==task]
        assert {r["episode"] for _,r in selected}<=set(spec["train_ids"])
        with np.load(data,allow_pickle=False) as archive:
            poses={e:archive[f"e{e}_pose"] for e in {r["episode"] for _,r in selected}}
            for index,row in selected:
                t=row["original_observation_index"]
                vector=poses[row["episode"]][t].astype(float)
                assert vector.shape==(8,) and np.isfinite(vector).all()
                role=names[tuple(row["goal"])]
                features[index]=np.r_[vector,t/520,task_indices[task],role_indices[role]]
    return records,np.stack([features[i] for i in range(len(records))]),files


def folds(records):
    by_task=defaultdict(set)
    for row in records:
        by_task[row["task"]].add(row["episode"])
    assignment={}
    for task,episodes in sorted(by_task.items()):
        ids=sorted(episodes,key=lambda e:sha256(f"20261213:{task}:{e}".encode()).hexdigest())
        for i,episode in enumerate(ids):
            assert episode not in assignment
            assignment[episode]=i%5
    return assignment


def estimate(records,X):
    from sklearn.linear_model import LogisticRegression

    assignment=folds(records)
    episodes=np.array([r["episode"] for r in records])
    partition=np.array([assignment[e] for e in episodes])
    observed=np.array([r["persistence"][TARGET_HORIZON] is not None for r in records],dtype=bool)
    targets=np.array([int(r["persistence"][TARGET_HORIZON] is True) for r in records])
    estimates=[]
    for fold in range(5):
        train=partition!=fold
        evaluate=(partition==fold)&observed
        assert not set(episodes[train])&set(episodes[evaluate])
        count=Counter(episodes[train])
        prior_weights=np.array([1/count[e] if e in count else 0 for e in episodes])
        center=np.average(X[train],axis=0,weights=prior_weights[train])
        scale=np.sqrt(np.average((X[train]-center)**2,axis=0,weights=prior_weights[train]))
        Z=(X-center)/np.where(scale<1e-6,1,scale)
        values={}
        for name in ARMS:
            used=train if name=="censored_as_negative" else train&observed
            w=prior_weights[used].copy()
            w*=prior_weights[train].sum()/w.sum()
            assert len(set(targets[used]))==2
            model=LogisticRegression(C=.25,solver="lbfgs",max_iter=1000,random_state=7)
            model.fit(Z[used],targets[used],sample_weight=w)
            values[name]=model.predict_proba(Z[evaluate])[:,1]
        for i,idx in enumerate(np.flatnonzero(evaluate)):
            r=records[idx]
            estimates.append(dict(episode=r["episode"],task=r["task"],goal=r["goal"],
                                  t=r["original_observation_index"],fold=fold,kept=bool(targets[idx]),
                                  score={name:float(values[name][i]) for name in ARMS}))
    assert len(estimates)==int(observed.sum())
    return estimates,assignment


def metrics(rows):
    from sklearn.metrics import average_precision_score

    labels=np.array([r["kept"] for r in rows],dtype=float)
    count=Counter(r["episode"] for r in rows)
    weights=np.array([1/count[r["episode"]] for r in rows])
    by_episode=defaultdict(list)
    summary={}
    for a in ARMS:
        score=np.clip([r["score"][a] for r in rows],1e-8,1-1e-8)
        brier=(labels-score)**2
        summary[a]=dict(brier=float(np.average(brier,weights=weights)),
                        log_loss=float(np.average(-labels*np.log(score)-(1-labels)*np.log1p(-score),weights=weights)),
                        predicted_stability=float(np.average(score,weights=weights)),
                        average_precision_observed_losses=float(average_precision_score(
                             1-labels,1-score,sample_weight=weights)),
                        mean_when_observed_loss=float(np.average(score[labels==0],weights=weights[labels==0])))
    for r in rows:
        y=r["kept"]
        by_episode[r["episode"]].append((y-r["score"][ARMS[1]])**2-(y-r["score"][ARMS[0]])**2)
    diffs=[float(np.mean(group)) for group in by_episode.values()]
    rng=Random(20261213)
    draws=[float(np.mean(rng.choices(diffs,k=len(diffs)))) for _ in range(5000)]
    return dict(models=summary,episode_weighted_observed_stability=float(np.average(labels,weights=weights)),
                observable_rows=len(rows),unique_episodes=len(count),observed_losses=int(np.count_nonzero(labels==0)),
                masked_minus_naive_brier_descriptive_interval=np.quantile(draws,[.025,.975]).tolist())


def run(out):
    rows,features,files=checked_data()
    scored,assignment=estimate(rows,features)
    report=dict(sources=files,case_scope="cross-fit within the original clean training episodes",
                visual_inputs=False,policy_updates=0,protected_cases_read=0,plus_training_inputs=0,
                heldout_episodes_by_fold={i:sorted(e for e,j in assignment.items() if j==i) for i in range(5)},
                results=metrics(scored),rows=scored)
    write(out,report)
    print(json.dumps(report["results"],indent=2))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args().out)
