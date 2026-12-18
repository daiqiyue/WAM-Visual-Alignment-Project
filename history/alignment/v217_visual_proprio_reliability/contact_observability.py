"""Can deployment-visible proprioception distinguish a held object from an empty close?"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v166_clean_object_motion_readout.probe import read
from v201_clean_foreground_support import masks
from v212_clean_bilateral_grasp_targets import labels


BASE = Path(__file__).resolve().parent / "contact_observability"
PLAN = BASE / "plan.json"
FEATURES = ("aperture", "aperture_change_2", "aperture_change_6", "jaw_asymmetry",
            "eef_travel_6", "vertical_change_6", "log_steps_since_close")


def freeze():
    assert not PLAN.exists() and not os.environ.get("CUDA_VISIBLE_DEVICES")
    source = masks.checked()
    assert source["original_clean_only"] and len(source["tasks"]) == 10
    manifest = ROOT / "dataset_split_v3.json"
    splits = {row["episode_index"]:row["split"] for row in read(manifest)["episodes"]}
    for team in source["tasks"]:
        assert all(row["replay"]["split"] == splits[row["replay"]["episode"]] for row in team["cases"])
    files = (Path(__file__),Path(labels.__file__),masks.PLAN,manifest,BASE/"REPLAY_CPU.sbatch",BASE/"FIT_CPU.sbatch")
    plan = dict(utc=now(),source=source["identity_sha256"],original_clean_only=True,features=list(FEATURES),
                physics_label="same movable object touches both fingers now and at least twice in three frames",
                minimum_prior_close_steps=6,never_reads_future_on_input=True,zero_shared_writes=True,
                sources={str(f):sha(f) for f in files})
    plan["identity_sha256"] = digest(plan)
    write(PLAN,plan)
    print(PLAN, plan["identity_sha256"],flush=True)


def checked():
    p = read(PLAN)
    assert digest({k:v for k,v in p.items() if k!="identity_sha256"})==p["identity_sha256"]
    assert p["original_clean_only"] and all(sha(f)==h for f,h in p["sources"].items())
    return p


def frame_features(state, closed, at):
    # All positions and actions here end at or before the observation being scored.
    aperture = state[:,6]-state[:,7]
    previous = state[at-6]
    return [aperture[at],aperture[at]-aperture[at-2],aperture[at]-aperture[at-6],
            abs(state[at,6]+state[at,7]),np.linalg.norm(state[at,:3]-previous[:3]),
            state[at,2]-previous[2],np.log1p(closed)]


def examples(case, sample):
    import pyarrow.parquet as pq

    if not sample["completed"]:
        return []
    table = pq.read_table(ROOT/case["original_parquet"],columns=["observation.state","action"])
    state, actions = (np.asarray(table[key].to_pylist()) for key in ("observation.state","action"))
    assert len(state)==len(actions)==len(sample["pose"]) and state.shape[1]==8
    assert np.isfinite(state).all() and np.isin(actions[:,6],(0,1)).all()
    # Stored 0 maps to +1 at the Panda simulator, i.e. a closing command.
    close = actions[:,6]==0
    consecutive = 0
    bilateral = np.isfinite(sample["near"][:,sample["movable"]]).all(axis=(2,3))
    rows = []
    for i in range(len(state)-2):
        if i:
            consecutive = consecutive + 1 if close[i-1] else 0
        if i<6 or consecutive<6 or i%4 or not sample["pose"][i-6:i+3].all():
            continue
        targets = bilateral[i] & (bilateral[i:i+3].sum(axis=0)>=2)
        rows.append(dict(episode=case["episode"],split=case["split"],frame=i,
                         x=[float(v) for v in frame_features(state,consecutive,i)], held=int(targets.any())))
    return rows


def collect(task):
    from simulator_logging import prepare_simulator_logging

    p = checked()
    source = masks.checked()
    assert source["identity_sha256"]==p["source"] and not os.environ.get("CUDA_VISIBLE_DEVICES")
    spec = source["tasks"][task]
    job = os.environ["SLURM_JOB_ID"]
    out = BASE/f"CPU_{job}_t{task:02d}"
    out.mkdir()
    vendor = ROOT/"phase1/vendor/LIBERO"
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT/"phase1/configs/libero")
    sys.path.insert(0,str(vendor))
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv

    bddl=vendor/"libero/libero/bddl_files/libero_10"/f"{spec['bddl']}.bddl"
    env=ControlEnv(str(bddl),has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(spec["settings"]["seed"])
    rows, counts = [], []
    try:
        for member in spec["cases"]:
            case=member["replay"]
            sample=labels.original_run(env,case,spec["settings"],spec["admission"])
            observed=examples(case,sample)
            rows.extend(observed)
            counts.append(dict(episode=case["episode"],split=case["split"],completed_expert_replay=sample["completed"],
                               windows=len(observed),positive=sum(row["held"] for row in observed)))
            if len(counts)%5==0:
                print("CLEAN_GRASP_STATE",task,len(counts),len(rows),flush=True)
    finally:
        env.close()
    write(out/"completed.json",dict(utc=now(),job=job,plan=p["identity_sha256"],task=task,rows=rows,episodes=counts,
                                   training_policy_updates=0,new_policy_rollouts=0))


def logistic(x, y, weights):
    from scipy.optimize import minimize
    from scipy.special import expit

    balanced=weights.copy()
    for label in (0,1):
        mask=y==label
        balanced[mask]/=2*balanced[mask].sum()
    columns=np.c_[np.ones(len(x)),x]
    def loss(param):
        signal=columns@param
        penalty=np.r_[0.,param[1:]]/len(y)
        value=np.sum(balanced*(np.logaddexp(0.,signal)-y*signal))+.5*(penalty@param)
        gradient=columns.T@(balanced*(expit(signal)-y))+penalty
        return value,gradient
    fitted=minimize(loss,np.zeros(columns.shape[1]),jac=True,method="L-BFGS-B")
    assert fitted.success and np.isfinite(fitted.x).all(), fitted.message
    return fitted.x


def metrics(y, score):
    from scipy.stats import rankdata

    positives=int(y.sum())
    negatives=len(y)-positives
    positive=y==1
    auroc=(rankdata(score)[positive].sum()-positives*(positives+1)/2)/(positives*negatives)
    order=np.argsort(-score,kind="stable")
    endpoint=np.r_[np.flatnonzero(np.diff(score[order])),len(y)-1]
    cumulative=y[order].cumsum()[endpoint]
    ap=np.sum(np.diff(np.r_[0,cumulative])*cumulative/(endpoint+1))/positives
    balance=.5*((score[positive]>=.5).mean()+(score[~positive]<.5).mean())
    return dict(roc_auc=float(auroc),balanced_accuracy=float(balance),average_precision=float(ap))


def fit():
    from scipy.special import expit

    p = checked()
    jobs = read(BASE/"submission.json")
    rows, all_episodes, proofs = [], [], {}
    for i in range(10):
        label = f"{jobs['replay_array']}_{i}"
        assert observe(label)==("COMPLETED","0:0")
        matching = [f for f in BASE.glob(f"CPU_*_t{i:02d}/completed.json") if read(f)["plan"]==p["identity_sha256"]]
        path, = matching
        part=read(path)
        assert part["task"]==i and part["training_policy_updates"]==part["new_policy_rollouts"]==0
        rows.extend(part["rows"])
        all_episodes.extend(part["episodes"])
        proofs[str(path)]=sha(path)
    by = defaultdict(list)
    for row in rows:
        by[row["split"]].append(row)
    train, held = by["train"],by["validation"]
    ep = [row["episode"] for row in all_episodes]
    assert len(ep)==len(set(ep)) and not {r["episode"] for r in train}&{r["episode"] for r in held}
    train_x, held_x = (np.asarray([row["x"] for row in data]) for data in (train,held))
    train_y, held_y = (np.asarray([row["held"] for row in data]) for data in (train,held))
    for y in (train_y,held_y):
        assert set(y)=={0,1}
    episode_count=Counter(row["episode"] for row in train)
    weights=np.asarray([1/episode_count[row["episode"]] for row in train])
    result = {}
    for name,width in (("aperture_only",1),("deployment_history",len(FEATURES))):
        mean = np.average(train_x[:,:width],axis=0,weights=weights)
        spread=np.maximum(np.sqrt(np.average((train_x[:,:width]-mean)**2,axis=0,weights=weights)),1e-6)
        param=logistic((train_x[:,:width]-mean)/spread,train_y,weights)
        normalized=(held_x[:,:width]-mean)/spread
        score=expit(normalized@param[1:]+param[0])
        result[name]=dict(**metrics(held_y,score),mean=mean.tolist(),spread=spread.tolist(),
                          weights=param[1:].tolist(),bias=float(param[0]))
    output = BASE/"verified_contact_readout.json"
    assert not output.exists()
    write(output,dict(utc=now(),plan=p["identity_sha256"],only_original_clean=True,window_metrics=result,
                      class_prevalence=float(held_y.mean()),holdout_episodes=len({r["episode"] for r in held}),
                      training_episodes=len({r["episode"] for r in train}),training_windows=len(train),held_windows=len(held),
                      original_episode_counts=all_episodes,source_sha256=proofs,policy_updates=0,scored_rollouts=0))
    print(output,result,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_mutually_exclusive_group(required=True)
    sub.add_argument("--freeze",action="store_true")
    sub.add_argument("--collect",type=int,choices=range(10))
    sub.add_argument("--fit",action="store_true")
    args=cli.parse_args()
    if args.freeze:
        freeze()
    elif args.fit:
        fit()
    else:
        collect(args.collect)
