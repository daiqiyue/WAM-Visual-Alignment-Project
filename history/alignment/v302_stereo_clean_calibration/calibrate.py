"""Calibrate stereo probability maps on out-of-fold original training episodes."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v182_joint_object_localization.probe import GRID,predict,ridge,visual_design,weight_by_episode
from v227_clean_metric_geometry.depth import read
from v293_cross_view_target_agreement import screen as stereo
from v294_stereo_action_reader import qualify
from v301_single_prior_stereo import screen as single
from v248_wrist_target_residual.qualify import residual_fit

BASE=Path(__file__).resolve().parent
PLAN=BASE/"plan.json"
METHODS=("double_prior","single_prior")
BOUNDS=(.25,12.)


def freeze():
    assert not PLAN.exists()
    slurm_done((single.BASE/"submission.txt").read_text().strip())
    prior=read(single.BASE/"verified.json")
    assert prior["only_original_clean"] and not prior["gate_passed"]
    raw=prior["measures"]
    assert raw["px"]["mean"]["single_prior"]<raw["px"]["mean"]["double_prior"]
    assert raw["nll"]["mean"]["single_prior"]>raw["nll"]["mean"]["double_prior"]
    sources=(Path(__file__),BASE/"CPU.sbatch",single.PLAN,single.BASE/"verified.json",Path(single.__file__),
             qualify.PLAN,stereo.measure.PLAN,stereo.ARCHIVE/"train.npz",stereo.ARCHIVE/"validation.npz",
             Path(stereo.__file__),Path(qualify.__file__))
    hashes=read(stereo.PLAN)["sources"]
    for name in ("train","validation"):
        f=stereo.ARCHIVE/f"{name}.npz"
        assert sha(f)==hashes[str(f)]
    p=dict(utc=now(),only_original_clean=True,fold_count=5,temperature_power_bounds=list(BOUNDS),
           fit_split="original training episodes only; each training prediction out-of-fold by episode",
           test_split="existing untouched-by-fit 24 clean validation episodes",
           criteria="calibrated single-prior NLL lower than calibrated double-prior and its own shifted partner with paired upper 95% below zero",
           sources={str(f):sha(f) for f in sources})
    p["identity_sha256"]=digest(p)
    write(PLAN,p)


def fit_submodels(train_ids,rows,states,features):
    result=[]
    for k,view in enumerate(stereo.VIEWS):
        ids=[i for i in train_ids if view in rows[i]["views"]]
        episodes=np.asarray([rows[i]["window"]["episode_index"] for i in ids])
        centres=np.asarray([rows[i]["views"][view]["target"]["center"] for i in ids])
        y=np.exp(-np.square(centres[:,None]-GRID).sum(-1)/(2*(.65/14)**2))
        x=states[ids]
        prior=ridge(x,y,weight_by_episode(episodes),.1)
        residual=residual_fit(x,y,features[ids,k].astype(np.float32),episodes)
        result.append((prior,residual))
    return result


def values(model,rows,states,features,ids,rigs,heights,resolution,shift):
    output=[]
    for i in ids:
        r=rows[i]
        if set(r["views"])!=set(stereo.VIEWS):
            continue
        w=r["window"]
        s=states[i]
        cfg=rigs[w["task_index"]]
        points,uv=stereo.hypotheses(s[10:16],cfg["rig"],cfg["plane"],heights,resolution)
        assert len(points)
        prior=[predict(s[None],p)[0] for p,_ in model]
        residual=[predict(visual_design(features[i,k].astype(np.float32)),f).ravel()
                  for k,(_,f) in enumerate(model)]
        maps=single.candidates(prior,residual,uv,shift)
        target=r["views"]["wrist_image"]["target"]["support"]
        entries={}
        for key,m in maps.items():
            z=np.log(m)
            entries[key]=(z,float(z[target].mean()))
        output.append(dict(window=w,entries=entries))
    return output


def run():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    rows=read(stereo.measure.PLAN)["rows"]
    q=read(qualify.PLAN)
    reader=qualify.JointReader(q)
    rigs={t["task_index"]:t for t in q["tasks"]}
    args=(rigs,reader.heights,reader.resolution,reader.shift)
    windows,saved={},{}
    for part in ("train","validation"):
        with np.load(stereo.ARCHIVE/f"{part}.npz",allow_pickle=False) as x:
            saved[part]=(x["states"],x["dinov2"])
        windows[part]=np.asarray([r["window"]["episode_index"] for r in rows[part]])
    assert not set(windows["train"]) & set(windows["validation"])
    ids=windows["train"]
    fold=np.searchsorted(np.unique(ids),ids)%p["fold_count"]
    predicted,folds=[],[]
    train=rows["train"]
    for k in range(p["fold_count"]):
        seen=np.flatnonzero(fold!=k)
        withheld=np.flatnonzero(fold==k)
        assert not set(ids[seen]) & set(ids[withheld])
        projection=fit_submodels(seen,train,*saved["train"])
        out=values(projection,train,*saved["train"],withheld,*args)
        predicted.extend(out)
        folds.append(dict(fold=k,fitting_episodes=len(set(ids[seen])),predicted_windows=len(out),
                          predicted_episode_ids=sorted({r["window"]["episode_index"] for r in out})))
    train_episodes=np.asarray([r["window"]["episode_index"] for r in predicted])
    we=weight_by_episode(train_episodes)
    we/=we.sum()
    scales={}
    for name in METHODS:
        logits,truth=zip(*(x["entries"][name] for x in predicted),strict=True)
        logits,truth=np.stack(logits),np.asarray(truth)
        def loss(power):
            return float(we@(logsumexp(power*logits,axis=1)-power*truth))
        fit=minimize_scalar(loss,bounds=tuple(p["temperature_power_bounds"]),method="bounded",
                            options={"xatol":1e-7})
        assert fit.success and loss(fit.x)<=loss(1.)+1e-10
        scales[name]=dict(power=float(fit.x),train_oof_nll_at_1=loss(1.),train_oof_nll_calibrated=float(fit.fun))
    held=values(reader.fits,rows["validation"],*saved["validation"],range(len(rows["validation"])),*args)
    original=read(single.BASE/"verified.json")["results"]
    scored=[]
    metrics=("raw_double","raw_single","calibrated_double","calibrated_single","calibrated_single_shifted")
    for case,prior in zip(held,original,strict=True):
        w=case["window"]
        assert (w["episode_index"],w["frame"])==(prior["episode"],prior["frame"])
        entries=case["entries"]
        result={}
        for k,method,power in zip(metrics,("double_prior","single_prior","double_prior","single_prior","single_prior_shifted"),
                                 (1.,1.,scales["double_prior"]["power"],scales["single_prior"]["power"],
                                  scales["single_prior"]["power"]),strict=True):
            log,inside=entries[method]
            result[k]=float(logsumexp(power*log)-power*inside)
        for method,tag in zip(METHODS,metrics[:2],strict=True):
            np.testing.assert_allclose(result[tag],prior["metrics"][method]["nll"],atol=1e-12,rtol=0.)
        scored.append(dict(episode=w["episode_index"],frame=w["frame"],nll=result))
    groups=defaultdict(list)
    for row in scored:
        groups[row["episode"]].append(row["nll"])
    assert len(scored)==47 and len(groups)==24
    summary={m:np.array([np.mean([r[m] for r in vals]) for vals in groups.values()]) for m in metrics}
    draw=np.random.default_rng(302).integers(len(groups),size=(10000,len(groups)))
    comparisons={m:np.quantile((summary["calibrated_single"]-vals)[draw].mean(1),[.025,.975]).tolist()
                 for m,vals in summary.items() if m!="calibrated_single"}
    report=dict(utc=now(),plan=p["identity_sha256"],scales=scales,folds=folds,only_original_clean=True,
                fitting_episodes=len(set(train_episodes)),fitting_windows=len(predicted),held_episodes=len(groups),
                held_nll={k:float(v.mean()) for k,v in summary.items()},paired_single_minus=comparisons,
                gate_passed=all(comparisons[k][1]<0 for k in ("calibrated_double","calibrated_single_shifted")),
                policy_updates=0,rollouts=0,rows=scored)
    dest=BASE/"verified.json"
    assert not dest.exists()
    write(dest,report)
    print({k:v for k,v in report.items() if k!="rows"},flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","run"))
    {"freeze":freeze,"run":run}[cli.parse_args().stage]()
