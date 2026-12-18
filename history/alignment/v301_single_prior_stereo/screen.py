"""Avoid counting a shared proprioceptive prior twice in stereo fusion."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v182_joint_object_localization.probe import GRID, predict, visual_design
from v227_clean_metric_geometry.depth import read
from v293_cross_view_target_agreement import screen as geometry
from v294_stereo_action_reader import qualify as fits
from v295_soft_stereo_evidence import screen as original

BASE=Path(__file__).resolve().parent
PLAN=BASE/"plan.json"
FLOOR=.025
RATIO_CAP=4.
METHODS=("double_prior","double_prior_shifted","single_prior","single_prior_shifted","geometry_only")


def likelihood_map(prior,residual,uv):
    p=np.maximum(geometry.sample(prior,uv),0.)+FLOOR
    posterior=np.maximum(geometry.sample(prior+residual,uv),0.)+FLOOR
    ratio=np.clip(posterior/p,1/RATIO_CAP,RATIO_CAP)
    return p,ratio


def candidates(pose,visual,uv,shift):
    external,wrist=uv
    p0,e0=likelihood_map(pose[0],visual[0],external)
    p1,e1=likelihood_map(pose[1],visual[1],wrist)
    shifted=np.roll(visual[0].reshape(14,14),shift,axis=(0,1)).ravel()
    _,ew=likelihood_map(pose[0],shifted,external)
    spatial=np.sqrt(p0*p1)
    old=original.maps(pose,visual,uv,shift)
    return dict(double_prior=old["soft_joint"],double_prior_shifted=old["soft_shifted_partner"],
                single_prior=original.max_cells(wrist,spatial*e0*e1),
                single_prior_shifted=original.max_cells(wrist,spatial*ew*e1),
                geometry_only=original.max_cells(wrist,spatial))


def freeze():
    assert not PLAN.exists()
    slurm_done((original.BASE/"submission.txt").read_text().strip())
    result=read(original.BASE/"verified.json")
    assert result["original_clean_only"] and result["policy_updates"]==result["new_rollouts"]==0
    assert len(result["rows"])==47 and result["episodes"]==24
    data=geometry.ARCHIVE/"validation.npz"
    assert sha(data)==read(geometry.PLAN)["sources"][str(data)]
    uv=(GRID,GRID)
    p=[np.linspace(0,1,196),np.linspace(.1,.9,196)]
    improvements=candidates(p,[np.zeros(196),np.zeros(196)],uv,(5,7))
    np.testing.assert_array_equal(improvements["single_prior"],improvements["geometry_only"])
    np.testing.assert_array_equal(improvements["single_prior"],improvements["single_prior_shifted"])
    signed=(Path(__file__),BASE/"CPU.sbatch",geometry.PLAN,geometry.measure.PLAN,fits.PLAN,
            original.PLAN,original.BASE/"verified.json",data,Path(original.__file__),Path(geometry.__file__))
    plan=dict(utc=now(),original_clean_only=True,methods=list(METHODS),floor=FLOOR,ratio_bound=RATIO_CAP,
              fixed_heldout_windows=47,fixed_heldout_original_episodes=24,
              hypothesis="separate a single shared state prior from per-camera visual likelihood ratios",
              criterion="single prior improves support NLL over double-prior and shifted partner at paired upper 95% below zero",
              sources={str(f):sha(f) for f in signed})
    plan["identity_sha256"]=digest(plan)
    write(PLAN,plan)


def run():
    plan=read(PLAN)
    assert plan["identity_sha256"]==digest({k:v for k,v in plan.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in plan["sources"].items())
    q=read(fits.PLAN)
    reader=fits.JointReader(q)
    rigs={t["task_index"]:t for t in q["tasks"]}
    labels=read(geometry.measure.PLAN)["rows"]["validation"]
    old=read(original.BASE/"verified.json")
    trace=[]
    with np.load(geometry.ARCHIVE/"validation.npz",allow_pickle=False) as archive:
        for label,state,feat in zip(labels,archive["states"],archive["dinov2"],strict=True):
            if set(label["views"])!=set(geometry.VIEWS):
                continue
            item=label["window"]
            episode,task,frame=(item[k] for k in ("episode_index","task_index","frame"))
            rig=rigs[task]
            points,uv=geometry.hypotheses(state[10:16],rig["rig"],rig["plane"],reader.heights,reader.resolution)
            assert len(points)
            priors=[predict(state[None],prior)[0] for prior,_ in reader.fits]
            residuals=[predict(visual_design(feat[k].astype(np.float32)),fit).ravel() for k,(_,fit) in enumerate(reader.fits)]
            all_maps=candidates(priors,residuals,uv,reader.shift)
            prob={k:v/v.sum() for k,v in all_maps.items()}
            target=label["views"]["wrist_image"]["target"]
            metrics={k:dict(nll=float(-np.log(p[target["support"]]).mean()),
                        px=float(256*np.linalg.norm(GRID[p.argmax()]-target["center"]))) for k,p in prob.items()}
            trace.append(dict(episode=episode,task=task,frame=frame,metrics=metrics,
                         partner_tv=float(.5*np.abs(prob["single_prior"]-prob["single_prior_shifted"]).sum()),
                         double_prior_partner_tv=float(.5*np.abs(prob["double_prior"]-prob["double_prior_shifted"]).sum())))
    for a,b in zip(trace,old["rows"],strict=True):
        assert all(a[k]==b[k] for k in ("episode","task","frame"))
        assert abs(a["metrics"]["double_prior"]["nll"]-b["metrics"]["soft_joint"]["nll"])<1e-12
    episodes=defaultdict(list)
    for row in trace:
        episodes[row["episode"]].append(row)
    assert len(trace)==47 and len(episodes)==24
    draws=np.random.default_rng(301).integers(len(episodes),size=(10000,len(episodes)))
    measures={}
    for key in ("nll","px"):
        values={m:np.array([np.mean([r["metrics"][m][key] for r in v]) for v in episodes.values()]) for m in METHODS}
        measures[key]=dict(mean={m:float(v.mean()) for m,v in values.items()},
                            relative_to_single_prior={m:np.quantile((values["single_prior"]-v)[draws].mean(1),[.025,.975]).tolist()
                                                      for m,v in values.items() if m!="single_prior"})
    passed=all(measures["nll"]["relative_to_single_prior"][m][1]<0 for m in ("double_prior","single_prior_shifted"))
    dest=BASE/"verified.json"
    assert not dest.exists()
    result=dict(utc=now(),plan=plan["identity_sha256"],measures=measures,gate_passed=passed,
                partner_tv_median=float(np.median([r["partner_tv"] for r in trace])),
                double_prior_partner_tv_median=float(np.median([r["double_prior_partner_tv"] for r in trace])),
                only_original_clean=True,policy_updates=0,new_rollouts=0,results=trace)
    write(dest,result)
    print({k:v for k,v in result.items() if k!="results"},flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","run"))
    {"freeze":freeze,"run":run}[cli.parse_args().stage]()
