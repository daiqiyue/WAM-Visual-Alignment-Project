"""Test a full wrist map that preserves external evidence below the stereo argmax."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v182_joint_object_localization.probe import GRID, predict, visual_design
from v227_clean_metric_geometry.depth import read
from v293_cross_view_target_agreement import screen as stereo
from v294_stereo_action_reader import qualify

BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"
METHODS = ("wrist_only", "overlap_wrist_only", "single_joint_peak", "soft_joint", "soft_shifted_partner")
FLOOR = .01


def likelihood(field):
    positive = np.maximum(np.asarray(field),0.)
    return positive / max(float(positive.max()),1e-8) + FLOOR


def max_cells(wrist, values):
    x,y = (wrist*14).astype(int).T
    projected = np.full(196,FLOOR**2)
    np.maximum.at(projected,y*14+x,values)
    return projected


def maps(pose,visual,uv,shift):
    combined = [p+v for p,v in zip(pose,visual,strict=True)]
    independent = likelihood(combined[1])
    if not len(uv[0]):
        return {name:independent for name in METHODS}
    shared_wrist = stereo.sample(independent,uv[1])
    external = stereo.sample(likelihood(combined[0]),uv[0])
    wrong = pose[0]+np.roll(visual[0].reshape(14,14),shift,axis=(0,1)).ravel()
    shifted = stereo.sample(likelihood(wrong),uv[0])
    hard = stereo.locations(pose,visual,uv,shift)["joint_visual"][1]
    return dict(wrist_only=independent,overlap_wrist_only=max_cells(uv[1],shared_wrist),
                single_joint_peak=qualify.bump(hard)/np.log(qualify.ODDS_LIMIT)+FLOOR,
                soft_joint=max_cells(uv[1],external*shared_wrist),
                soft_shifted_partner=max_cells(uv[1],shifted*shared_wrist))


def freeze():
    assert not PLAN.exists()
    slurm_done("7229139")
    slurm_done("7229213")
    slurm_done("7229214")
    action = read(qualify.BASE/"partner_shift_action_readback.json")
    assert action["same"] == 131 and action["total"] == 142
    sources = (Path(__file__),BASE/"CPU.sbatch",stereo.PLAN,stereo.RESULT,qualify.PLAN,
               Path(stereo.__file__),Path(qualify.__file__),stereo.ARCHIVE/"validation.npz",
               qualify.BASE/"verified.json",qualify.BASE/"partner_shift_action_readback.json",stereo.measure.PLAN)
    assert sha(stereo.ARCHIVE/"validation.npz") == read(stereo.PLAN)["sources"][str(stereo.ARCHIVE/"validation.npz")]
    fixture = max_cells(np.array([[.01,.01],[.01,.01],[.99,.99]]),np.array([.2,.3,.4]))
    assert fixture[0] == .3 and fixture[195] == .4 and (fixture > FLOOR**2).sum() == 2
    p = dict(utc=now(),original_clean_only=True,methods=list(METHODS),floor=FLOOR,
             validation_window_scope="same qualified dual-view pregrasp frames, episode macro",
             primary="negative log probability averaged over measured wrist target support",
             gate="paired upper 95 bound below zero against wrist alone and shifted partner",
             sources={str(f):sha(f) for f in sources})
    p["identity_sha256"] = digest(p)
    write(PLAN,p)


def run():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    cfg=read(qualify.PLAN)
    reader=qualify.JointReader(cfg)
    rigs={t["task_index"]:t for t in cfg["tasks"]}
    labels=read(stereo.measure.PLAN)["rows"]["validation"]
    rows=[]
    with np.load(stereo.ARCHIVE/"validation.npz",allow_pickle=False) as saved:
        for state,x,label in zip(saved["states"],saved["dinov2"],labels,strict=True):
            if len(label["views"]) != 2:
                continue
            episode, task, frame = (label["window"][k] for k in ("episode_index","task_index","frame"))
            rig=rigs[task]
            points,uv=stereo.hypotheses(state[10:16],rig["rig"],rig["plane"],reader.heights,reader.resolution)
            assert len(points)>0
            pose=[predict(state[None],prior)[0] for prior,_ in reader.fits]
            visual=[predict(visual_design(x[k].astype(np.float32)),v).ravel() for k,(_,v) in enumerate(reader.fits)]
            predictions=maps(pose,visual,uv,reader.shift)
            goal=label["views"]["wrist_image"]["target"]
            support=goal["support"]
            mass={k:m/m.sum() for k,m in predictions.items()}
            metrics = {k:dict(nll=float(-np.log(m[support]).mean()),
                              pixel_error=float(256*np.linalg.norm(GRID[m.argmax()]-goal["center"])))
                       for k,m in mass.items()}
            only_dist=float(.5*np.abs(mass["soft_joint"]-mass["soft_shifted_partner"]).sum())
            rows.append(dict(episode=episode,task=task,frame=frame,metrics=metrics,
                             soft_shift_total_variation=only_dist,
                             same_soft_peak=bool(mass["soft_joint"].argmax()==mass["soft_shifted_partner"].argmax())))
    episodes=defaultdict(list)
    for r in rows:
        episodes[r["episode"]].append(r)
    assert len(rows)==47 and len(episodes)==24
    draws = np.random.default_rng(295).integers(len(episodes),size=(10000,len(episodes)))
    results={}
    for key in ("nll","pixel_error"):
        values={m:np.array([np.mean([r["metrics"][m][key] for r in e]) for e in episodes.values()]) for m in METHODS}
        results[key] = dict(mean={k:float(v.mean()) for k,v in values.items()},
                            paired_delta={k:np.quantile((values["soft_joint"]-v)[draws].mean(1),[.025,.975]).tolist()
                                          for k,v in values.items() if k!="soft_joint"})
    passed = all(results["nll"]["paired_delta"][name][1] < 0 for name in ("wrist_only","soft_shifted_partner"))
    result=dict(utc=now(),plan=p["identity_sha256"],original_clean_only=True,policy_updates=0,new_rollouts=0,
                episodes=len(episodes),rows=rows,metrics=results,gate_passed=passed,
                soft_same_peak=sum(r["same_soft_peak"] for r in rows),
                median_shift_tv=float(np.median([r["soft_shift_total_variation"] for r in rows])))
    dest=BASE/"verified.json"
    assert not dest.exists()
    write(dest,result)
    print(results,passed,flush=True)


if __name__ == "__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("freeze","run"))
    {"freeze":freeze,"run":run}[ap.parse_args().stage]()
