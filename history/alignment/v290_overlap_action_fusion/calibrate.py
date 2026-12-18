"""Fit a clean-only interpolation between overlapping native action predictions."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v289_observation_refresh import probe as refresh


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
RULES = ("old_tail", "fresh", "equal_average", "clean_calibrated")


def can_mix(old, new):
    return np.array_equal(old[:, 6] > 0, new[:, 6] > 0)


def blend(old, new, weight):
    assert old.shape == new.shape == (4,7)
    if not can_mix(old,new):
        return new.copy()
    output = new.copy()
    output[:, :6] = old[:, :6] + np.asarray(weight).reshape(4,1)*(new[:, :6] - old[:, :6])
    return output


def fit(old, new, target):
    keep = np.asarray([can_mix(a,b) for a,b in zip(old,new,strict=True)])
    assert keep.any()
    delta = (new[keep, :, :6]-old[keep, :, :6]).transpose(1,0,2).reshape(4,-1)
    error = (target[keep, :, :6]-old[keep, :, :6]).transpose(1,0,2).reshape(4,-1)
    result = []
    for d,e in zip(delta,error,strict=True):
        nonzero = d != 0
        ratio = e[nonzero]/d[nonzero]
        weights = np.abs(d[nonzero])
        assert len(ratio) and np.isfinite(ratio).all()
        order = np.argsort(ratio,kind="stable")
        index = np.searchsorted(np.cumsum(weights[order]),weights.sum()/2)
        result.append(float(np.clip(ratio[order[index]],0,1)))
    return result


def fixture():
    x = np.zeros((4,7))
    y = np.ones((4,7)); y[:,6] = 0
    z = y.copy(); z[:,6] = -1
    a = [.1,.25,.5,.8]
    np.testing.assert_allclose(fit(np.stack([x]*2),np.stack([y]*2),np.stack([blend(x,y,a)]*2)),a)
    x[0,6] = 1
    np.testing.assert_array_equal(blend(x,z,a),z)


def freeze():
    fixture()
    assert not PLAN.exists()
    ids = (refresh.BASE/"submission.txt").read_text().splitlines()
    for job in ids:
        slurm_done(job)
    old = refresh.checked()
    raw = refresh.BASE / f"GPU_{ids[0]}/completed.json"
    verified = refresh.BASE / "verified.json"
    assert read(verified)["source_sha256"] == sha(raw) and read(verified)["new_optimizer_updates"] == 0
    split = ROOT/"dataset_split_v3.json"
    records = read(split)["episodes"]
    episodes = sorted((r for r in records if r["split"]=="train" and r["length"]>=28),key=lambda r:r["episode_index"])
    assert len(episodes)==308
    samples = [dict(episode_index=r["episode_index"],task_index=r["task_index"],split="train",
                    frame=int((r["length"]-1)*fraction)) for r in episodes for fraction in (.25,.75)]
    assert len({(r["episode_index"],r["frame"]) for r in samples})==616
    files = (Path(__file__),BASE/"FIT_GPU.sbatch",BASE/"AUDIT_CPU.sbatch",split,raw,verified,refresh.PLAN)
    p = dict(utc=now(),original_clean_only=True,checkpoint=old["checkpoint"],checkpoint_plan=old["checkpoint_plan"],
             held_source=str(raw),train=samples,number_held=142,no_plus_inputs_or_outcomes=True,
             family="blend overlapping native 8-step plan tails and new prefixes, continuous axes only",
             rule="four bounded least absolute deviation coefficients, one per relative step, fitted on original training split",
             gripper="use current plan unchanged if any gripper command differs; never interpolate that axis",
             complete_controls=RULES,sources={str(f):sha(f) for f in files})
    p["identity_sha256"]=digest(p)
    write(PLAN,p)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert p["original_clean_only"] and p["no_plus_inputs_or_outcomes"]
    assert all(sha(f)==h for f,h in p["sources"].items())
    return p


def capture():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v124_future_noise_medoid.consensus import normalized_actions

    p=checked()
    node=allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    job=os.environ["SLURM_JOB_ID"]
    path=BASE/f"GPU_{job}"
    path.mkdir()
    rt=screen.restore(path/"runtime",screen.checked())
    checkpoint=p["checkpoint"]
    assert load(checkpoint["receipt"],rt,read(p["checkpoint_plan"]))["step"]==10000
    assert checkpoint["fingerprint"]==fingerprint(rt.model) and rt.teacher is None
    rt.model.eval()
    ds=Windows("train")
    rows=[]
    with torch.no_grad():
        for i,window in enumerate(p["train"]):
            current=ds.at(window)
            next_item=ds.at(dict(window,frame=window["frame"]+4))
            target=current["actions"][4:,:7]
            np.testing.assert_array_equal(target,next_item["actions"][:4,:7])
            assert current["action_mask"][4:,:7].all() and current["split"]==next_item["split"]=="train"
            seed=290000+i
            raw=np.stack((rt.predict_action(current["current"],seed)[4:],rt.predict_action(next_item["current"],seed)[:4]))
            values=normalized_actions(raw,rt.adapter.stats)
            rows.append(dict(window=window,seed=seed,old=values[0].tolist(),fresh=values[1].tolist(),target=target.tolist()))
            if (i+1)%50==0:
                print("CLEAN_OVERLAP_WINDOWS",i+1,flush=True)
    assert fingerprint(rt.model)==checkpoint["fingerprint"] and ds.coverage_report()["unique_episodes"]==308
    write(path/"completed.json",dict(utc=now(),job=job,node=node["NodeList"],plan=p["identity_sha256"],
          checkpoint=checkpoint["receipt"]["sha256"],rows=rows,policy_updates=0,scored_rollouts=0))


def audit(job):
    fixture()
    slurm_done(job)
    p=checked()
    raw=BASE/f"GPU_{job}/completed.json"
    data=read(raw)
    assert data["plan"]==p["identity_sha256"] and data["checkpoint"]==p["checkpoint"]["receipt"]["sha256"]
    assert data["policy_updates"]==data["scored_rollouts"]==0
    assert [r["window"] for r in data["rows"]]==p["train"]
    old,new,y=(np.asarray([r[k] for r in data["rows"]]) for k in ("old","fresh","target"))
    assert old.shape == new.shape == y.shape == (616,4,7)
    weight=fit(old,new,y)
    source=read(p["held_source"])
    assert source["checkpoint"]==data["checkpoint"] and len(source["rows"])==p["number_held"]
    train={r["episode_index"] for r in p["train"]}
    groups=defaultdict(list)
    rows=[]
    for r in source["rows"]:
        a,b=np.asarray(r["normalized"])[[0,2]]
        target=np.asarray(r["targets"])[4:]
        window=r["window"]
        assert window["split"]=="validation" and window["episode_index"] not in train
        pred=(a,b,blend(a,b,[.5]*4),blend(a,b,weight))
        error=[float(np.mean(np.abs(j[:, :6]-target[:, :6]))) for j in pred]
        grip=[int(((j[:,6]>0)!=(target[:,6]>0)).sum()) for j in pred]
        assert error[:2]==[r["metrics"][k]["mae"] for k in ("native_tail","refresh_same_seed")]
        groups[window["episode_index"]].append(error)
        rows.append(dict(window=window,mixed=can_mix(a,b),mae=dict(zip(RULES,error,strict=True)),
                         gripper_errors=dict(zip(RULES,grip,strict=True))))
    values=np.stack([np.mean(w,axis=0) for w in groups.values()])
    assert len(values)==71
    draws=np.random.default_rng(290).integers(0,len(values),(10000,len(values)))
    comparisons={RULES[i]:np.quantile((values[:,3]-values[:,i])[draws].mean(axis=1),[.025,.975]).tolist()
                 for i in range(3)}
    dest=BASE/"verified.json"
    assert not dest.exists()
    write(dest,dict(utc=now(),plan=p["identity_sha256"],training_examples=len(old),training_demos=len(train),
         validated_examples=len(rows),validation_demos=len(values),coefficient=weight,
         intended_condition_windows=sum(r["mixed"] for r in rows),absolute_mae=dict(zip(RULES,values.mean(axis=0),strict=True)),
         paired_calibrated_minus_controls_95=comparisons,new_scored_rollouts=0,original_clean_only=True,
         source_sha256=sha(raw),validation_sha256=sha(p["held_source"]),rows=rows))
    print("OVERLAP_CLEAN_COMPLETE",weight,values.mean(axis=0),comparisons,flush=True)


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","capture","audit"))
    parser.add_argument("job",nargs="?")
    args=parser.parse_args()
    {"freeze":freeze,"capture":capture,"audit":lambda:audit(args.job)}[args.stage]()
