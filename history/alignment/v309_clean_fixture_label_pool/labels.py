"""Expand verified same-file clean late-stage physical labels to all mapped demos."""
from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v150_clean_demo_physics.range_h5 import RangeFile
from v227_clean_metric_geometry.depth import read
from v267_clean_fixture_motion import measure as eligibility
from v308_clean_xml_fixture_registration import probe

BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"
TASKS = (2,8)
PARTS = 4
BUDGET = 96*1024**2
STRIDE = 4
TAIL = 128


def slurm(parent):
    raw=subprocess.check_output(["sacct","-j",parent,"-X","-n","-P","-o","JobID,JobIDRaw,State,ExitCode"],text=True)
    return {int(job.split("_")[-1]):raw_job for job,raw_job,state,code in
            (line.split("|") for line in raw.splitlines())
            if job.startswith(parent+"_") and (state,code)==("COMPLETED","0:0")}


def freeze():
    assert not PLAN.exists()
    old=read(probe.PLAN); registered=eligibility.checked()
    assert old["original_clean_only"] and registered["original_clean_only"]
    parent=(probe.BASE/"submission.txt").read_text().strip()
    jobs=slurm(parent)
    assert set(jobs)==set(TASKS)
    sources=[Path(__file__),BASE/"CPU.sbatch",probe.PLAN,Path(probe.__file__),eligibility.PLAN,
             ROOT/"dataset_split_v3.json"]
    tasks={}
    groups={}
    for t in TASKS:
        p=probe.BASE/f"CPU_{jobs[t]}_{t}/completed.json"
        a=read(p); protocol=old["tasks"][str(t)]
        assert a["completed_demos"]==4 and a["plan"]==old["identity_sha256"]
        assert a["new_training"]==a["new_scored_rollouts"]==0 and len(a["rows"])==4
        for row in a["rows"]:
            v=row["models"]["recorded_demo_xml"]["rows"]
            assert len(v)==16 and all(r["offsets"]["1"]["matched"] and set(r["raw_rgb_sha256"])==set(probe.VIEWS) for r in v)
        sources.extend((p,Path(protocol["bddl"])))
        cases=registered["tasks"][str(t)]["cases"]
        assert len({r["episode"] for r in cases})==len({r["raw_demo"] for r in cases})==len(cases)
        tasks[str(t)]={k:protocol[k] for k in ("url","bddl","admission")}
        for i in range(PARTS):
            chunk=cases[i::PARTS]
            assert chunk
            groups[str(TASKS.index(t)*PARTS+i)]=dict(task=t,cases=chunk)
    assert sum(len(x["cases"]) for x in groups.values())==69
    result=dict(utc=now(),original_clean_only=True,raw_same_file_observation=True,observation_to_state_offset=1,
          future_is_only_label=True,raw_tail=TAIL,stride=STRIDE,horizon=registered["joint_horizon"],
          threshold=registered["motion_threshold"],tasks=tasks,groups=groups,
          partition="existing clean episode train/validation only",no_rgb_written=True,new_policy_rollouts=0,
          sources={str(p):sha(p) for p in sources})
    result["identity_sha256"]=digest(result)
    write(PLAN,result)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    return p


def episode(env,record,group,item,p):
    raw=group.attrs["model_file"]
    raw=raw.decode() if isinstance(raw,bytes) else raw
    env.reset_from_xml_string(probe.relocated(raw,(probe.mine.VENDOR/"libero/libero").resolve()))
    xyz,grip=(group[f"obs/{f}"][:] for f in ("ee_states","gripper_states"))
    path=ROOT/record["source_input"]
    assert sha(path)==record["source_input_sha256"]
    with np.load(path,allow_pickle=False) as old:
        raw_actions=group["actions"][:]
        assert np.array_equal(raw_actions[old["raw_frames"]],old["expert_actions"])
    n=len(raw_actions)
    assert all(group[f"obs/{v}"].shape[0]==n for v in probe.VIEWS)
    frames=range(max(0,n-TAIL),n-1)
    joint,source=probe.measurement(env,group,frames,item["admission"],xyz,grip)
    valid={r["raw_frame"]:r["offsets"]["1"] for r in source}
    rows=[]
    for f in list(frames)[::STRIDE]:
        here=valid[f]
        future=[valid[j] for j in range(f+1,min(f+p["horizon"]+1,n-1))]
        present=[r for r in future if r["matched"]]
        witnessed=bool(present) and here["joint_gap"]-min(r["joint_gap"] for r in present)>=p["threshold"]
        if here["matched"]:
            rows.append(dict(raw_frame=f, current_gap=here["joint_gap"], placed=here["placed"], closed=here["closed"],
                approach_witnessed=witnessed, valid_horizon_frames=len(present),
                censor_negative=not witnessed and len(present)<p["horizon"],
                post_placement_open=here["placed"] and not here["closed"]))
    return dict(episode=record["episode"],split=record["split"],raw_demo=record["raw_demo"],joint=joint,
                raw_length=n, measured=len(valid), matched=sum(r["matched"] for r in valid.values()), rows=rows)


def run(index):
    import h5py
    from simulator_logging import prepare_simulator_logging

    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    p=checked(); spec=p["groups"][str(index)]; task=spec["task"]
    item=p["tasks"][str(task)]
    out=BASE/f"CPU_{os.environ['SLURM_JOB_ID']}_{index}"
    out.mkdir()
    os.environ["LIBERO_CONFIG_PATH"]=str(ROOT/"phase1/configs/libero")
    sys.path.insert(0,str(probe.mine.VENDOR))
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv

    env=ControlEnv(item["bddl"],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(0)
    env.reset()
    rows=[]
    try:
        with RangeFile(item["url"],byte_limit=BUDGET) as connection,h5py.File(connection,"r") as f:
            for e in spec["cases"]:
                r=episode(env,e,f["data"][e["raw_demo"]],item,p)
                rows.append(r)
                print("TAIL_LABEL",task,e["episode"],r["matched"],r["measured"],len(r["rows"]),flush=True)
            used=connection.downloaded
    finally:
        env.close()
    write(out/"completed.json",dict(utc=now(),plan=p["identity_sha256"],index=index,task=task,
          original_clean_only=True,actual_raw_bytes=used,rows=rows,new_training=0,new_scored_rollouts=0))


def audit(parent):
    p=checked(); jobs=slurm(parent)
    assert set(jobs)==set(range(2*PARTS))
    origins,rows={},[]
    for index,job in jobs.items():
        f=BASE/f"CPU_{job}_{index}/completed.json"; r=read(f)
        spec=p["groups"][str(index)]
        assert r["plan"]==p["identity_sha256"] and r["task"]==spec["task"] and r["original_clean_only"]
        assert r["new_training"]==r["new_scored_rollouts"]==0
        assert r["index"]==index and [a["episode"] for a in r["rows"]]==[a["episode"] for a in spec["cases"]]
        rows.extend(dict(x,task=r["task"]) for x in r["rows"])
        origins[str(f)]=sha(f)
    assert len(rows)==len({x["episode"] for x in rows})==69
    partition={x["episode_index"]:x["split"] for x in read(ROOT/"dataset_split_v3.json")["episodes"]}
    assert all(partition[x["episode"]]==x["split"] for x in rows)
    counts={}
    for task in TASKS:
        for split in ("train","validation"):
            x=[a for a in rows if (a["task"],a["split"])==(task,split)]
            c=Counter(episodes=len(x),dense_measured=sum(e["measured"] for e in x),dense_matched=sum(e["matched"] for e in x))
            for e in x:
                pos=[a for a in e["rows"] if a["post_placement_open"] and a["approach_witnessed"]]
                c["positive_episodes"]+=bool(pos)
                c["positive_windows"]+=len(pos)
                c["placed_open_windows"]+=sum(a["post_placement_open"] for a in e["rows"])
                c["closed_windows"]+=sum(a["placed"] and a["closed"] for a in e["rows"])
                c["censored_windows"]+=sum(a["censor_negative"] for a in e["rows"])
            counts[f"{task}_{split}"]=dict(c)
    write(BASE/"verified.json",dict(utc=now(),plan=p["identity_sha256"],counts=counts,rows=rows,source_sha256=origins,
                                  no_new_training_or_score=True))
    print(counts,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","run","audit"))
    cli.add_argument("argument",nargs="?")
    args=cli.parse_args()
    if args.stage=="freeze":
        freeze()
    elif args.stage=="run":
        run(int(args.argument))
    else:
        audit(args.argument)
