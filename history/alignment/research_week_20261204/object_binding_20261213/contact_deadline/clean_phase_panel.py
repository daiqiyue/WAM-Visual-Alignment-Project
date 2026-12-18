"""Register full clean training phase traces without fitting a policy."""
from argparse import ArgumentParser
from collections import Counter
from itertools import groupby
import os
from pathlib import Path
import sys

import numpy as np

from clean_phase_recovery import BANK, DATA, HERE, OLD_RELEASES, prepare_episode, summarize_event
from continue_native import ROOT, filehash, read, write

FRESH = tuple(range(2,10))


def freeze(out):
    split = read(ROOT/"dataset_split_v3.json")["episodes"]
    registry = read(OLD_RELEASES)
    assert registry["new_policy_rollouts"]==registry["plus_inputs"]==0
    proof = read(HERE/"clean_phase_recovered.json")
    assert proof["episodes"]==60 and proof["training_updates"]==proof["plus_inputs"]==0
    train = {r["episode_index"]:r for r in split if r["split"]=="train"}
    assert len(train)==308 and {r["episode"] for r in registry["rows"]}==train.keys()
    sources = [Path(__file__),HERE/"clean_phase_panel.md",HERE/"clean_phase_panel.sbatch",
               HERE/"clean_phase_recovery.py",HERE/"clean_phase_recovered.json",
               ROOT/"dataset_split_v3.json",DATA,OLD_RELEASES]
    task_members={}
    for task in FRESH:
        bank = BANK/f"task_{task}"
        proof = read(bank/"verified.json")
        ids = set(proof["train_ids"])
        assert set(proof["val_ids"]).isdisjoint(ids) and all(train[i]["task_index"]==task for i in ids)
        assert ids=={i for i,r in train.items() if r["task_index"]==task}
        assert filehash(bank/"library.npz")==proof["bank"]
        task_members[task]=sorted(ids)
        sources.extend((bank/"verified.json",bank/"library.npz"))
    assert sum(map(len,task_members.values()))==248
    write(out,dict(sources={str(p):filehash(p) for p in sources},tasks=task_members,
                   clean_train_cases=308,reused_cases=60,plus_inputs=0,validation_cases=0))


def intervals(qualified,truth,contact):
    result=[]
    cursor=1
    for code,contiguous in groupby(zip(qualified,truth,contact)):
        count=sum(1 for _ in contiguous)
        okay,achieved,touching=code
        result.append([cursor,cursor+count,int(okay),int(achieved),int(touching)])
        cursor+=count
    return result


def observe(env,raw_frames,expected_pose,limits):
    from v149_background_contact_replay.replay import Trace
    from v318_original_grasp_events import labels
    from robosuite.utils.transform_utils import quat2axisangle

    trace=Trace(env)
    eligible=[]
    for index,goal in enumerate(trace.goals):
        if goal[0] not in ("on","in"):
            continue
        body=trace.names.index(trace.subject_bodies[goal[1]])
        if trace.movable[body]:
            obj,receiver=(env.env.object_states_dict[name] for name in goal[1:])
            eligible.append((index,goal,body,obj,receiver))
    okay=[]
    contacts=[]
    truths=[]
    geometry=[]
    for i,raw_frame in enumerate(raw_frames[1:]):
        obs=env.set_init_state(raw_frame)
        wrist=np.r_[obs["robot0_eef_pos"],quat2axisangle(obs["robot0_eef_quat"].copy()),obs["robot0_gripper_qpos"]]
        okay.append(bool(labels.qualified(wrist,expected_pose[i],limits)))
        trace.record(env,None)
        _,contact,_,truth=trace.samples.pop()
        contacts.append([contact[b] for _,_,b,_,_ in eligible])
        truths.append([truth[j] for j,_,_,_,_ in eligible])
        geometry.append([np.asarray(o.get_geom_state()["pos"])-np.asarray(r.get_geom_state()["pos"])
                         for _,_,_,o,r in eligible])
    okay,contacts,truths,geometry=map(np.array,(okay,contacts,truths,geometry))
    events=[]
    for i,(_,goal,_,_,_) in enumerate(eligible):
        row=summarize_event(okay,contacts[:,i],truths[:,i],geometry[:,i],goal)
        row["runs"]=intervals(okay,truths[:,i],contacts[:,i])
        assert row["runs"][-1][1]==len(raw_frames)
        events.append(row)
    return dict(events=events,qualified_frames=int(okay.sum()),sampled_frames=len(okay))


def run(plan,task,out):
    import h5py
    from research_week_20261204.scene_visual.validate import RangeFile, prepare_simulator_logging
    from v318_original_grasp_events import labels

    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    lock=read(plan)
    assert all(filehash(Path(p))==h for p,h in lock["sources"].items())
    spec=labels.checked()["tasks"][str(task)]
    subscribed=set(lock["tasks"][str(task)])
    old={row["episode"]:row["qualifying"] for row in read(OLD_RELEASES)["rows"] if row["task"]==task}
    assert set(old)==subscribed
    vendor=Path(labels.probe.mine.VENDOR)
    sys.path.insert(0,str(vendor))
    os.environ["LIBERO_CONFIG_PATH"]=str(ROOT/"phase1/configs/libero")
    prepare_simulator_logging(HERE/f"phase_panel_sim_{os.environ['SLURM_JOB_ID']}_{task}")
    from libero.libero.envs.env_wrapper import ControlEnv

    env=ControlEnv(spec["bddl"],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7)
    env.reset()
    rows=[]
    try:
        with (
            np.load(BANK/f"task_{task}/library.npz",allow_pickle=False) as bank,
            RangeFile(spec["url"],byte_limit=384*1024**2) as stream,
            h5py.File(stream,"r") as data,
        ):
            for record in spec["records"]:
                n=record["episode"]
                if n not in subscribed:
                    continue
                assert record["split"]=="train"
                demo=data["data"][record["raw_demo"]]
                actions=demo["actions"][:]
                np.testing.assert_array_equal(actions[1:],bank[f"e{n}_cmd"])
                states=demo["states"][:]
                pose=bank[f"e{n}_pose"]
                assert len(pose)==len(states)-1
                prepare_episode(env,demo.attrs["model_file"],vendor)
                value=observe(env,states,pose,spec["limits"])
                for event in value["events"]:
                    event["old_event_registered"]=any(x["goal"]==event["goal"] for x in old[n])
                rows.append(dict(task=task,episode=n,**value))
                print("CLEAN",task,n,value["qualified_frames"],len(value["events"]),flush=True)
            used=stream.downloaded
    finally:
        env.close()
    assert {r["episode"] for r in rows}==subscribed and len(rows)==len(subscribed)
    write(out,dict(task=task,rows=rows,plan=filehash(plan),range_bytes=used,plus_inputs=0,new_policy_rollouts=0))


def report(plan,job):
    lock=read(plan)
    base=read(HERE/"clean_phase_recovered.json")
    rows=base["rows"][:]
    sources={str(HERE/"clean_phase_recovered.json"):filehash(HERE/"clean_phase_recovered.json")}
    byte_count=base["total_range_bytes"]
    for task in FRESH:
        src=HERE/f"phase_panel_{job}_{task}.json"
        data=read(src)
        assert data["plan"]==filehash(plan) and data["task"]==task and data["plus_inputs"]==0
        assert set(lock["tasks"][str(task)])=={e["episode"] for e in data["rows"]}
        rows.extend(data["rows"])
        sources[str(src)]=filehash(src)
        byte_count+=data["range_bytes"]
    assert len(rows)==len({r["episode"] for r in rows})==308
    counts=Counter()
    detail={}
    for row in rows:
        for e in row["events"]:
            key=(row["task"],"/".join(e["goal"]))
            for name in ("old_event_registered","terminal_predicate","sustained","short_observed_tail"):
                counts[key+(name,)]+=e[name]
            counts[key+("terminal_true_with_contact",)]+=e["terminal_predicate"] and e["terminal_contact"]!=0
            counts[key+("aligned_rows",)]+=1
    for task,role in sorted({k[:2] for k in counts}):
        detail[f"{task}/{role}"]={name:counts[task,role,name] for name in (
            "aligned_rows","old_event_registered","terminal_predicate","terminal_true_with_contact",
            "sustained","short_observed_tail")}
    terminals=sum(x["terminal_predicate"] for x in detail.values())
    summary=dict(episodes=308,roles=len(detail),terminal_positive_events=terminals,
                 terminal_positive_with_contact=sum(x["terminal_true_with_contact"] for x in detail.values()),
                 sustained_positive_events=sum(x["sustained"] for x in detail.values()),
                 short_positive_tail_events=sum(x["short_observed_tail"] for x in detail.values()),
                 old_registered_events=sum(x["old_event_registered"] for x in detail.values()),
                 pose_verified=sum(r["qualified_frames"] for r in rows),frames=sum(r["sampled_frames"] for r in rows),
                 range_bytes=byte_count,training_updates=0,plus_inputs=0)
    write(HERE/"clean_phase_panel_verified.json",dict(job=job,summary=summary,roles=detail,sources=sources))
    print(summary,flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--freeze",type=Path)
    p.add_argument("--plan",type=Path)
    p.add_argument("--task",type=int)
    p.add_argument("--out",type=Path)
    p.add_argument("--report",type=int)
    a=p.parse_args()
    if a.freeze:
        freeze(a.freeze)
    elif a.report:
        report(a.plan,a.report)
    else:
        run(a.plan,a.task,a.out)
