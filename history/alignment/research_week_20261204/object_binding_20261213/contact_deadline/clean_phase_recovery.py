"""Recover sustained placement phases from training-only recorded physical states."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import os
import sys

import numpy as np

from continue_native import HERE, ROOT, filehash, read, write
from clean_handoff_support import SOURCE as OLD_RELEASES


DATA = ROOT/"alignment/v318_original_grasp_events/plan.json"
BANK = ROOT/"alignment/research_week_20261204/scene_visual/bank_7557976"
PHASES = (0,1)
SUSTAINED = 8
AFTER = 24


def freeze(out):
    assert read(DATA)["original_clean_only"] and read(OLD_RELEASES)["plus_inputs"]==0
    sources=[Path(__file__),HERE/"clean_phase_recovery.md",HERE/"clean_phase_recovery.sbatch",
             ROOT/"dataset_split_v3.json",DATA,OLD_RELEASES]
    for task in PHASES:
        folder = BANK/f"task_{task}"
        fields = read(folder/"verified.json")
        asset = folder/"library.npz"
        assert filehash(asset)==fields["bank"]
        sources.extend((folder/"verified.json",asset))
    write(out,dict(sources={str(p):filehash(p) for p in sources},train_episodes=60,
                   old_registry=str(OLD_RELEASES),split="train",sustained_frames=SUSTAINED,
                   continuation_offset=AFTER,plus_inputs=0,new_actions=0))


def summarize_event(okay,contact,goal_valid,coordinates,goal):
    support = okay & (contact==0) & goal_valid
    left = len(support)
    while left and support[left-1]:
        left-=1
    length = len(support)-left
    raw_step = left+1 if length else None
    return dict(goal=goal,onset=raw_step,detached_tail_frames=length,
                sustained=length>=SUSTAINED,short_observed_tail=2<=length<SUSTAINED,
                terminal_predicate=bool(goal_valid[-1]),terminal_contact=int(contact[-1]),
                relative_xyz=coordinates[left].tolist() if length else None)


def prepare_episode(env,raw_model,vendor):
    from v318_original_grasp_events import labels

    xml = raw_model.decode() if isinstance(raw_model,bytes) else raw_model
    env.reset_from_xml_string(labels.probe.relocated(xml,vendor/"libero/libero"))


def observe(env,frames,registered,limits):
    from v318_original_grasp_events import labels
    from v149_background_contact_replay.replay import Trace
    from robosuite.utils.transform_utils import quat2axisangle

    trace = Trace(env)
    goals = trace.goals
    assert len(goals)==2 and all(g[0]=="on" for g in goals)
    bodies = [trace.names.index(trace.subject_bodies[g[1]]) for g in goals]
    roles = [(env.env.object_states_dict[g[1]],env.env.object_states_dict[g[2]]) for g in goals]
    okay,contacts,truth,relative = [],[],[],[]
    for f,raw in enumerate(frames[1:],start=1):
        obs=env.set_init_state(raw)
        wrist=np.r_[obs["robot0_eef_pos"],quat2axisangle(obs["robot0_eef_quat"].copy()),obs["robot0_gripper_qpos"]]
        okay.append(bool(labels.qualified(wrist,registered[f-1],limits)))
        trace.record(env,None)
        _,bits,_,goals_true = trace.samples.pop()
        contacts.append([bits[i] for i in bodies])
        truth.append(goals_true)
        relative.append([(a.get_geom_state()["pos"]-b.get_geom_state()["pos"]).tolist() for a,b in roles])
    okay,contacts,truth,relative = (np.array(x) for x in (okay,contacts,truth,relative))
    events=[summarize_event(okay,contacts[:,i],truth[:,i],relative[:,i],goal) for i,goal in enumerate(goals)]
    first, = [e for e in events if e["goal"][1]=="porcelain_mug_1"]
    early = first["onset"]+AFTER if first["sustained"] else None
    companion_index, = [i for i,g in enumerate(goals) if g[1]!="porcelain_mug_1"]
    handoff = None
    if early is not None and early<=len(okay) and okay[early-1]:
        handoff=dict(raw_frame=early,companion_done=bool(truth[early-1,companion_index]))
    return dict(events=events,handoff=handoff,qualified_frames=int(okay.sum()),sampled_frames=len(okay))


def run(plan,task,out):
    import h5py
    from research_week_20261204.scene_visual.validate import RangeFile, prepare_simulator_logging
    from v318_original_grasp_events import labels

    locked=read(plan)
    assert all(filehash(Path(p))==h for p,h in locked["sources"].items())
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    old={r["episode"]:r["qualifying"] for r in read(OLD_RELEASES)["rows"] if r["task"]==task}
    specification=labels.checked()["tasks"][str(task)]
    bank=BANK/f"task_{task}"
    ids=set(read(bank/"verified.json")["train_ids"])
    assert ids==old.keys()
    vendor=Path(labels.probe.mine.VENDOR)
    sys.path.insert(0,str(vendor))
    os.environ["LIBERO_CONFIG_PATH"]=str(ROOT/"phase1/configs/libero")
    prepare_simulator_logging(out.parent/f"phase_sim_{os.environ['SLURM_JOB_ID']}_{task}")
    from libero.libero.envs.env_wrapper import ControlEnv

    env=ControlEnv(specification["bddl"],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7)
    env.reset()
    rows=[]
    try:
        with (
            np.load(bank/"library.npz",allow_pickle=False) as train,
            RangeFile(specification["url"],byte_limit=384*1024**2) as stream,
            h5py.File(stream,"r") as database,
        ):
            for item in specification["records"]:
                episode=item["episode"]
                if episode not in ids:
                    continue
                assert item["split"]=="train"
                raw=database["data"][item["raw_demo"]]
                actions=raw["actions"][:]
                states=raw["states"][:]
                registered=train[f"e{episode}_pose"]
                np.testing.assert_array_equal(actions[1:],train[f"e{episode}_cmd"])
                assert len(registered)==len(states)-1
                prepare_episode(env,raw.attrs["model_file"],vendor)
                result=observe(env,states,registered,specification["limits"])
                for event in result["events"]:
                    event["old_event_registered"]=any(r["goal"]==event["goal"] for r in old[episode])
                rows.append(dict(task=task,episode=episode,**result))
                print("ORIGINAL",task,episode,result["qualified_frames"],
                      [(x["goal"][1],x["detached_tail_frames"]) for x in result["events"]],flush=True)
            transferred=stream.downloaded
    finally:
        env.close()
    assert len(rows)==len(ids) and {r["episode"] for r in rows}==ids
    write(out,dict(task=task,plan=filehash(plan),rows=rows,range_bytes=transferred,
                   new_policy_rollouts=0,plus_inputs=0,training_updates=0))


def report(job):
    unique=set()
    roles=Counter()
    results=[]
    total_bytes=0
    expected=read(HERE/"clean_phase_recovery_lock.json")
    for task in PHASES:
        path=HERE/f"phase_{job}_{task}.json"
        data=read(path)
        assert data["plan"]==filehash(HERE/"clean_phase_recovery_lock.json") and data["task"]==task
        assert data["plus_inputs"]==data["new_policy_rollouts"]==0
        total_bytes+=data["range_bytes"]
        for row in data["rows"]:
            assert row["episode"] not in unique
            unique.add(row["episode"])
            for e in row["events"]:
                key=(task,e["goal"][1])
                roles[key+("original_qualifying",)] += e["old_event_registered"]
                roles[key+("predicate_sustained",)] += e["sustained"]
                roles[key+("predicate_short_tail",)] += e["short_observed_tail"]
                roles[key+("sustained_without_old_label",)] += e["sustained"] and not e["old_event_registered"]
                roles[key+("terminal_predicate",)] += e["terminal_predicate"]
            results.append(row)
    assert len(unique)==expected["train_episodes"]
    handoffs={task:sum(r["task"]==task and r["handoff"] is not None and not r["handoff"]["companion_done"]
                       for r in results) for task in PHASES}
    summary={"task_"+str(t)+"/"+role:{m:roles[t,role,m] for m in (
        "original_qualifying","predicate_sustained","predicate_short_tail",
        "sustained_without_old_label","terminal_predicate")} for t,role in sorted({k[:2] for k in roles})}
    total=dict(job=job,episodes=len(unique),roles=summary,pending_companion_at_handoff=handoffs,
               total_range_bytes=total_bytes,training_updates=0,plus_inputs=0,rows=results)
    write(HERE/"clean_phase_recovered.json",total)
    print(summary,handoffs)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--freeze",type=Path)
    parser.add_argument("--plan",type=Path)
    parser.add_argument("--task",type=int)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--report",type=int)
    a=parser.parse_args()
    if a.freeze:
        freeze(a.freeze)
    elif a.report:
        report(a.report)
    else:
        run(a.plan,a.task,a.out)
