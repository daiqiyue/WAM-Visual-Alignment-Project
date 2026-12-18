"""Replay both archived command streams to localize four-step score changes."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v33.evaluate import array_hash
from v149_background_contact_replay.replay import Trace
from v227_clean_metric_geometry.depth import read
from v243_target_approach import replay as target_anchor
from v289_observation_refresh import closed_loop as refresh


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
VENDOR = ROOT / "phase1/vendor/LIBERO"
ARMS = ("native", "refresh")


def artifact(folder, score, steps, actions_hash, case):
    meta = read(folder/"metadata.json")
    assert meta["status"] == "completed" and meta["success"] is score and meta["steps"] == steps and not meta["exceptions"]
    assert sha(folder/"actions.npy") == actions_hash
    raw,canonical = (read(folder/f) for f in ("raw_initial_state_guard.json","canonical_start_guard.json"))
    assert raw["passed"] and canonical["passed"]
    assert canonical["actual"] == read(case["canonical_start_reference"])
    assert array_hash(np.load(folder/"initial_sim_state.npy",allow_pickle=False)) == canonical["actual"]["post_warmup_simulator_state_sha256"]
    return dict(path=str(folder),score=score,steps=steps,action_sha256=actions_hash,termination=meta["termination_reason"])


def freeze(snapshot):
    assert not PLAN.exists()
    locked,protocol = refresh.checked()
    source = read(snapshot)
    assert source["plan"] == locked["identity_sha256"] and source["only_cases_completed_so_far"]
    assert source["metrics"]["Clean"]["n"] == 20 and source["metrics"]["plus"]["n"] == 95
    original = {r["case_id"]:r for r in read(refresh.ANCHOR)["rows"] if r["arm"] == "query_free_wrist_alignment"}
    all_cases = {r["case_id"]:r for r in protocol["cases"]}
    targets = read(target_anchor.PLAN)["cases"]
    selected = [r for r in source["rows"] if r["suite"] == "plus" and r["refresh"] != r["native"]]
    assert len(selected) == source["metrics"]["plus"]["gains"]+source["metrics"]["plus"]["regressions"] == 16
    files = {Path(__file__), BASE/"REPLAY_CPU.sbatch", BASE/"AUDIT_CPU.sbatch", snapshot, refresh.PLAN,
             refresh.ANCHOR, target_anchor.PLAN, Path(target_anchor.__file__)}
    rows = {}
    files.add(Path(sys.modules[Trace.__module__].__file__))
    for old in selected:
        cid = old["case_id"]
        case,q = all_cases[cid],original[cid]
        task,init = case["task_index"],case["spec"]["init_state_id"]
        key = f"clean_t{task:02d}_i{init:02d}"
        target = targets[key]["target"]
        assert q["checkpoint_sha256"] == locked["checkpoint"]["receipt"]["sha256"] and bool(q["success"]) is old["native"]
        new, = refresh.OUT.glob(f"shard*/{cid}")
        pair = dict(native=artifact(Path(q["metadata"]).parent,old["native"],old["native_steps"],q["executed_action_array_sha256"],case),
                    refresh=artifact(new,old["refresh"],old["refresh_steps"],old["executed_sha256"],case))
        roots = VENDOR/"libero/libero"
        basename = case["spec"]["base_task_name"]
        bddl,init_file = roots/"bddl_files/libero_10"/f"{basename}.bddl",roots/"init_files/libero_10"/f"{basename}.pruned_init"
        files.update((bddl,init_file,Path(case["canonical_start_reference"])))
        for arm in pair.values():
            folder = Path(arm["path"])
            files.update(folder/f for f in ("actions.npy","metadata.json","initial_sim_state.npy","raw_initial_state_guard.json"))
        rows[cid] = dict(case=case,target=target,initial=str(init_file),bddl=str(bddl),records=pair)
    p = dict(utc=now(),snapshot=str(snapshot),case_count=len(rows),only_archived_actions=True,only_mechanics=True,
             no_plus_fit=True,no_policy_rollouts=True,selection="all outcome-discordant Plus cases in the independently checked 95-case snapshot",
             rules=dict(sustained_bilateral_samples=3,motion_metres=.02,closure_min_commands=4),
             rows=rows,sources={str(f):sha(f) for f in sorted(files)})
    p["identity_sha256"] = digest(p)
    write(PLAN,p)
    print("REPLAY_LOCKED",p["identity_sha256"], sorted({x["case"]["task_index"] for x in rows.values()}),flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k != "identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items()) and p["only_archived_actions"] and p["no_policy_rollouts"]
    return p


def first(arr):
    hit=np.flatnonzero(arr)
    return int(hit[0]) if len(hit) else None


def simulate(entry, record, d):
    import torch
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    case = entry["case"]
    initial = torch.load(entry["initial"],map_location="cpu",weights_only=False)[case["spec"]["init_state_id"]]
    folder = Path(record["path"])
    assert array_hash(np.asarray(initial,dtype=np.float64)) == read(folder/"raw_initial_state_guard.json")["canonical_float64_sha256"]
    cmd = np.load(folder/"actions.npy",allow_pickle=False)
    assert cmd.shape == (record["steps"],7) and np.isin(cmd[:,6],(-1,1)).all() and np.isfinite(cmd).all()
    observation = np.load(folder/"initial_sim_state.npy",allow_pickle=False)
    env = ControlEnv(entry["bddl"],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    try:
        seed=case["spec"]["policy_seed"]
        np.random.seed(seed); torch.manual_seed(seed)
        env.seed(seed); env.reset(); env.set_init_state(initial)
        for _ in range(10):
            obs,_,_,_ = env.step([0,0,0,0,0,0,-1])
        start = env.sim.get_state().flatten()
        delta = float(np.max(np.abs(start-observation)))
        assert delta < 1e-10
        state = np.r_[obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()),obs["robot0_gripper_qpos"]].astype(np.float32)
        assert array_hash(state) == read(case["canonical_start_reference"])["proprio_sha256"]
        trace = Trace(env)
        index = trace.names.index(entry["target"])
        assert trace.movable[index]
        trace.record(env,None)
        for i,x in enumerate(cmd,1):
            _,_,done,_ = env.step(x.tolist())
            trace.record(env,bool(x[6]>0))
            if done or all(trace.samples[-1][-1]):
                assert i == len(cmd)
        assert bool(env.check_success()) is record["score"]
        contact = np.array([s[1][index] for s in trace.samples])
        pos = np.array([s[2][index] for s in trace.samples])
        goals = np.array([s[-1] for s in trace.samples])
        both_closed = (contact[1:]==3)&(cmd[:,6]>0)
        bilateral = first(np.convolve(both_closed.astype(int),np.ones(3,dtype=int),mode="valid")==3)
        close = first(np.convolve((cmd[:,6]>0).astype(int),np.ones(4,dtype=int),mode="valid")==4)
        event = dict(first_contact=first(contact!=0),sustained_bilateral=bilateral+1 if bilateral is not None else None,
             sustained_closure=close+1 if close is not None else None,moved_2cm=first(np.linalg.norm(pos-pos[0],axis=1)>.02),
             goal_steps=[first(col) for col in goals.T],initial_sim_max_delta=delta,steps=len(cmd),same_recorded_outcome=True)
        trace.save(d)
        return event
    finally:
        env.close()


def run(task):
    from simulator_logging import prepare_simulator_logging

    p=checked()
    selected={k:v for k,v in p["rows"].items() if v["case"]["task_index"]==task}
    assert selected and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    job=os.environ["SLURM_JOB_ID"]
    out=BASE/f"CPU_{job}_t{task:02}"
    out.mkdir()
    os.environ["LIBERO_CONFIG_PATH"]=str(ROOT/"phase1/configs/libero")
    sys.path.insert(0,str(VENDOR))
    prepare_simulator_logging(out)
    rows={}
    for case,entry in selected.items():
        events={}
        for arm,record in entry["records"].items():
            trace=out/f"{case}_{arm}.json"
            event=simulate(entry,record,trace)
            events[arm]=dict(event,trace=str(trace),sha256=sha(trace),command_sha256=record["action_sha256"])
        rows[case]=events
        print("ARCHIVED_CHANGE_REPLAY",case, {k:{s:v[s] for s in ("first_contact","sustained_bilateral","moved_2cm")} for k,v in events.items()},flush=True)
    write(out/"completed.json",dict(utc=now(),plan=p["identity_sha256"],task=task,job=job,rows=rows,new_scored_rollouts=0))


def audit(parent):
    p=checked()
    tasks=sorted({v["case"]["task_index"] for v in p["rows"].values()})
    target=",".join(f"{parent}_{i}" for i in tasks)
    text=subprocess.check_output(["sacct","-X","-n","-P","-j",target,"-o","JobID,JobIDRaw,State,ExitCode"],text=True)
    jobs={int(display.split("_")[1]):raw for display,raw,state,code in (line.split("|") for line in text.splitlines())
          if (state,code)==("COMPLETED","0:0")}
    assert set(jobs)==set(tasks)
    rows={}
    for task,job in jobs.items():
        r=read(BASE/f"CPU_{job}_t{task:02}/completed.json")
        assert r["task"]==task and r["job"]==job and r["plan"]==p["identity_sha256"] and r["new_scored_rollouts"]==0
        assert not rows.keys()&r["rows"].keys()
        rows.update(r["rows"])
    assert set(rows)==set(p["rows"])
    outcomes=Counter()
    result=[]
    for case,events in rows.items():
        q=p["rows"][case]
        for arm,event in events.items():
            assert event["same_recorded_outcome"] and sha(event["trace"])==event["sha256"]
            assert event["command_sha256"]==q["records"][arm]["action_sha256"]
        in_winner=next(k for k in ARMS if q["records"][k]["score"])
        in_loser=next(k for k in ARMS if k!=in_winner)
        category=q["case"]["category"]
        for key in ("first_contact","sustained_bilateral","moved_2cm"):
            if events[in_winner][key] is not None and events[in_loser][key] is None:
                outcomes[f"{in_loser}_missing_{key}"]+=1
        result.append(dict(case_id=case,category=category,winning_arm=in_winner,target=q["target"],events=events))
    write(BASE/"verified.json",dict(utc=now(),plan=p["identity_sha256"],pairs=len(result),
          no_policy_updates=True,no_new_scored_rollouts=True,stage_missing_counts=dict(outcomes),rows=result))
    print(outcomes,flush=True)


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run","audit"))
    parser.add_argument("value")
    args=parser.parse_args()
    {"freeze":lambda:freeze(Path(args.value)),"run":lambda:run(int(args.value)),"audit":lambda:audit(args.value)}[args.stage]()
