"""Evaluate the frozen clean readout against archived Plus background control traces."""

from argparse import ArgumentParser
from pathlib import Path
import os
import sys

import numpy as np
from scipy.special import expit

from v33.common import ROOT, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v149_background_contact_replay.replay import Trace
from v166_clean_object_motion_readout.probe import read

from . import contact_observability as probe
from .contact_replan import replan_features


BASE = probe.BASE / "background_transfer"
PLAN = BASE / "plan.json"
OLD = ROOT / "alignment/v208_query_free_background_mechanics"


def freeze():
    model=probe.BASE/"replan_readback.json"
    receipt=read(model)
    assert receipt["original_clean_only"] and receipt["policy_updates"]==receipt["new_rollouts"]==0
    assert receipt["coverage_step"]==8 and receipt["fit_results"]["replan_history"]["fixed_decision_threshold"]==.5
    cases=[]
    for i in range(2):
        folder=OLD/f"part{i}"
        archive=read(folder/"plan.json")
        for arm, records in archive["records"].items():
            for key,r in records.items():
                case=r["case"]
                if case["category"]!="Background Textures":
                    continue
                contacts,=folder.glob(f"GPU_*/{arm}/{key}/contact_trace.json")
                initial=Path(r["actions"]).with_name("initial_sim_state.npy")
                cases.append(dict(arm=arm,record=r,contact_path=str(contacts),contact_sha256=sha(contacts),
                                  initial=str(initial),initial_sha256=sha(initial)))
    assert len(cases)==80 and len({(r["arm"],r["record"]["case"]["case_id"]) for r in cases})==80
    files=(Path(__file__),BASE/"REPLAY_CPU.sbatch",BASE/"AUDIT_CPU.sbatch",model,OLD/"part0/plan.json",OLD/"part1/plan.json")
    out=dict(utc=now(),cases=cases,frozen_clean_readout=str(model),only_mechanistic_evaluation=True,
             no_fit_on_plus=True,decision_threshold=.5,max_initial_residual=1e-10,max_object_residual=1e-5,
             sources={str(p):sha(p) for p in files})
    out["identity_sha256"]=digest(out)
    assert not PLAN.exists();write(PLAN,out)
    print(PLAN,out["identity_sha256"],flush=True)


def plan():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert p["no_fit_on_plus"] and all(sha(f)==h for f,h in p["sources"].items())
    return p


def episode(item,env_type,root,settings,model):
    import torch
    from robosuite.utils.transform_utils import quat2axisangle

    record=item["record"];case=record["case"];spec=case["spec"]
    spec_name=spec["name"]
    assert sha(record["actions"])==record["actions_sha256"] and sha(record["metadata"])==record["metadata_sha256"]
    assert sha(item["contact_path"])==item["contact_sha256"] and sha(item["initial"])==item["initial_sha256"]
    archived=read(item["contact_path"]);actual_actions=np.load(record["actions"],allow_pickle=False)
    assert actual_actions.shape==(record["steps"],7) and np.isin(actual_actions[:,6],(-1,1)).all()
    init=root/"init_files/libero_10"/(spec["base_task_name"]+".pruned_init")
    actual_raw=torch.load(init,map_location="cpu",weights_only=False)[spec["init_state_id"]]
    archived_raw=read(Path(record["actions"]).with_name("raw_initial_state_guard.json"))
    from v33.evaluate import array_hash
    assert archived_raw["passed"] and archived_raw["canonical_float64_sha256"]==array_hash(np.asarray(actual_raw,dtype=np.float64))
    bddl=root/"bddl_files/libero_10"/(spec_name+".bddl")
    np.random.seed(7);torch.manual_seed(7)
    env=env_type(str(bddl),has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    states=[]
    try:
        env.seed(7);env.reset();env.set_init_state(actual_raw)
        for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
        physical=env.sim.get_state().flatten()
        historical=np.load(item["initial"],allow_pickle=False)
        assert physical.shape==historical.shape
        initial=float(np.abs(physical-historical).max())
        trace=Trace(env);trace.record(env,None)
        for cmd in actual_actions:
            states.append(np.r_[obs["robot0_eef_pos"],quat2axisangle(obs["robot0_eef_quat"].copy()),obs["robot0_gripper_qpos"]])
            obs,_,done,_=env.step(cmd.tolist())
            trace.record(env,bool(cmd[6]>0))
        success=bool(env.check_success())
    finally:
        env.close()
    assert trace.names==archived["subjects"] and trace.movable==archived["movable"]
    measured_xyz,saved_xyz=(np.asarray([row[2] for row in data]) for data in (trace.samples,archived["samples"]))
    contact=np.asarray([row[1] for row in trace.samples]);saved=np.asarray([row[1] for row in archived["samples"]])
    distance=float(np.abs(measured_xyz-saved_xyz).max())
    mismatch=int(np.count_nonzero(contact!=saved))
    passes=(initial<=settings["max_initial_residual"] and distance<=settings["max_object_residual"]
            and mismatch==0 and success==record["success"])
    result=dict(case=case["case_id"],arm=item["arm"],replay_eligible=passes,initial_distance=initial,
                object_path_distance=distance,contact_elements_different=mismatch,archived_terminal_match=success==record["success"],rows=[])
    if not passes:
        return result
    truth=(contact[:,trace.movable]==3)
    states=np.asarray(states,dtype=np.float32)
    longest=0
    for i,command in enumerate(actual_actions):
        if i>=16 and i%8==0 and i+2<len(truth) and longest>=6:
            stable=bool((truth[i] & (truth[i:i+3].sum(axis=0)>=2)).any())
            x=np.asarray(replan_features(states,i,longest))
            p=float(expit(((x-model["center"])/model["scale"])@model["coefficient"]+model["bias"]))
            result["rows"].append(dict(frame=i,held=int(stable),score=p))
        longest=longest+1 if command[6]>0 else 0
    return result


def run(task):
    from simulator_logging import prepare_simulator_logging

    p=plan();model=read(p["frozen_clean_readout"])["fit_results"]["replan_history"]
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    job=os.environ["SLURM_JOB_ID"]
    out=BASE/f"CPU_{job}_t{task:02d}";out.mkdir()
    vendor=ROOT/"alignment/vendor/LIBERO-plus"
    os.environ["LIBERO_CONFIG_PATH"]=str(ROOT/"alignment/configs/libero_plus")
    sys.path.insert(0,str(vendor));prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv
    cases=[r for r in p["cases"] if r["record"]["case"]["task_index"]==task]
    assert len(cases)==8
    rows=[]
    for item in cases:
        value=episode(item,ControlEnv,vendor/"libero/libero",p,model)
        rows.append(value)
        print("ARCHIVED_REPLAY",value["case"],value["arm"],value["replay_eligible"],len(value["rows"]),flush=True)
    write(out/"completed.json",dict(utc=now(),job=job,plan=p["identity_sha256"],task=task,cases=rows,
                                   fitted_on_plus=False,policy_updates=0,new_scored_rollouts=0))


def audit():
    p=plan(); jobs=read(BASE/"submission.json")
    all_cases=[];sources={}
    for task in range(10):
        array=jobs["replay_smoke"] if task==0 else jobs["replay_array"]
        assert observe(f"{array}_{task}")==("COMPLETED","0:0")
        f,=BASE.glob(f"CPU_*_t{task:02d}/completed.json")
        d=read(f);assert d["plan"]==p["identity_sha256"] and d["task"]==task
        assert d["policy_updates"]==d["new_scored_rollouts"]==0 and not d["fitted_on_plus"]
        all_cases.extend(d["cases"]);sources[str(f)]=sha(f)
    assert len(all_cases)==len({(r["case"],r["arm"]) for r in all_cases})==80
    eligible=[r for r in all_cases if r["replay_eligible"]]
    windows=[w for r in eligible for w in r["rows"]]
    y=np.asarray([r["held"] for r in windows]);prob=np.asarray([r["score"] for r in windows])
    measured=probe.metrics(y,prob) if len(set(y))==2 else None
    output=BASE/"verified.json";assert not output.exists()
    write(output,dict(utc=now(),physical_replays=len(all_cases),eligible=len(eligible),detector_windows=len(windows),
                      stable_class_fraction=float(y.mean()) if len(y) else None,metrics=measured,plan=p["identity_sha256"],
                      source_sha256=sources,fitted_on_plus=False,new_scored_rollouts=0,cases=all_cases))
    print(output,len(eligible),len(windows),measured,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    op=cli.add_mutually_exclusive_group(required=True)
    op.add_argument("--freeze",action="store_true");op.add_argument("--task",type=int,choices=range(10));op.add_argument("--audit",action="store_true")
    args=cli.parse_args()
    if args.freeze: freeze()
    elif args.audit: audit()
    else: run(args.task)
