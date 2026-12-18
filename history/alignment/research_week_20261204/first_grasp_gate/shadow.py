"""Read the first-grasp monitor from a complete, already scored comparison panel."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import os
import sys

import numpy as np

from ..camera_geometry_gate.qualify import read,sha,write
from ..layout_support_diagnostic.broad_failure_stages import PANEL,RECEIPTS
from .fit import DETECTOR,FIT,HERE
from .monitor import PACKET,check_window,decision

PLAN=HERE/"panel_lock.json"
QUALIFIED=HERE/"clean_verified.json"
SHARDS=12


def freeze():
    from ..clean_appearance_router import fresh_panel_plan

    fit=read(FIT)
    clean=read(QUALIFIED)
    panel=read(PANEL)
    evidence=read(RECEIPTS)
    assert clean["fit"]==sha(FIT) and clean["plus_training_inputs"]==fit["plus_training_inputs"]==0
    assert evidence["paired_cases"]==320 and evidence["scored_rollouts"]==640 and evidence["lock"]==sha(PANEL)
    sources={str(p):sha(p) for p in (FIT,QUALIFIED,DETECTOR,PANEL,RECEIPTS,Path(__file__),HERE/"monitor.py",
                                       HERE/"protocol.md",HERE/"SHADOW.sbatch")}
    mapping=Path(fresh_panel_plan.checked_lock()["instruction_map"])
    sources[str(mapping)]=sha(mapping)
    records={}
    for file,h in evidence["receipts"].items():
        r=read(Path(file))
        if r["condition"]!="router":
            continue
        cid=r["case"]
        assert r["execution"]==evidence["lock"] and sha(Path(file))==h
        assert cid in panel["records"] and cid not in records
        record=panel["records"][cid]["case"]
        records[cid]=dict(case=record,receipt=file,digest=h,actor=r["choice"])
    assert len(records)==320
    shards=[sorted(records)[i::SHARDS] for i in range(SHARDS)]
    write(PLAN,dict(sources=sources,records=records,shards=shards,checkpoint=panel["checkpoint"],mapping=str(mapping),
                    new_policy_rollouts=0,plus_training_inputs=0,scope="Already scored official Long development comparisons"))


def prefix_pose(case,env_type,actions,receipt,stop):
    from expanded_plus.environment import hash_array,official_state
    from evaluation_exposure.smoke_layout_reset import WARMUP,digest_array
    from robosuite.utils.transform_utils import quat2axisangle

    def observe(obs):
        return np.concatenate([obs["robot0_eef_pos"],quat2axisangle(obs["robot0_eef_quat"]),
                               obs["robot0_gripper_qpos"]]).astype(np.float32)

    env=env_type(bddl_file_name=case["virtual_bddl"],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    try:
        assert env.noise==case["expected_noise_code"]
        env.noise=0
        env.seed(case["seed"])
        env.reset()
        env.set_init_state(official_state(case))
        for _ in range(10):
            obs,_,_,_=env.step(WARMUP)
        p=receipt.with_name("initial_sim_state.npy")
        r=read(receipt)
        assert sha(p)==r["assets"][p.name]
        np.testing.assert_array_equal(env.get_sim_state(),np.load(p,allow_pickle=False))
        assert digest_array(env.get_sim_state())==r["first"]["post_warmup_simulator_state_sha256"]
        poses=[observe(obs)]
        assert hash_array(poses[0])==r["first"]["proprio_sha256"]
        for step,act in enumerate(actions[:stop],1):
            obs,_,done,_=env.step(act.tolist())
            assert not (done or env.check_success())
            if step%PACKET==0:
                poses.append(observe(obs))
        return poses
    finally:
        env.close()


def checked():
    p=read(PLAN)
    assert p["new_policy_rollouts"]==p["plus_training_inputs"]==0
    assert all(sha(Path(k))==h for k,h in p["sources"].items())
    return p


def work(shard,out):
    import torch
    from expanded_plus.protocol import CONFIG,VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and os.environ["MUJOCO_GL"]=="disable"
    plan=checked()
    fit=read(FIT)
    detector=read(DETECTOR)
    tasks=read(Path(plan["mapping"]))["instruction_map"]
    eligible=set(read(QUALIFIED)["eligible"])
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ["LIBERO_CONFIG_PATH"]=str(CONFIG)
    sys.path.insert(0,str(VENDOR))
    from libero.libero.envs import env_wrapper

    torch.set_num_threads(1)
    rows=[]
    for cid in plan["shards"][shard]:
        record=plan["records"][cid]
        p=Path(record["receipt"])
        r=read(p)
        case=record["case"]
        assert sha(p)==record["digest"] and r["case"]==cid
        task=tasks.get(r["first"]["instruction"])
        row=dict(case=cid,task=task, category=case["category"],actor=r["choice"],original=r["success"],
                 receipt=str(p),switch=None)
        if r["choice"]!="retrieval" or task not in eligible:
            row["reason"]="inactive_context"
        else:
            file=p.with_name("actions.npy")
            assert sha(file)==r["assets"][file.name]
            actions=np.load(file,allow_pickle=False)
            assert actions.shape==(r["steps"],7)
            limit=fit["horizons"][str(task)]
            horizon=check_window(actions[:,6],limit)
            if horizon is None or horizon[-1]>=len(actions):
                row["reason"]="no_live_check"
            else:
                poses=prefix_pose(case,env_wrapper.ControlEnv,actions,p,horizon[-1])
                state=decision(actions[:,6],poses,limit,detector,fit["floors"][str(task)])
                assert state["tick"]==horizon[-1]
                row.update(monitor=state,reason="evaluated",check_observation=poses[-1].tolist(),
                           switch=state["tick"] if state["would_return"] else None)
        rows.append(row)
        print(cid,row["reason"],row["switch"],flush=True)
    write(out/"verified.json",dict(lock=sha(PLAN),shard=shard,rows=rows,plus_training_inputs=0,new_policy_rollouts=0))


def report(out):
    plan=checked()
    rows=[]
    sources={}
    for shard in range(SHARDS):
        p,=HERE.glob(f"shadow_{shard}_CPU_*/verified.json")
        result=read(p)
        assert result["lock"]==sha(PLAN) and result["shard"]==shard
        assert [r["case"] for r in result["rows"]]==plan["shards"][shard]
        assert result["plus_training_inputs"]==result["new_policy_rollouts"]==0
        rows.extend(result["rows"])
        sources[str(p)]=sha(p)
    assert len(rows)==320
    counts=Counter()
    for r in rows:
        counts[r["category"]]+=r["switch"] is not None
    write(out,dict(lock=sha(PLAN),sources=sources,rows=rows,switches=dict(counts),new_policy_rollouts=0,plus_training_inputs=0))
    print("Changed actor opportunities, no new outcomes",dict(counts),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","run","report"))
    p.add_argument("--out",type=Path)
    p.add_argument("--shard",type=int)
    a=p.parse_args()
    if a.mode=="freeze":
        freeze()
    elif a.mode=="run":
        work(a.shard,a.out)
    else:
        report(a.out)
