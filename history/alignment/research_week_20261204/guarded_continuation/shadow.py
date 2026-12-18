"""Run the frozen grasp monitor on exact prior observations without changing actions."""

from argparse import ArgumentParser
from pathlib import Path
import os
import sys

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..camera_geometry_gate import camera_closedloop as camera
from ..clean_appearance_router import official_failure_replay as replay
from ..registered_continuation import experiment as registered
from ..residual_goal_readout import oracle
from ..sensor_continuation import evaluate as sensor
from ..sensor_continuation.physics import paths
from .calibrate import HERE, DETECTOR, PACKET
from .clean_validate import CAL
from .monitor import Monitor


def shadow(mode,out):
    import torch
    from expanded_plus.environment import hash_array
    from expanded_plus.protocol import CONFIG,VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    calibration=read(CAL)
    assert calibration["plus_training_inputs"]==0
    assert all(sha(Path(p))==h for p,h in calibration["sources"].items())
    sensor.locked()
    _,_,_,_,actor=camera.inputs()
    tasks=read(Path(actor["instruction_map"]))["instruction_map"]
    report=sensor.HERE/f"{mode}_verified.json"
    scored=read(report)
    assert scored["lock"]==sha(sensor.LOCK)
    assert scored["plus_training_inputs"]==0
    prior_rows={}
    if mode=="full":
        previous,=HERE.glob("shadow_smoke_CPU_*/verified.json")
        pilot=read(previous)
        assert pilot["calibration"]==sha(CAL) and pilot["source_summary"]==sha(sensor.HERE/"smoke_verified.json")
        prior_rows={r["case"]:r for r in pilot["rows"]}
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0,str(VENDOR))
    os.environ["LIBERO_CONFIG_PATH"]=str(CONFIG)
    torch.set_num_threads(1)
    from libero.libero.envs import env_wrapper
    from robosuite.utils.transform_utils import quat2axisangle

    rows=[]
    _,cases,_=registered.control.reference.get_cases()
    for row in scored["rows"]:
        if row["case"] in prior_rows:
            item=prior_rows[row["case"]]
            assert item["actuated_receipt"]==row.get("receipt")
            if "actuated_receipt_sha256" in item:
                assert item["actuated_receipt_sha256"]==sha(Path(row["receipt"]))
            rows.append(item)
            continue
        if not row["packets"]:
            rows.append(dict(case=row["case"],switch=None,reason="no_continuation",actuated_receipt=row.get("receipt")))
            continue
        fragments=[p["step"] for p in row["packets"] if p["stage"].startswith("fragment")]
        if not fragments:
            rows.append(dict(case=row["case"],switch=None,reason="no_fragment_entry",actuated_receipt=row["receipt"]))
            continue
        model=read(DETECTOR)
        decision=row["decision"]
        task=tasks[row["first"]["instruction"]]
        target=tuple(decision["selected"])
        donor,=(d for d in oracle.donor_fragments(task)[target]
                if d["e"]==decision["donor"] and [d["start"],d["stop"]]==decision["window"])
        guard=Monitor(donor,calibration["floors_m"].get(f"{task}/{target[1]}"),model)
        start=fragments[0]
        observed=[]

        class Recorder(env_wrapper.ControlEnv):
            def step(self, action):
                observation,reward,done,info=super().step(action)
                pose=np.concatenate([observation["robot0_eef_pos"],quat2axisangle(observation["robot0_eef_quat"]),
                                     observation["robot0_gripper_qpos"]]).astype(np.float32)
                observed.append(pose)
                return observation,reward,done,info

        cid=row["case"]
        origin=Path(row["receipt"])
        verify=replay.replay(cases[cid],paths(origin),Recorder)
        pose=observed[9:]
        assert len(observed)==verify["steps"]+10 and len(pose)==verify["steps"]+1
        assert hash_array(pose[0])==row["first"]["proprio_sha256"]
        check_by=None
        for step in range(start,verify["steps"],PACKET):
            if guard.observe(step-start,pose[step]):
                check_by=step
                break
        result=dict(case=cid,switch=check_by,entry=start,monitor=guard.certificate,
                    actuated_receipt=str(origin),actuated_receipt_sha256=sha(origin),
                    check_observation=None if guard.certificate is None else pose[start+guard.certificate["index"]].tolist())
        rows.append(result)
        print(cid,result["switch"],result["monitor"],flush=True)
    assert {r["case"] for r in rows}=={r["case"] for r in scored["rows"]}
    write(out/"verified.json",dict(mode=mode,source_summary=sha(report), calibration=sha(CAL),
          rows=rows, plus_training_inputs=0,new_policy_rollouts=0,switches=sum(r["switch"] is not None for r in rows)))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("smoke","full"))
    p.add_argument("out",type=Path)
    a=p.parse_args()
    shadow(a.mode,a.out)
