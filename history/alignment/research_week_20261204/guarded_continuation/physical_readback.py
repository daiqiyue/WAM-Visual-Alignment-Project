"""Verify the acquired object and preserved goals after the actual early return."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import os
import sys

import numpy as np

from ..camera_geometry_gate.qualify import read,sha,write
from ..clean_appearance_router import official_failure_replay as replay
from ..registered_continuation import experiment as registered
from ..sensor_continuation.physics import inspect,paths
from .calibrate import HERE


def run(out):
    import torch
    from expanded_plus.protocol import CONFIG,VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    report=HERE/"direct_smoke_verified.json"
    checked=read(report)
    assert checked["plus_training_inputs"]==0
    _,cases,_=registered.control.reference.get_cases()
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0,str(VENDOR))
    os.environ["LIBERO_CONFIG_PATH"]=str(CONFIG)
    torch.set_num_threads(1)
    from libero.libero.envs import env_wrapper

    rows=[]
    for row in checked["rows"]:
        if not row["receipt"]:
            continue
        guard=read(Path(row["receipt"]))
        controlled=Path(row["receipt"]).with_name("verified.json")
        assert sha(controlled)==guard["rollout"]
        unguarded=Path(guard["original_receipt"])
        detail=read(unguarded)["decision"]
        selected=detail["selected"]
        context={"guarded":paths(controlled),"unguarded":paths(unguarded),"native_continuation":paths(Path(read(unguarded)["reference"]))}
        with patch.object(replay,"progress",lambda trace:inspect(trace,detail["step"],selected)):
            results={a:replay.replay(cases[row["case"]],p,env_wrapper.ControlEnv) for a,p in context.items()}
        assert all(x["at_handoff"]==results["guarded"]["at_handoff"] for x in results.values())
        np.testing.assert_array_equal(np.load(context["guarded"]["actions"],allow_pickle=False)[:guard["switch"]],
                                      np.load(context["unguarded"]["actions"],allow_pickle=False)[:guard["switch"]])
        rows.append(dict(case=row["case"],switch=guard["switch"],selected=selected,actors=results))
        print(row["case"],[(a,v["selected_first_stable_contact"],v["steps"]) for a,v in results.items()],flush=True)
    write(out/"verified.json",dict(source=sha(report),rows=rows,plus_training_inputs=0,new_policy_rollouts=0))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    run(p.parse_args().out)
