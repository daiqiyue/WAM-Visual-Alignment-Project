"""Read back task progress and grasp contact on every actuated pilot case."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import os
import sys

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..clean_appearance_router import official_failure_replay as replay
from ..registered_continuation import experiment as registered
from .evaluate import HERE, LOCK, locked


def inspect(trace, step, selected):
    goals = list(map(list,trace.goals))
    role = goals.index(selected)
    arguments = np.asarray([item[-1] for item in trace.samples], dtype=bool)
    timeline = arguments[step:]
    assert len(timeline)
    tracked = trace.names.index(trace.subject_bodies[selected[1]])
    contact = np.asarray([item[1][tracked] for item in trace.samples])
    closed = np.asarray([bool(item[0]) for item in trace.samples])
    active = ((contact == 3)&closed)[step:]
    sustained = np.flatnonzero(active[:-2]&active[1:-1]&active[2:])
    first = np.flatnonzero(timeline[:,role])
    points = np.asarray([item[2][tracked] for item in trace.samples[step:]])
    return dict(goals=goals,at_handoff=timeline[0].tolist(),final=timeline[-1].tolist(),
                selected_missing=not bool(timeline[0,role]),
                preserved_initial_goals=bool(np.all(timeline[:,timeline[0]])),
                selected_first_true=None if not len(first) else int(step+first[0]),
                selected_first_stable_contact=None if not len(sustained) else int(step+sustained[0]),
                subject_body_at_handoff=points[0].tolist(),
                max_subject_displacement_m=float(np.linalg.norm(points-points[0],axis=1).max()))


def paths(receipt):
    proof=read(receipt)
    options={"receipt":receipt, "actions":receipt.with_name("actions.npy"),
             "initial":receipt.with_name("initial_sim_state.npy")}
    for path in list(options.values())[1:]:
        assert sha(path)==proof["assets"][path.name]
    return {key:str(path) for key,path in options.items()}


def run(mode, out, reuse_smoke=None):
    import torch
    from expanded_plus.protocol import CONFIG,VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    locked()
    report=HERE/f"{mode}_verified.json"
    scored=read(report)
    assert scored["lock"]==sha(LOCK)
    previous={}
    if reuse_smoke:
        assert mode=="full"
        smoke=HERE/"smoke_verified.json"
        physics=read(reuse_smoke)
        assert physics["scored_source"]==sha(smoke) and physics["model_lock"]==sha(LOCK)
        assert physics["new_policy_rollouts"]==physics["plus_training_inputs"]==0
        smoke_rows={r["case"]:r for r in read(smoke)["rows"]}
        previous={r["case"]:(r,smoke_rows[r["case"]]) for r in physics["rows"]}
    _,cases,_=registered.control.reference.get_cases()
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0,str(VENDOR))
    os.environ["LIBERO_CONFIG_PATH"]=str(CONFIG)
    torch.set_num_threads(1)
    from libero.libero.envs import env_wrapper

    rows=[]
    reused=[]
    for outcome in scored["rows"]:
        if not outcome["packets"]:
            continue
        cid=outcome["case"]
        decision=outcome["decision"]
        candidate=Path(outcome["receipt"])
        reference=Path(outcome["reference"])
        cases_to_replay=dict(reference=paths(reference),candidate=paths(candidate))
        if cid in previous:
            row, prior=previous[cid]
            assert prior["receipt"]==outcome["receipt"] and prior["reference"]==outcome["reference"]
            assert row["decision"]==decision and prior["assets"]==outcome["assets"]
            rows.append(row)
            reused.append(cid)
            write(out/f"{cid}.json",row)
            continue
        with patch.object(replay,"progress",lambda trace:inspect(trace,decision["step"],decision["selected"])):
            pair={name:replay.replay(cases[cid],path,env_wrapper.ControlEnv) for name,path in cases_to_replay.items()}
        assert pair["candidate"]["at_handoff"]==pair["reference"]["at_handoff"]
        entered=next((p["step"] for p in outcome["packets"] if p["stage"].startswith("fragment")),None)
        row=dict(case=cid,decision=decision,entry_step=entered,pair=pair)
        rows.append(row)
        write(out/f"{cid}.json",row)
        print("Replayed both arms",cid,pair,flush=True)
    write(out/"verified.json",dict(scored_source=sha(report),model_lock=sha(LOCK),rows=rows,
          reused_smoke=reused, smoke_replay_sha256=sha(reuse_smoke) if reused else None,
          new_policy_rollouts=0,plus_training_inputs=0))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("smoke","full"))
    p.add_argument("out",type=Path)
    p.add_argument("--reuse-smoke",type=Path)
    args=p.parse_args()
    run(args.mode,args.out,args.reuse_smoke)
