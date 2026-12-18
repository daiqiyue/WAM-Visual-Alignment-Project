"""Independently restore the continuation boundary from archived action bytes."""
from io import BytesIO
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from restart_registry import ARMS, HERE, SOURCE_ARCHIVE, command_digest, digest, read, reconstruct, source_tape

TARGET = ["on","porcelain_mug_1","plate_1"]


def select(registry):
    # Purpose-selected exposed failures, for integration verification only.
    eligible = [r for r in registry["cases"] if r["category"] not in ("Clean","Language Instructions")
                and r["anchors"]["live_goal"]["first_placement_verified"] is True
                and not r["anchors"]["live_goal"]["terminal_success"]
                and r["anchors"]["original"]["first_placement_verified"] is False
                and all(a["restart_commands"] is not None for a in r["anchors"].values())]
    distinct = {}
    for row in sorted(eligible,key=lambda r:r["case"]):
        distinct.setdefault(row["raw_start"],row)
    chosen = list(distinct.values())[:2]
    assert len(chosen)==2
    return chosen


def initial(archive, item):
    raw = archive.read(item["member"])
    assert digest(raw) == item["member_sha256"]
    with ZipFile(BytesIO(raw)) as tape:
        receipt = json.loads(tape.read("verified.json"))
        checkpoint = tape.read("initial_sim_state.npy")
    assert digest(checkpoint)==receipt["assets"]["initial_sim_state.npy"]
    return np.load(BytesIO(checkpoint),allow_pickle=False)


def exact_restart(factory,case,checkpoint,source,arm,anchor):
    import torch
    from expanded_plus.environment import official_state
    from evaluation_exposure.smoke_layout_reset import WARMUP
    from v149_background_contact_replay.replay import Trace

    commands = reconstruct(source,arm)
    stop = anchor["restart_commands"]
    prefix = commands[:stop]
    assert command_digest(prefix)==anchor["restart_prefix_sha256"]
    seed = case["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = factory(bddl_file_name=case["virtual_bddl"],has_renderer=False,has_offscreen_renderer=False,
                  use_camera_obs=False)
    try:
        assert env.noise==case["expected_noise_code"]
        env.noise = 0
        env.seed(seed)
        env.reset()
        env.set_init_state(official_state(case))
        for _ in range(10):
            env.step(WARMUP)
        np.testing.assert_array_equal(env.get_sim_state(),checkpoint)
        trace = Trace(env)
        trace.record(env,None)
        assert len(trace.goals) == 2 and TARGET in trace.goals
        goal = trace.goals.index(TARGET)
        mug_body = trace.names.index(trace.subject_bodies[TARGET[1]])
        pairs = [env.env.object_states_dict[name] for name in TARGET[1:]]
        opening = arm["opportunity"]["opening"]
        for i,command in enumerate(prefix):
            if i==opening:
                for body,field in zip(pairs,("mug","plate")):
                    np.testing.assert_array_equal(body.get_geom_state()["pos"],arm["at_open"][field])
            env.step(command.tolist())
            trace.record(env,bool(command[6]>0))
        assert trace.samples[-1][3][goal] in (True,False)
        stable = all(s[1][mug_body]==0 and s[3][goal] for s in trace.samples[stop-7:stop+1])
        assert stable == anchor["first_placement_verified"]
        return dict(restart_commands=stop,restart_prefix_sha256=command_digest(prefix),
                    restart_simulator_state_sha256=command_digest(env.get_sim_state()),
                    stable_detached=stable,
                    goals=[dict(predicate=p,satisfied=v)
                           for p,v in zip(trace.goals,trace.samples[-1][3],strict=True)],
                    second_goal_satisfied=trace.samples[-1][3][1-goal])
    finally:
        env.close()


def run(out):
    import torch
    from expanded_plus.protocol import CONFIG,VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ["SLURM_JOB_ID"] and os.environ["MUJOCO_GL"]=="disable"
    assert not torch.cuda.is_available()
    plan = read(HERE/"lock.json")
    proof = read(HERE/"verified.json")
    registry = read(HERE/"restart_registry.json")
    assert proof["verified_all"] and registry["source_score_sha256"] == digest((HERE/"verified.json").read_bytes())
    assert digest(SOURCE_ARCHIVE.read_bytes()) == plan["archive_sha256"]
    registry_cases = select(registry)
    expected = {item["case"]["case_id"]:item for group in plan["cases"] for item in group}
    os.environ["LIBERO_CONFIG_PATH"] = str(CONFIG)
    sys.path.insert(0,str(VENDOR))
    torch.set_num_threads(1)
    results = []
    with TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR","/tmp")) as tmp, ZipFile(SOURCE_ARCHIVE) as archive:
        prepare_simulator_logging(Path(tmp)/"simulator")
        from libero.libero.envs import env_wrapper
        for row in registry_cases:
            resource = HERE/row["witness_source"]
            witness, = [r for r in read(resource)["rows"] if r["case"]==row["case"]]
            item = expected[row["case"]]
            source = source_tape(archive,item)
            checkpoint = initial(archive,item)
            results.append(dict(case=row["case"],raw_start=row["raw_start"],arms={}))
            for name in ARMS:
                v = exact_restart(env_wrapper.ControlEnv,item["case"],checkpoint,source,
                                  witness["arms"][name],row["anchors"][name])
                results[-1]["arms"][name] = v
                print(row["case"],name,v["restart_commands"],v["stable_detached"],
                      v["second_goal_satisfied"],flush=True)
    with out.open("x") as f:
        json.dump(dict(job=os.environ["SLURM_JOB_ID"],cases=results,
                       object_pose_inputs="simulator diagnostic only",new_policy_rollouts=0),f,indent=2)


if __name__ == "__main__":
    run(HERE/f"anchor-{os.environ['SLURM_JOB_ID']}.json")
