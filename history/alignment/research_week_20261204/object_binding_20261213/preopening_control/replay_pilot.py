"""Score the physical effect of the already executed pilot tapes without vision."""

from argparse import ArgumentParser
import os
from pathlib import Path
import random
import sys
from zipfile import ZipFile

import numpy as np

from anchor_replay import initial
from continue_native import write
from evaluate import COHORT, PLAN, SUPPORT
from gate import FIRST
from restart_registry import SOURCE_ARCHIVE, read
from verify import validate_case


def replay(env_type, entry, state, commands, record):
    import torch
    from evaluation_exposure.smoke_layout_reset import WARMUP
    from expanded_plus.environment import official_state
    from v149_background_contact_replay.replay import Trace

    case = entry["item"]["case"]
    seed = case["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = env_type(bddl_file_name=case["virtual_bddl"], has_renderer=False, has_offscreen_renderer=False,
                   use_camera_obs=False)
    try:
        assert env.noise == case["expected_noise_code"] == 0
        env.seed(seed)
        env.reset()
        env.set_init_state(official_state(case))
        for _ in range(10):
            env.step(WARMUP)
        np.testing.assert_array_equal(env.get_sim_state(), state)
        trace = Trace(env)
        trace.record(env, None)
        attr = env.env.object_states_dict
        first = trace.goals.index(list(FIRST))
        mug = trace.names.index(trace.subject_bodies[FIRST[1]])
        opening = record["opening"]
        start = None if record["event"] is None else record["event"]["packet_step"]
        end = None if opening is None else opening["executed"]
        snapshots = {}
        for i, action in enumerate(commands):
            if i == start or i == end:
                p = np.asarray(attr[FIRST[1]].get_geom_state()["pos"])
                q = np.asarray(attr[FIRST[2]].get_geom_state()["pos"])
                snapshots[str(i)] = dict(relative_m=(p - q).tolist(), target_contact=int(trace.samples[-1][1][mug]),
                                         mug_on_plate=bool(trace.samples[-1][3][first]))
            _, _, done, _ = env.step(action.tolist())
            trace.record(env, bool(action[6] > 0))
            if done or env.check_success():
                assert i + 1 == len(commands)
        assert bool(env.check_success()) == record["success"]
        ids = np.asarray([(s[1][mug], s[3][first], all(s[3][j] for j in range(len(s[3])) if j != first))
                          for s in trace.samples], dtype=np.uint8)
        return snapshots, ids
    finally:
        env.close()


def run(paths, out):
    from expanded_plus.protocol import CONFIG, VENDOR

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    sys.path.insert(0, str(VENDOR))
    os.environ["LIBERO_CONFIG_PATH"] = str(CONFIG)
    from libero.libero.envs.env_wrapper import ControlEnv
    assert Path(sys.modules[ControlEnv.__module__].__file__).resolve().is_relative_to(VENDOR)
    support = {r["task"]: r["reference"] for r in read(SUPPORT)["references"] if tuple(r["role"]) == FIRST and r["reference"]}
    plan = read(PLAN)
    cohort = read(COHORT)
    summary = []
    with ZipFile(SOURCE_ARCHIVE) as archive:
        for folder in paths:
            result = validate_case(folder, plan, cohort, support)
            entry = cohort["cases"][result["case"]]
            assert result["case"] in plan["pilot"]
            state = initial(archive, entry["item"])
            arms = {}
            for arm in set(result["sources"].values()):
                arm_record = read(folder / f"{arm}.json")
                with np.load(folder / f"{arm}.npz", allow_pickle=False) as file:
                    snapshot, physical = replay(ControlEnv, entry, state, file["actions"], arm_record)
                    np.testing.assert_array_equal(physical, file["physical"])
                arms[arm] = snapshot
            summary.append(dict(case=result["case"], arms=arms, sources=result["sources"], actuation=result["event"],
                                exact_contact_and_goal_trace=True))
            print(result["case"], arms, flush=True)
    write(out, dict(new_policy_rollouts=0, protected_cases_read=0, rows=summary))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("folders", type=Path, nargs="+")
    args = cli.parse_args()
    run(args.folders, args.out)
