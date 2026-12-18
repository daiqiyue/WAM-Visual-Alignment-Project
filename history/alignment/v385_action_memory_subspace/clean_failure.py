"""Replay existing commands for the single clean regression without policy inference."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v227_clean_metric_geometry.depth import read
from v243_target_approach import replay as archive
from v253_dino_wrist_action_bias.paired_prefix import state_and_command
from v258_wrist_bias_background_replay import replay as physics
from v372_background_regression_replay.replay import milestones


BASE = Path(__file__).resolve().parent
ARM_NAMES = ("action_subspace", "variance_subspace")
NATIVE = BASE.parent / "v184_query_free_wrist_policy/development/verified_shard0.json"


def run():
    from simulator_logging import prepare_simulator_logging

    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and os.environ["MUJOCO_GL"]=="disable"
    proof_path = BASE/"verified_clean20_both_20261122.json"
    proof = read(proof_path)
    (case,) = proof["comparisons"]["action_vs_variance_same_cases"]["Clean"]["losses"]
    assert case=="clean_t02_i08"
    paths = {arm:BASE/arm/"development"/arm/"verified_shard0.json" for arm in ARM_NAMES}
    paths["native_v184"] = NATIVE
    rows = {label:next(r for r in read(path)["rows"] if r["case_id"]==case) for label,path in paths.items()}
    files = [Path(__file__),BASE/"CLEAN_FAILURE.sbatch",Path(physics.__file__),Path(archive.__file__),
             archive.PLAN,proof_path,*paths.values()]
    families = read(archive.PLAN)
    original = families["cases"][case]
    for field in ("trace","init","bddl"):
        path = original[field]; assert sha(path)==families["sources"][path]; files.append(Path(path))
    starts, actual_commands = {},{}
    for label,row in rows.items():
        folder,starts[label],*_ = state_and_command(row)
        assert row["task_index"]==2 and row["init_state_id"]==8 and row["policy_seed"]==7
        files.extend(folder/k for k in ("canonical_start_guard.json","metadata.json","initial_sim_state.npy","actions.npy"))
        actual_commands[label] = np.load(folder/"actions.npy",allow_pickle=False)
    assert all(s==starts["native_v184"] for s in starts.values())
    raw = actual_commands["native_v184"]
    action = actual_commands["action_subspace"]
    assert np.array_equal(actual_commands["variance_subspace"],raw)
    first_change = next(i for i,(a,b) in enumerate(zip(action,raw)) if not np.array_equal(a,b))
    assert first_change==16
    plan = dict(case=case,seed=7,rows=rows,sources={str(f):sha(f) for f in sorted(set(files))},
                first_action_change_index=first_change,recorded_commands_only=True)
    plan["identity_sha256"] = digest(plan)
    out = BASE/f"CPU_{os.environ['SLURM_JOB_ID']}_clean_failure"; out.mkdir()
    write(out/"plan.json",plan)
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT/"phase1/configs/libero")
    sys.path.insert(0,str(archive.VENDOR))
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv

    old_trace = archive.Trace
    results = {}
    for label,row in rows.items():
        traces = []

        class Capture(old_trace):
            def __init__(self,env):
                super().__init__(env)
                traces.append(self)

        env = ControlEnv(original["bddl"],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
        try:
            reference = read(original["trace"]) if label=="native_v184" else None
            with patch.object(archive,"Trace",Capture):
                report = physics.replay(env,original,row,exact_trace=reference)
        finally:
            env.close()
        (trace,) = traces
        trace.save(out/f"{label}_physical_trace.json")
        result = milestones(trace.samples,trace.names,trace.movable,trace.goals,row)
        assert result["first_goal_true"] == report["first_goal_true"]
        results[label] = dict(result,start_max_abs=report["start_max_abs"],archive_exact=report["baseline_trace_verified"])
        print(label,results[label],flush=True)
    assert results["native_v184"]["success"] and results["variance_subspace"]["success"] and not results["action_subspace"]["success"]
    write(out/"completed.json",dict(utc=now(),source_plan=plan["identity_sha256"],case=case,first_action_change_index=first_change,
                                    results=results,optimizer_updates=0,new_policy_rollouts=0))


if __name__=="__main__":
    run()
