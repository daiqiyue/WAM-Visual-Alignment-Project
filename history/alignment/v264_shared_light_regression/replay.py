"""Recover task stages from all archived lighting executions for the affected task."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v224_pose_surface_prior.paired_progress import ANCHOR, IDENTITY, NATIVE, load_proofs
from v227_clean_metric_geometry.depth import read
from v243_target_approach import replay as clean
from v253_dino_wrist_action_bias.paired_prefix import state_and_command
from v258_wrist_bias_background_replay import replay as physical


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
TASK = 3
RECORDS = {"original_10k": ANCHOR.parent, "matched_15k": NATIVE,
           "gallery": BASE.parent / "v259_gallery_attention/development",
           "aligned_15k": BASE.parent / "v248_wrist_target_residual/development"}


def freeze():
    assert not PLAN.exists()
    signed = (Path(__file__), BASE / "REPLAY_CPU.sbatch", Path(physical.__file__), clean.PLAN)
    sources = {str(f): sha(f) for f in signed}
    variants = {}
    protocols = set()
    for name, directory in RECORDS.items():
        variants[name], plan, source = load_proofs(directory)
        protocols.add(plan["protocol"])
        sources.update(source)
    assert len(protocols) == 1
    defaults = read(clean.PLAN)
    keys = [k for k, row in variants["original_10k"].items() if row["task_index"] == TASK and row["category"] == "Light Conditions"]
    assert len(keys) == 4
    cases = []
    for case in keys:
        arms = {name: rows[case] for name, rows in variants.items()}
        ref = arms["original_10k"]
        canonical = defaults["cases"][f"clean_t{TASK:02d}_i{ref['init_state_id']:02d}"]
        for f in (canonical["init"], canonical["bddl"]):
            assert sha(f) == defaults["sources"][f]
            sources[f] = defaults["sources"][f]
        first = None
        for row in arms.values():
            assert all(row[k] == ref[k] for k in (*IDENTITY, "perturbation"))
            folder, state, _, _, _ = state_and_command(row)
            if first is None:
                first = state
            assert state == first
            assert row["steps"] > 0
            for f in (folder / n for n in ("actions.npy", "metadata.json", "canonical_start_guard.json", "initial_sim_state.npy")):
                sources[str(f)] = sha(f)
        cases.append(dict(case=case, arms=arms, base={k: canonical[k] for k in ("init", "bddl", "raw", "target")}))
    p = dict(utc=now(), only_existing_policy_commands=True, task=TASK, perturbation_class="Light Conditions",
             selected="all four accepted lighting cases for the affected task, include both initializations and variants",
             cases=cases, sources=sources)
    p["identity_sha256"] = digest(p)
    write(PLAN, p)
    print(p["identity_sha256"], keys, flush=True)


def run(index):
    from simulator_logging import prepare_simulator_logging

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and "SLURM_JOB_ID" in os.environ
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert p["only_existing_policy_commands"] and all(sha(f) == h for f, h in p["sources"].items())
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT / "phase1/configs/libero")
    sys.path.insert(0, str(clean.VENDOR))
    out = BASE / f"CPU_{os.environ['SLURM_JOB_ID']}_{index}"
    out.mkdir()
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv

    trial = p["cases"][index]
    replayed = {}
    for label, row in trial["arms"].items():
        folder = Path(row["metadata"]).parent
        commands = np.load(folder / "actions.npy", allow_pickle=False)
        assert commands.shape == (row["steps"], 7) and np.isfinite(commands).all()
        env = ControlEnv(trial["base"]["bddl"], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
        try:
            replayed[label] = physical.replay(env, trial["base"], row)
        finally:
            env.close()
    write(out / "completed.json", dict(utc=now(), status="completed", case=trial["case"], arm=replayed, plan=p["identity_sha256"],
                                       policy_updates=0, new_rollouts=0))
    print(trial["case"], {k: (v["final_goals"], v["first_goal_true"]) for k, v in replayed.items()}, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--case-index", type=int, choices=range(4))
    a = p.parse_args()
    freeze() if a.freeze else run(a.case_index)
