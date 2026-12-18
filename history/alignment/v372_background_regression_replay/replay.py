"""Locate regressions by replaying fixed, already-scored simulator commands."""

from argparse import ArgumentParser
from collections import Counter
from math import dist
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from v33.common import ROOT, digest, now, sha, write
from v243_target_approach import replay as archive
from v253_dino_wrist_action_bias.paired_prefix import state_and_command
from v258_wrist_bias_background_replay import replay as physics
from v227_clean_metric_geometry.depth import read


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
SHARDS = (1, 2)
ARMS = {
    "v184": BASE.parent / "v184_query_free_wrist_policy/development",
    "strict": BASE.parent / "v367_clean_static_background/development/static_background",
    "robust": BASE.parent / "v368_clean_robust_background/development/robust_background",
}
IDENTITY = ("case_id", "task_index", "category", "suite", "perturbation", "init_state_id",
            "policy_seed", "checkpoint_sha256", "protocol_sha256")


def completed(jobs):
    listing = subprocess.check_output(
        ["sacct", "-X", "-nP", "-j", ",".join(jobs), "-o", "JobID,JobIDRaw,State,ExitCode"], text=True)
    return {job: raw for job, raw, state, code in (line.split("|") for line in listing.splitlines())
            if (state, code) == ("COMPLETED", "0:0")}


def freeze():
    assert not PLAN.exists()
    refs = read(archive.PLAN)
    files = [Path(__file__), BASE / "CPU.sbatch", Path(physics.__file__), archive.PLAN,
             Path(archive.__file__), Path(sys.modules[archive.Trace.__module__].__file__)]
    plans, proofs = {}, {}
    for arm, directory in ARMS.items():
        plan = directory / "plan.json"
        files.append(plan)
        plans[arm] = read(plan)
        proofs[arm] = []
        for shard in SHARDS:
            file = directory / f"verified_shard{shard}.json"
            files.append(file)
            record = read(file)
            assert record["eval_plan_sha256"] == plans[arm]["identity_sha256"]
            assert [r["case_id"] for r in record["rows"]] == plans[arm]["cases"][20 * shard:20 * (shard + 1)]
            proofs[arm].append(record)
    jobs = [str(p["job"]) for group in proofs.values() for p in group]
    assert len(set(jobs)) == 6 and set(jobs) == completed(jobs).keys()
    assert all(p["cases"] == plans["v184"]["cases"] for p in plans.values())
    rows = {arm: {r["case_id"]: r for p in proofs[arm] for r in p["rows"]
                  if r["category"] == "Background Textures"} for arm in ARMS}
    assert len(rows["v184"]) == 12 and all(v.keys() == rows["v184"].keys() for v in rows.values())
    selected = []
    for case, ref in rows["v184"].items():
        original = refs["cases"][case]
        base = {k: original[k] for k in ("trace", "init", "bddl", "raw", "target")}
        assert ref["executed_action_array_sha256"] == original["actions_sha256"]
        assert ref["steps"] == original["steps"] and bool(ref["success"]) == original["success"]
        for key in ("trace", "init", "bddl"):
            path = Path(base[key])
            assert sha(path) == refs["sources"][str(path)]
            files.append(path)
        arms, starts = {}, {}
        for arm in ARMS:
            r = rows[arm][case]
            assert tuple(r[k] for k in IDENTITY) == tuple(ref[k] for k in IDENTITY)
            folder, starts[arm], *_ = state_and_command(r)
            files.extend(folder / f for f in ("actions.npy", "initial_sim_state.npy",
                          "canonical_start_guard.json", "metadata.json"))
            arms[arm] = r
        assert starts["v184"] == starts["strict"] == starts["robust"]
        selected.append(dict(case=case, task=ref["task_index"], base=base, arms=arms))
    assert Counter(r["task"] for r in selected) == {0: 4, 1: 4, 2: 4}
    plan = dict(utc=now(), prefix_plus_shards=list(SHARDS), original_commands_only=True,
                rows=selected, sources={str(f): sha(f) for f in sorted(set(files))})
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print(plan["identity_sha256"], len(selected), flush=True)


def checked():
    p = read(PLAN)
    assert p["original_commands_only"] and p["prefix_plus_shards"] == list(SHARDS)
    assert digest({k: v for k, v in p.items() if k != "identity_sha256"}) == p["identity_sha256"]
    assert all(sha(f) == h for f, h in p["sources"].items())
    return p


def first(flags):
    return next((i for i, flag in enumerate(flags) if flag), None)


def sustained(flags, length):
    run = 0
    for i, active in enumerate(flags):
        run = run + 1 if active else 0
        if run == length:
            return i - length + 1
    return None


def milestones(samples, subjects, movable, goals, expected):
    assert len(samples) == expected["steps"] + 1 and samples[0][0] is None
    success = bool(expected["success"])
    assert all(samples[-1][-1]) == success
    events = {}
    for j, (name, is_movable) in enumerate(zip(subjects, movable, strict=True)):
        if not is_movable:
            continue
        start = samples[0][2][j]
        moves = [dist(start, s[2][j]) for s in samples]
        events[name] = dict(finger_contact=first(s[1][j] != 0 for s in samples),
                            bilateral_contact=first(s[1][j] == 3 for s in samples),
                            sustained_grasp=sustained((s[0] and s[1][j] == 3 for s in samples), 3),
                            moves_2cm=first(x >= .02 for x in moves), max_move_m=max(moves))
    ever = [first(s[-1][i] for s in samples) for i in range(len(goals))]
    return dict(success=success, steps=expected["steps"], events=events,
                first_sustained_close=sustained((bool(s[0]) for s in samples), 4),
                goals=goals, first_goal_true=ever, final_goals=samples[-1][-1])


def stage(result):
    events = result["events"].values()
    moved = any(x["moves_2cm"] is not None for x in events)
    if result["success"]:
        return "success"
    if any(x["sustained_grasp"] is not None and x["moves_2cm"] is not None for x in events):
        return "grasp_and_object_movement_without_completion"
    if moved:
        return "object_movement_without_confirmed_grasp"
    if any(x["sustained_grasp"] is not None for x in events):
        return "grasp_without_2cm_movement"
    if any(x["finger_contact"] is not None for x in events):
        return "contact_without_sustained_grasp_or_movement"
    return "no_movable_goal_contact"


def run(task):
    from simulator_logging import prepare_simulator_logging

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.environ["MUJOCO_GL"] == "disable"
    p = checked()
    out = BASE / f"CPU_{os.environ['SLURM_JOB_ID']}_{task}"
    out.mkdir()
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT / "phase1/configs/libero")
    sys.path.insert(0, str(archive.VENDOR))
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv

    base_trace = archive.Trace
    rows = []
    for case in (r for r in p["rows"] if r["task"] == task):
        source = read(case["base"]["trace"])
        result = {"v184": milestones(source["samples"], source["subjects"], source["movable"],
                                     source["goals"], case["arms"]["v184"])}
        for arm in ("strict", "robust"):
            trace = []

            class Capture(base_trace):
                def __init__(self, env):
                    super().__init__(env)
                    trace.append(self)

            env = ControlEnv(case["base"]["bddl"], has_renderer=False,
                             has_offscreen_renderer=False, use_camera_obs=False)
            try:
                with patch.object(archive, "Trace", Capture):
                    replayed = physics.replay(env, case["base"], case["arms"][arm])
            finally:
                env.close()
            (captured,) = trace
            assert captured.names == source["subjects"] and captured.goals == source["goals"]
            assert captured.subject_bodies == source["subject_bodies"]
            result[arm] = milestones(captured.samples, captured.names, captured.movable, captured.goals,
                                     case["arms"][arm])
            assert replayed["first_goal_true"] == result[arm]["first_goal_true"]
            result[arm]["initial_state_max_abs"] = replayed["start_max_abs"]
        labels = {arm: stage(value) for arm, value in result.items()}
        rows.append(dict(case=case["case"], task=task, reference_subject=case["base"]["target"],
                         stages=labels, measured=result))
        print(case["case"], labels, flush=True)
    assert len(rows) == 4
    write(out / "completed.json", dict(utc=now(), plan=p["identity_sha256"], task=task, rows=rows,
                                       replayed_commands_only=True, training_updates=0, new_policy_rollouts=0))


def audit(job):
    p = checked()
    task_jobs = [f"{job}_{i}" for i in range(3)]
    accounting = completed([job])
    assert set(task_jobs) == accounting.keys()
    results, sources = [], {}
    for task, key in enumerate(task_jobs):
        path = BASE / f"CPU_{accounting[key]}_{task}/completed.json"
        d = read(path)
        assert d["replayed_commands_only"] and d["training_updates"] == d["new_policy_rollouts"] == 0
        assert d["plan"] == p["identity_sha256"] and d["task"] == task
        assert [r["case"] for r in d["rows"]] == [r["case"] for r in p["rows"] if r["task"] == task]
        sources[str(path)] = sha(path)
        results.extend(d["rows"])
    indexed = {r["case"]: r for r in p["rows"]}
    for row in results:
        for arm, a in row["measured"].items():
            expected = indexed[row["case"]]["arms"][arm]
            assert (a["success"], a["steps"]) == (bool(expected["success"]), expected["steps"])
            assert stage(a) == row["stages"][arm]
    lost = [r for r in results if r["measured"]["v184"]["success"] and not r["measured"]["robust"]["success"]]
    assert len(lost) == 5
    summary = dict(cases=len(results), regressions=len(lost),
                   all_stages={k: dict(Counter(r["stages"][k] for r in results)) for k in ARMS},
                   regression_stages=dict(Counter(r["stages"]["robust"] for r in lost)))
    write(BASE / "verified.json", dict(utc=now(), job=job, plan=p["identity_sha256"], summary=summary,
                                       rows=results, sources=sources, training_updates=0, new_policy_rollouts=0))
    print(summary, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "audit"))
    cli.add_argument("argument", nargs="?")
    a = cli.parse_args()
    assert sustained([False, True, True, False, True, True, True], 3) == 4
    if a.stage == "freeze":
        freeze()
    elif a.stage == "run":
        run(int(a.argument))
    else:
        audit(a.argument)
