"""Check where the current best policy falls short on every fixture-task Plus case."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys

from v33.common import ROOT, digest, now, sha, write
from v224_pose_surface_prior.paired_progress import ANCHOR, load_proofs
from v227_clean_metric_geometry.depth import read
from v243_target_approach import replay as clean
from v253_dino_wrist_action_bias.paired_prefix import state_and_command
from v258_wrist_bias_background_replay import replay as physical


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
BACKGROUND = BASE.parent / "v265_clean_fixture_stage/archived_background_stages.json"
LIGHTING = BASE.parent / "v264_shared_light_regression/verified.json"
TASKS = (3, 9)


def freeze():
    assert not PLAN.exists()
    ref, baseline, sources = load_proofs(ANCHOR.parent)
    old = read(clean.PLAN)
    backgrounds, light = read(BACKGROUND), read(LIGHTING)
    assert backgrounds["source_sha256"] == sha(clean.PLAN)
    assert all(sha(f) == h for f, h in light["source_sha256"].items())
    past = {r["case"]: r for r in backgrounds["rows"]}
    for r in light["rows"]:
        q = r["arm"]["original_10k"]
        indices = {g[0].lower(): i for i, g in enumerate(q["goals"])}
        past[r["case"]] = dict(case=r["case"], task=3, success=bool(q["success"]),
                               final={k: q["final_goals"][i] for k, i in indices.items()},
                               first={k: q["first_goal_true"][i] for k, i in indices.items()})
    files = (Path(__file__), BASE / "REPLAY_CPU.sbatch", BASE / "AUDIT_CPU.sbatch", BACKGROUND, LIGHTING,
             clean.PLAN, Path(physical.__file__), ANCHOR)
    sources.update({str(f): sha(f) for f in files})
    missing = []
    selected = [r for r in ref.values() if r["suite"] == "plus" and r["task_index"] in TASKS]
    assert len(selected) == 24 and len(past) == 12 and set(past) <= {r["case_id"] for r in selected}
    for row in selected:
        key, task = row["case_id"], row["task_index"]
        if key in past:
            assert past[key]["task"] == task and past[key]["success"] == bool(row["success"])
            continue
        original = old["cases"][f"clean_t{task:02d}_i{row['init_state_id']:02d}"]
        for path in (original["init"], original["bddl"]):
            assert sha(path) == old["sources"][path]
            sources[path] = old["sources"][path]
        f, _, _, _, _ = state_and_command(row)
        for name in ("actions.npy", "initial_sim_state.npy", "canonical_start_guard.json", "metadata.json"):
            sources[str(f / name)] = sha(f / name)
        missing.append(dict(record=row, base={k: original[k] for k in ("init", "bddl", "raw", "target")}))
    p = dict(utc=now(), protocol=baseline["protocol"], results_reused=past, pending_replay=missing,
             case_index={r["case_id"]: {k: r[k] for k in ("category", "task_index", "success", "steps")} for r in selected},
             only_archived_outputs=True, no_policy_training=True, sources=sources)
    p["identity_sha256"] = digest(p)
    write(PLAN, p)
    print(p["identity_sha256"], len(past), len(missing), flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert p["only_archived_outputs"] and p["no_policy_training"] and all(sha(f) == h for f, h in p["sources"].items())
    return p


def run(shard):
    from simulator_logging import prepare_simulator_logging

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and "SLURM_JOB_ID" in os.environ
    p = checked()
    out = BASE / f"CPU_{os.environ['SLURM_JOB_ID']}_{shard}"
    out.mkdir()
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT / "phase1/configs/libero")
    sys.path.insert(0, str(clean.VENDOR))
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv

    results = []
    for item in p["pending_replay"][shard::4]:
        r, b = item["record"], item["base"]
        env = ControlEnv(b["bddl"], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
        try:
            a = physical.replay(env, b, r)
        finally:
            env.close()
        slots = {g[0].lower(): i for i, g in enumerate(a["goals"])}
        assert set(slots) == {"close", "in"} and a["success"] == r["success"] and a["steps"] == r["steps"]
        result = dict(case=r["case_id"], task=r["task_index"], success=bool(r["success"]),
                      final={k: a["final_goals"][i] for k, i in slots.items()}, first={k: a["first_goal_true"][i] for k, i in slots.items()})
        results.append(result)
        print(result, flush=True)
    write(out / "completed.json", dict(utc=now(), plan=p["identity_sha256"], shard=shard, results=results,
                                       policy_training=0, new_policy_rollouts=0))


def audit(array):
    p = checked()
    table = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", array, "-o", "JobID,JobIDRaw,State,ExitCode"], text=True)
    jobs = {name: (raw, state, code) for name, raw, state, code in (line.split("|") for line in table.splitlines() if line)}
    data = dict(p["results_reused"])
    sources = {}
    for i in range(4):
        raw, state, code = jobs[f"{array}_{i}"]
        assert (state, code) == ("COMPLETED", "0:0")
        f = BASE / f"CPU_{raw}_{i}/completed.json"
        sources[str(f)] = sha(f)
        report = read(f)
        assert report["plan"] == p["identity_sha256"] and report["shard"] == i and report["new_policy_rollouts"] == report["policy_training"] == 0
        assert [r["case"] for r in report["results"]] == [r["record"]["case_id"] for r in p["pending_replay"][i::4]]
        for r in report["results"]:
            assert r["case"] not in data
            data[r["case"]] = r
    assert set(data) == set(p["case_index"]) and len(data) == 24
    groups = {}
    for task in TASKS:
        rows = [r for r in data.values() if r["task"] == task]
        assert all(r["success"] == bool(p["case_index"][r["case"]]["success"]) for r in rows)
        groups[str(task)] = dict(cases=len(rows), success=sum(r["success"] for r in rows),
                                never_placed=sum(r["first"]["in"] is None for r in rows),
                                placed_but_never_closed=sum(r["first"]["in"] is not None and r["first"]["close"] is None for r in rows),
                                placed_but_unfinished=sum(r["first"]["in"] is not None and not r["success"] for r in rows))
    write(BASE / "verified.json", dict(utc=now(), status="completed", plan=p["identity_sha256"], results=groups, rows=data, sources=sources,
                                        added_policy_rollouts=0))
    print(groups, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "audit"))
    cli.add_argument("key", nargs="?")
    a = cli.parse_args()
    if a.stage == "freeze":
        freeze()
    elif a.stage == "run":
        run(int(a.key))
    else:
        audit(a.key)
