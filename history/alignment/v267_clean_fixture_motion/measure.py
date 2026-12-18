"""Build wider causal-window fixture labels from the original clean demonstrations."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v212_clean_bilateral_grasp_targets import labels
from v227_clean_metric_geometry.depth import read
from v265_clean_fixture_stage import mine


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
REGISTRATION = BASE.parent / "v169_clean_object_coverage"
HORIZON = 16
STRIDE = 4
THRESHOLD = .05


def windows(trajectory, valid):
    gaps = np.array([row[2] for row in trajectory])
    for t in range(8, len(trajectory)-HORIZON, STRIDE):
        if not valid[t-8] or not valid[t:t+HORIZON+1].all():
            continue
        placed, closed, gap = trajectory[t]
        movement = float(gap-gaps[t:t+HORIZON+1].min())
        assert movement >= 0
        yield dict(frame=t, placed=placed, closed=closed, joint_gap=gap, max_gap_reduction=movement,
                   approaching_closed=movement >= THRESHOLD)


def freeze():
    assert not PLAN.exists()
    old = mine.checked()
    split_file = ROOT / "dataset_split_v3.json"
    split = {r["episode_index"]: (r["split"], r["task_index"]) for r in read(split_file)["episodes"]}
    files = [Path(__file__), BASE / "REPLAY_CPU.sbatch", BASE / "AUDIT_CPU.sbatch", split_file, mine.PLAN, Path(mine.__file__), Path(labels.__file__)]
    tasks = {}
    for task in mine.TASKS:
        key = f"t{task:02d}"
        registered = REGISTRATION / f"plan_{key}.json"
        p = read(registered)
        assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
        assert p["only_original_clean"] and p["no_policy_updates"]
        spec = p["tasks"][key]
        cases = spec["records"]
        actual = {r["episode"]: (r["split"], task) for r in cases}
        assert actual == {i: v for i, v in split.items() if v[1] == task}, (task, spec["unmatched"])
        fixture = old["tasks"][str(task)]
        assert p["settings"] == fixture["settings"] and p["admission"] == fixture["admission"]
        files.append(registered)
        tasks[str(task)] = {**fixture, "cases": cases, "episodes": dict(Counter(r["split"] for r in cases))}
    fixture = [(False, False, 1-min(i/32,.8)) for i in range(40)]
    options = list(windows(fixture, np.ones(40, dtype=bool)))
    assert options[0]["frame"] == 8 and options[0]["approaching_closed"] and options[-1]["frame"] % STRIDE == 0
    p = dict(utc=now(), original_clean_only=True, future_joint_is_label_only=True, tasks=tasks, stride=STRIDE,
             joint_horizon=HORIZON, motion_threshold=THRESHOLD, pane="current fixture gap, official In/Close and future maximum closure movement",
             sources={str(f): sha(f) for f in files})
    p["identity_sha256"] = digest(p)
    write(PLAN, p)
    print(p["identity_sha256"], {k: v["episodes"] for k, v in tasks.items()}, flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert p["original_clean_only"] and p["future_joint_is_label_only"] and all(sha(f) == h for f, h in p["sources"].items())
    return p


def run(index):
    from simulator_logging import prepare_simulator_logging

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and "SLURM_JOB_ID" in os.environ
    p = checked()
    task = mine.TASKS[index//mine.PARTS]
    spec = p["tasks"][str(task)]
    out = BASE / f"CPU_{os.environ['SLURM_JOB_ID']}_{index}"
    out.mkdir()
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT / "phase1/configs/libero")
    sys.path.insert(0, str(mine.VENDOR))
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv

    env = ControlEnv(spec["bddl"], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    env.seed(spec["settings"]["seed"])
    rows = []
    try:
        place, close, joint, address, span = mine.predicates(env)
        for case in spec["cases"][index%mine.PARTS::mine.PARTS]:
            states = []

            def observe(env, trace):
                flags = [bool(env.env._eval_predicate(g)) for g in (place, close)]
                states.append([*flags, float(abs(env.sim.data.qpos[address])/span)])
                return np.full((len(trace.names), 2, 3), np.nan)

            with patch.object(labels, "side_points", observe):
                observed = labels.original_run(env, case, spec["settings"], spec["admission"])
            assert len(states) == case["clean_steps"] and np.isfinite([r[2] for r in states]).all()
            accepted = bool(observed["completed"])
            targets = list(windows(states, observed["pose"])) if accepted else []
            rows.append(dict(episode=case["episode"], split=case["split"], task=task, endpoint_verified=accepted, rows=targets))
            print("FIXTURE_MOTION_LABELS", task, case["episode"], accepted, len(targets), flush=True)
    finally:
        env.close()
    write(out / "completed.json", dict(utc=now(), plan=p["identity_sha256"], index=index, joint=joint, rows=rows, policy_rollouts=0))


def audit(array):
    p = checked()
    table = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", array, "-o", "JobID,JobIDRaw,State,ExitCode"], text=True)
    jobs = {name: (raw, state, code) for name, raw, state, code in (line.split("|") for line in table.splitlines() if line)}
    data, files = [], {}
    for i in range(mine.PARTS*len(mine.TASKS)):
        raw, state, code = jobs[f"{array}_{i}"]
        assert (state, code) == ("COMPLETED", "0:0")
        f = BASE / f"CPU_{raw}_{i}/completed.json"
        files[str(f)] = sha(f)
        r = read(f)
        assert r["plan"] == p["identity_sha256"] and r["index"] == i and r["policy_rollouts"] == 0
        task = mine.TASKS[i//mine.PARTS]
        assert [t["episode"] for t in r["rows"]] == [s["episode"] for s in p["tasks"][str(task)]["cases"][i%mine.PARTS::mine.PARTS]]
        for item in r["rows"]:
            for row in item["rows"]:
                assert row["frame"] % STRIDE == 0 and row["approaching_closed"] == (row["max_gap_reduction"] >= THRESHOLD)
        data.extend(r["rows"])
    assert len({r["episode"] for r in data}) == len(data) == 69
    scopes = {}
    for split in ("train", "validation"):
        scopes[split] = {}
        for task in mine.TASKS:
            rows = [r for r in data if r["task"] == task and r["split"] == split]
            scopes[split][str(task)] = dict(episodes=len(rows), endpoint_verified=sum(r["endpoint_verified"] for r in rows),
                windows=sum(len(r["rows"]) for r in rows), pending_windows=sum(w["placed"] and not w["closed"] for r in rows for w in r["rows"]),
                closure_motion_windows=sum(w["approaching_closed"] for r in rows for w in r["rows"]),
                episodes_with_closure_motion=sum(any(w["approaching_closed"] for w in r["rows"]) for r in rows))
    write(BASE / "verified.json", dict(utc=now(), status="completed", plan=p["identity_sha256"], scopes=scopes, rows=data,
                                       sources=files, original_clean_only=True, policy_rollouts=0))
    print(scopes, flush=True)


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
