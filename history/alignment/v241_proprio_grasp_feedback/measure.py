"""Test whether clean grasp attempts give a usable no-contact feedback signal."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v166_clean_object_motion_readout.probe import read, slurm_done
from v201_clean_foreground_support import masks
from v212_clean_bilateral_grasp_targets import labels


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
DELAY = 8
HISTORY = 3
NO_CONTACT = "no_scene_contact"
BILATERAL = "bilateral_same_graspable"
OTHER = "other_scene_contact"


def observations(closed, qpos, valid, contacts):
    """One read per closure. State at index i is after execution of command i-1."""
    opens = np.flatnonzero(closed & ~np.r_[False, closed[:-1]])
    rows = []
    for start in opens:
        end = start + DELAY
        if end >= len(closed) or not closed[start:end].all():
            continue
        history = slice(end - HISTORY + 1, end + 1)
        if not valid[history].all():
            continue
        local = contacts[history]
        stable_graspable = set.intersection(*(item[1] for item in local))
        category = NO_CONTACT if not any(item[0] for item in local) else (
            BILATERAL if stable_graspable else OTHER
        )
        rows.append(dict(start=int(start), state=int(end), category=category,
                         aperture_mm=float(1000 * np.median(np.abs(np.diff(qpos[history], axis=1))))))
    return rows


def choose(train):
    """Calibrate one fixed aperture threshold from original training episodes."""
    points = sorted({row["aperture_mm"] for row in train})
    for width in reversed(points):
        if score(train, width)["bilateral_false_alarm"] <= .05:
            return width
    return None


def score(rows, width):
    def rate(category):
        episodes = {}
        for row in rows:
            if row["category"] == category:
                events = episodes.setdefault(row["episode"], [])
                events.append(width is not None and row["aperture_mm"] <= width)
        return dict(events=sum(map(len, episodes.values())), episodes=len(episodes),
                    alarms=sum(sum(y) for y in episodes.values()),
                    episode_equal_alarm=float(np.mean([np.mean(y) for y in episodes.values()])) if episodes else None)

    report = {category: rate(category) for category in (NO_CONTACT, BILATERAL, OTHER)}
    return dict(categories=report, bilateral_false_alarm=report[BILATERAL]["episode_equal_alarm"],
                no_contact_recall=report[NO_CONTACT]["episode_equal_alarm"])


def check_logic():
    closes = np.array([0] + [1] * 10 + [0] + [1] * 8 + [0], dtype=bool)
    qpos = np.tile([.01, -.01], (len(closes), 1))
    valid = np.ones(len(closes), dtype=bool)
    contacts = [(False, set())] * 11 + [(True, {"mug"})] * 10
    assert [(r["state"], r["category"], r["aperture_mm"]) for r in
            observations(closes, qpos, valid, contacts)] == [(9, NO_CONTACT, 20.), (20, BILATERAL, 20.)]
    valid[9] = False
    assert len(observations(closes, qpos, valid, contacts)) == 1


def freeze():
    assert not PLAN.exists()
    check_logic()
    original = masks.checked()
    split_file = ROOT / "dataset_split_v3.json"
    split = {int(row["episode_index"]): (row["split"], row["task_index"])
             for row in read(split_file)["episodes"]}
    episodes = {}
    for spec in original["tasks"]:
        for member in spec["cases"]:
            item = member["replay"]
            assert item["episode"] not in episodes
            assert (item["split"], spec["task"]) == split[item["episode"]]
            episodes[item["episode"]] = item["split"]
    sources = (Path(__file__), BASE / "REPLAY_CPU.sbatch", BASE / "SUMMARY_CPU.sbatch",
               Path(labels.__file__), masks.PLAN, split_file)
    plan = dict(utc=now(), original_clean_only=True, parent=original["identity_sha256"],
                episodes=dict(Counter(episodes.values())), command_delay=DELAY, proprio_history=HISTORY,
                holdout_gate=dict(episodes_per_class=15, bilateral_false_alarm_max=.05, no_contact_recall_min=.60),
                sources={str(path): sha(path) for path in sources})
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print("locked", plan["episodes"], plan["identity_sha256"], flush=True)


def checked():
    plan = read(PLAN)
    assert plan["identity_sha256"] == digest({k: v for k, v in plan.items() if k != "identity_sha256"})
    assert all(sha(path) == h for path, h in plan["sources"].items())
    return plan


def sample_episode(env, case, spec):
    import pyarrow.parquet as pq
    from v149_background_contact_replay.replay import touching

    original_side_points = labels.side_points
    contact_frames = []
    model = env.sim.model
    domain = env.env
    # Check all scene objects and fixtures, including distractors. Fixtures that can be
    # operated are protected as contact, even if they are never lifted.
    scene = {**domain.fixtures_dict, **domain.objects_dict}
    names = sorted(scene)
    collision_sets = [{model.geom_name2id(geom) for geom in scene[name].contact_geoms} for name in names]
    assert any(collision_sets)

    def measure(env, trace):
        data = env.sim.data
        pairs = [(data.contact[i].geom1, data.contact[i].geom2) for i in range(data.ncon)]
        bits = touching(pairs, *trace.finger_geoms, collision_sets)
        task_subjects = set(trace.names)
        graspable = {name for name, value in zip(names, bits, strict=True) if value == 3
                     and (name in domain.objects_dict or name in task_subjects)}
        contact_frames.append((any(bits), graspable))
        return original_side_points(env, trace)

    with patch.object(labels, "side_points", measure):
        trace = labels.original_run(env, case, spec["settings"], spec["admission"])
    if not trace["completed"]:
        return False, []
    table = pq.read_table(ROOT / case["original_parquet"], columns=["observation.state", "action"])
    qpos = np.asarray(table["observation.state"].to_pylist())[:, 6:8]
    grip = np.asarray(table["action"].to_pylist())[:, 6]
    assert qpos.shape == (len(contact_frames), 2) and np.isfinite(qpos).all() and np.isin(grip, (0, 1)).all()
    rows = observations(grip == 0, qpos, trace["pose"], contact_frames)
    return True, rows


def replay(task):
    from simulator_logging import prepare_simulator_logging

    assert "SLURM_JOB_ID" in os.environ and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    plan = checked()
    original = masks.checked()
    assert original["identity_sha256"] == plan["parent"]
    spec = original["tasks"][task]
    assert spec["task"] == task
    out = BASE / f"CPU_{os.environ['SLURM_JOB_ID']}_t{task:02d}"
    out.mkdir(exist_ok=False)
    vendor = ROOT / "phase1/vendor/LIBERO"
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT / "phase1/configs/libero")
    sys.path.insert(0, str(vendor))
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv

    bddl = vendor / "libero/libero/bddl_files/libero_10" / f"{spec['bddl']}.bddl"
    env = ControlEnv(str(bddl), has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    env.seed(spec["settings"]["seed"])
    episodes, rows = [], []
    try:
        for member in spec["cases"]:
            case = member["replay"]
            completed, events = sample_episode(env, case, spec)
            identity = dict(episode=case["episode"], split=case["split"], task=task)
            rows.extend(dict(**identity, **event) for event in events)
            episodes.append(dict(**identity, endpoint_verified=completed, events=len(events)))
            if len(episodes) % 5 == 0:
                print("read clean episodes", task, len(episodes), len(rows), flush=True)
    finally:
        env.close()
    write(out / "completed.json", dict(plan=plan["identity_sha256"], task=task, rows=rows,
          episodes=episodes, job=os.environ["SLURM_JOB_ID"], original_clean_only=True))


def summarize():
    plan = checked()
    by_task = {}
    for path in sorted(BASE.glob("CPU_*/completed.json")):
        receipt = read(path)
        assert receipt["plan"] == plan["identity_sha256"] and receipt["original_clean_only"]
        slurm_done(receipt["job"])
        assert receipt["task"] not in by_task
        by_task[receipt["task"]] = (receipt, path)
    assert set(by_task) == set(range(10))
    episodes = {row["episode"]: row for receipt, _ in by_task.values() for row in receipt["episodes"]}
    assert dict(Counter(row["split"] for row in episodes.values())) == plan["episodes"]
    rows = [row for receipt, _ in by_task.values() for row in receipt["rows"]]
    assert len(rows) == len({(row["episode"], row["start"]) for row in rows})
    assert all(episodes[row["episode"]]["endpoint_verified"] for row in rows)
    calibration, held = ([row for row in rows if row["split"] == name] for name in ("train", "validation"))
    width = choose(calibration) if set(row["category"] for row in calibration) >= {BILATERAL, NO_CONTACT} else None
    training, holdout = score(calibration, width), score(held, width)
    gate = plan["holdout_gate"]
    qualified = (width is not None and min(holdout["categories"][c]["episodes"] for c in (NO_CONTACT, BILATERAL))
                 >= gate["episodes_per_class"] and holdout["bilateral_false_alarm"] <= gate["bilateral_false_alarm_max"]
                 and holdout["no_contact_recall"] >= gate["no_contact_recall_min"])
    result = dict(status="completed", plan=plan["identity_sha256"], width_mm=width,
                  calibration=training, holdout=holdout, qualified=qualified, replay_episodes=len(episodes),
                  verified_endpoints=sum(row["endpoint_verified"] for row in episodes.values()),
                  new_policy_updates=0, scored_rollouts=0, shared_bytes_written=0,
                  sources={str(path): sha(path) for _, path in by_task.values()})
    write(BASE / "verified.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "replay", "summarize"))
    cli.add_argument("task", type=int, nargs="?")
    args = cli.parse_args()
    if args.mode == "freeze":
        freeze()
    elif args.mode == "replay":
        replay(args.task)
    else:
        summarize()
