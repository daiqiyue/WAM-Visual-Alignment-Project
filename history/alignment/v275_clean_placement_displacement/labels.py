"""Registered object displacement from stable transport to a verified clean placement."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v201_clean_foreground_support import masks
from v212_clean_bilateral_grasp_targets import labels as replay
from v227_clean_metric_geometry.depth import read


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
RESULT = BASE / "verified.json"
VENDOR = ROOT / "phase1/vendor/LIBERO"
GOALS = {"in", "on"}
LEADS = ((8, 15), (16, 31), (32, 48))
SETTLE = 6
STABLE_METRES = .006
XYZ_TOLERANCE = 1e-5
MIN_TRAVEL = .02
CAMERAS = ("image", "wrist_image")


def registered(anchor, name, xyz):
    if not anchor or not anchor["pose_ok"] or name not in anchor["replay_object_xyz"]:
        return []
    distance = np.linalg.norm(np.asarray(anchor["replay_object_xyz"][name]) - xyz)
    if distance > XYZ_TOLERANCE:
        return []
    return [k for k in CAMERAS if anchor["views"].get(name, {}).get(k, {}).get("accepted", False)]


def settlement(goal, contacts, position, pose):
    for i in range(4, len(goal)-SETTLE+1):
        end = i+SETTLE
        if not goal[i:end].all() or contacts[i:end].any() or not pose[i:end].all():
            continue
        if np.count_nonzero(contacts[max(0, i-32):i] == 3) < 2:
            continue
        if np.linalg.norm(position[i:end]-position[i], axis=-1).max() <= STABLE_METRES:
            yield i


def choose(trace, current, anchors, goals):
    if not current["completed"]:
        return [], {"replay_endpoint_unverified": 1}
    stages = np.array([a[1] for a in trace], dtype=np.uint8)
    satisfied = np.array([a[-1] for a in trace], dtype=bool)
    pose = current["pose"]
    assert stages.shape == current["positions"].shape[:2] and len(pose) == len(trace) == len(satisfied)
    rows, counts = [], Counter()
    for g, predicate in enumerate(goals):
        if predicate[0].lower() not in GOALS:
            continue
        counts["placement_goal"] += 1
        assert len(predicate) == 3 and predicate[1] in current["names"]
        name = predicate[1]
        j = current["names"].index(name)
        assert current["movable"][j]
        position, contacts, goal = current["positions"][:, j], stages[:, j], satisfied[:, g]
        settled = list(settlement(goal, contacts, position, pose))
        if not settled:
            counts["no_stable_registered_pose"] += 1
            continue
        registered_stable = [(end, registered(anchors.get(end), name, position[end])) for end in settled]
        verified = [(end, cameras) for end, cameras in registered_stable if "image" in cameras]
        if not verified:
            counts["no_endpoint_image_registration"] += 1
            continue
        end, verified_views = verified[0]
        counts["endpoint_readback_verified"] += 1
        live = []
        for t, anchor in anchors.items():
            if not (0 <= t < end and LEADS[0][0] <= end-t <= LEADS[-1][1] and pose[t] and not goal[t]):
                continue
            if np.count_nonzero(contacts[max(0, t-3):t+1] == 3) < 2 or contacts[t] != 3:
                continue
            cameras = registered(anchor, name, position[t])
            travel = position[end] - position[t]
            if not cameras or np.linalg.norm(travel) < MIN_TRAVEL:
                continue
            live.append((t, cameras, travel))
        if not live:
            counts["no_current_registered_transport"] += 1
        for lo, hi in LEADS:
            eligible = [(abs((end-t) - (lo+hi)/2), t, cams, d) for t, cams, d in live if lo <= end-t <= hi]
            if not eligible:
                continue
            _, t, cams, d = sorted(eligible, key=lambda x: (x[0], x[1]))[0]
            rows.append(dict(frame=t, settled_frame=end, lead=[lo, hi], object=name, predicate=predicate,
                             current_views=cams, settled_views=verified_views, displacement_world_m=d.tolist(),
                             source_position_m=position[t].tolist(), settled_position_m=position[end].tolist(),
                             current_bilateral=True, sustained_placement=SETTLE,
                             settled_max_drift_m=float(np.linalg.norm(position[end:end+SETTLE]-position[end], axis=-1).max())))
    return rows, dict(counts)


def fixture():
    contacts = np.zeros((30, 1), dtype=int)
    contacts[5:14] = 3
    position = np.repeat(np.array([.06, .01, .0])[None], 30, axis=0)
    position[:14] = 0
    goal = np.arange(30) >= 20
    pose = np.ones(30, dtype=bool)
    trace = [(None, c, None, [g]) for c, g in zip(contacts, goal, strict=True)]
    def anchor(x):
        return dict(pose_ok=True, replay_object_xyz={"box": x.tolist()},
                    views={"box": {"image": {"accepted": True}, "wrist_image": {"accepted": True}}})
    anchors = {8: anchor(position[8]), 20: anchor(position[20])}
    current = dict(completed=True, pose=pose, positions=position[:, None], names=["box"], movable=[True])
    rows, counts = choose(trace, current, anchors, [("in", "box", "basket")])
    assert len(rows) == 1 and rows[0]["frame"] == 8 and rows[0]["settled_frame"] == 20
    assert rows[0]["displacement_world_m"] == [.06, .01, .0]
    anchors[20]["replay_object_xyz"]["box"][0] += .01
    assert choose(trace, current, anchors, [("in", "box", "basket")])[0] == []
    assert counts["endpoint_readback_verified"] == 1


def freeze():
    fixture()
    assert not PLAN.exists()
    p = masks.checked()
    proof = masks.BASE / "verified.json"
    assert read(proof)["plan"] == p["identity_sha256"]
    splitfile = ROOT / "dataset_split_v3.json"
    partition = {r["episode_index"]: (r["task_index"], r["split"]) for r in read(splitfile)["episodes"]}
    files = [Path(__file__), BASE / "REPLAY_CPU.sbatch", BASE / "AUDIT_CPU.sbatch",
             masks.PLAN, proof, splitfile, Path(replay.__file__)]
    scope = {}
    for group in p["tasks"]:
        t = group["task"]
        bddl = VENDOR / "libero/libero/bddl_files/libero_10" / f"{group['bddl']}.bddl"
        files.append(bddl)
        scope[str(t)] = dict(bddl=str(bddl), episodes=len(group["cases"]),
                             splits=dict(Counter(item["replay"]["split"] for item in group["cases"])))
        for e in group["cases"]:
            assert partition[e["replay"]["episode"]] == (t, e["replay"]["split"])
            assert sha(e["registration"]) == e["registration_sha256"]
    assert len(scope) == 10
    spec = dict(utc=now(), clean_only=True, original_registration=p["identity_sha256"], inputs="original LIBERO-10 clean only",
                future_placement_only_label=True, tasks=scope, leads=LEADS, settle=SETTLE, tolerance_m=STABLE_METRES,
                min_travel_m=MIN_TRAVEL, endpoint="stable official In/On, no finger contact, verified pose and external view",
                current="same verified object carried with bilateral contact, not yet within destination predicate",
                sources={str(f): sha(f) for f in files})
    spec["identity_sha256"] = digest(spec)
    write(PLAN, spec)
    print(spec["identity_sha256"], scope, flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert p["clean_only"] and p["future_placement_only_label"] and all(sha(f) == h for f, h in p["sources"].items())
    dataset = masks.checked()
    assert dataset["identity_sha256"] == p["original_registration"]
    return p, dataset


def run(task):
    from simulator_logging import prepare_simulator_logging

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and "SLURM_JOB_ID" in os.environ
    p, dataset = checked()
    item = p["tasks"][str(task)]
    group = dataset["tasks"][task]
    assert group["task"] == task and len(group["cases"]) == item["episodes"]
    out = BASE / f"CPU_{os.environ['SLURM_JOB_ID']}_{task:02d}"
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT / "phase1/configs/libero")
    sys.path.insert(0, str(VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv

    env = ControlEnv(item["bddl"], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    env.seed(group["settings"]["seed"])
    goals = env.env.parsed_problem["goal_state"]
    records = []
    try:
        for e in group["cases"]:
            case = e["replay"]
            assert sha(e["registration"]) == e["registration_sha256"]
            registered_rows = read(e["registration"])
            assert (registered_rows["episode"], registered_rows["split"]) == (case["episode"], case["split"])
            anchors = {r["frame"]: r for r in registered_rows["rows"]}
            observed = []

            def observe(environment, trace):
                trace.record(environment, None)
                observed.append(trace.samples[-1])
                return np.zeros((len(trace.names), 2, 3))

            with patch.object(replay, "side_points", observe):
                current = replay.original_run(env, case, group["settings"], group["admission"])
            rows, counts = choose(observed, current, anchors, goals)
            records.append(dict(episode=case["episode"], split=case["split"], endpoint_verified=current["completed"],
                                coverage=counts, candidates=rows, registration=e["registration_sha256"]))
            print("PLACEMENT_LABELS", task, case["episode"], len(rows), counts, flush=True)
    finally:
        env.close()
    write(out / "completed.json", dict(utc=now(), task=task, plan=p["identity_sha256"], records=records, added_policy_rollouts=0))


def audit(job):
    p, dataset = checked()
    receipt = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", job, "-o",
                                       "JobID,JobIDRaw,State,ExitCode"], text=True)
    accounted = {}
    for line in receipt.strip().splitlines():
        array, raw, state, code = line.split("|")
        assert (state, code) == ("COMPLETED", "0:0")
        base, index = array.split("_")
        assert base == job
        accounted[int(index)] = raw
    assert set(accounted) == set(range(10))
    evidence, summaries, all_rows = {}, {}, []
    for task, group in enumerate(dataset["tasks"]):
        path = BASE / f"CPU_{accounted[task]}_{task:02d}/completed.json"
        d = read(path)
        assert d["task"] == task and d["plan"] == p["identity_sha256"] and d["added_policy_rollouts"] == 0
        evidence[str(path)] = sha(path)
        summaries[str(task)] = {}
        for e, info in zip(group["cases"], d["records"], strict=True):
            assert (info["episode"], info["split"], info["registration"]) == (e["replay"]["episode"], e["replay"]["split"], e["registration_sha256"])
            for r in info["candidates"]:
                assert info["endpoint_verified"] and r["current_bilateral"] and "image" in r["settled_views"]
                assert r["lead"][0] <= r["settled_frame"]-r["frame"] <= r["lead"][1]
                assert r["settled_max_drift_m"] <= STABLE_METRES and np.linalg.norm(r["displacement_world_m"]) >= MIN_TRAVEL
                np.testing.assert_array_equal(np.asarray(r["settled_position_m"])-r["source_position_m"], r["displacement_world_m"])
            all_rows.append(dict(task=task, **info))
        for split in ("train", "validation"):
            records = [r for r in d["records"] if r["split"] == split]
            counts = Counter()
            for r in records:
                counts.update(r["coverage"])
            summaries[str(task)][split] = dict(episodes=len(records), replay_passed=sum(r["endpoint_verified"] for r in records),
                covered_episodes=sum(bool(r["candidates"]) for r in records), windows=sum(len(r["candidates"]) for r in records),
                coverage=dict(counts))
    assert len({r["episode"] for r in all_rows}) == len(all_rows)
    write(RESULT, dict(utc=now(), status="completed", plan=p["identity_sha256"], summary=summaries, records=all_rows,
                       original_clean_only=True, added_policy_rollouts=0, sources=evidence))
    print(summaries, flush=True)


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
