"""Read the duration of actual commanded gripper changes in clean and archived trials."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from v33.common import ROOT, now, sha, write
from v166_clean_object_motion_readout.probe import read


BASE = Path(__file__).resolve().parent
SPLIT = ROOT / "dataset_split_v3.json"
SCORES = ROOT / "alignment/v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus120.json"
MECHANICS = ROOT / "alignment/v208_query_free_background_mechanics/verified_mechanics.json"


def phases(command, end=None):
    values = command[:end]
    changes = 1 + np.flatnonzero(values[1:] != values[:-1])
    # A plateau is counted only when both its entry and reversal are visible.
    runs = np.diff(changes)
    bins = dict(one=int(np.sum(runs == 1)), two_or_three=int(np.sum((2 <= runs) & (runs <= 3))),
                four_to_seven=int(np.sum((4 <= runs) & (runs <= 7))), eight_or_more=int(np.sum(runs >= 8)))
    return dict(steps=len(values), switches=len(changes), plateau_bins=bins,
                starts_with=float(values[0]) if len(values) else None)


def stats(rows):
    bins = Counter()
    for row in rows:
        bins.update(row["plateau_bins"])
    return dict(trajectories=len(rows), total_steps=sum(row["steps"] for row in rows),
                total_switches=sum(row["switches"] for row in rows),
                trajectories_with_short_plateau=sum(row["plateau_bins"]["one"] + row["plateau_bins"]["two_or_three"] > 0
                                                     for row in rows), plateau_bins=dict(bins))


def demonstrations(manifest):
    root = ROOT / "phase1/assets" / manifest["repo_id"] / "data/chunk-000"
    data = []
    for item in manifest["episodes"]:
        if item["split"] not in ("train", "validation") or item["length"] < 9:
            continue
        idx = item["episode_index"]
        path = root / f"episode_{idx:06d}.parquet"
        values = np.asarray(pq.read_table(path, columns=["action"])["action"].to_pylist())
        assert values.shape == (item["length"], 7)
        command = values[:, 6]
        assert np.isin(command, (0, 1)).all()
        data.append(dict(episode=idx, split=item["split"], task=item["task_index"],
                         sequence_sha256=sha256(command.astype(np.uint8).tobytes()).hexdigest(), **phases(command)))
    assert Counter(row["split"] for row in data) == {"train":308, "validation":71}
    return data


def rollout(row, side):
    path = Path(row[f"{side}_video"]).with_name("actions.npy")
    values = np.load(path, allow_pickle=False)
    assert values.shape == (row[f"{side}_steps"],7) and np.isfinite(values).all()
    command = values[:,6]
    assert np.isin(command, (-1, 1)).all()
    return command, {"path":str(path), "sha256":sha(path)}


def archive():
    policy = read(SCORES)
    physics = read(MECHANICS)
    assert policy["complete_protocol"] and len(policy["rows"]) == 140
    all_cases = {row["case_id"]:row for row in policy["rows"]}
    clean = {k:r for k,r in all_cases.items() if r["suite"]=="clean"}
    assert len(clean) == 20 and len(physics["rows"]) == 40
    cache = {(r["case_id"],side):rollout(r,side) for r in all_cases.values()
             if r["category"] in ("Clean","Background Textures") for side in ("native","candidate")}
    pairs = []
    for event in physics["rows"]:
        case, control = event["case"],event["clean"]
        source = all_cases[case]
        assert source["category"] == "Background Textures" and control in clean
        assert all(source[k] == clean[control][k] for k in ("task_index","init_state_id","policy_seed","protocol_sha256"))
        joint_end = min(len(cache[key,side][0]) for key in (case,control) for side in ("native","candidate"))
        plus_end = min(len(cache[case,side][0]) for side in ("native","candidate"))
        row = dict(case=case,clean=control,task=source["task_index"],clean_matched_steps=joint_end,plus_paired_steps=plus_end,policies={})
        for side,physical in (("native","native"),("candidate","query_free")):
            bg, bg_file = cache[case,side]
            good, good_file = cache[control,side]
            stage = event[physical]["background"]
            assert stage["success"] == bool(source[side]) and stage["steps"] == len(bg)
            contact = stage["first_bilateral"]
            row["policies"][side] = dict(plus_success=stage["success"], physical_first_bilateral=contact,
                 plus=phases(bg,plus_end), plus_clean_matched=phases(bg,joint_end), clean_matched=phases(good,joint_end),
                 plus_before_bilateral=phases(bg,min(contact or plus_end,plus_end)), plus_actions=bg_file, clean_actions=good_file)
        pairs.append(row)
    assert Counter(row["task"] for row in pairs) == {i:4 for i in range(10)}
    return pairs


def run():
    episodes = demonstrations(read(SPLIT))
    pairs = archive()
    policies = {}
    for side in ("native","candidate"):
        rows = [r["policies"][side] for r in pairs]
        policies[side] = dict(plus=stats([r["plus"] for r in rows]),
                             plus_success=stats([r["plus"] for r in rows if r["plus_success"]]),
                             plus_failure=stats([r["plus"] for r in rows if not r["plus_success"]]),
                             plus_clean_matched=stats([r["plus_clean_matched"] for r in rows]),
                             clean_matched=stats([r["clean_matched"] for r in rows]))
    demo_stats = {split:stats([r for r in episodes if r["split"]==split]) for split in ("train","validation")}
    result = dict(utc=now(), duration_units="executed steps", demonstration_stats=demo_stats, policies=policies,
                  original_clean_demonstrations_only=True, plus_archives_for_diagnosis_only=True,
                  training_updates=0, new_scored_rollouts=0, episodes=episodes, pairs=pairs,
                  sources={str(p):sha(p) for p in (Path(__file__),SPLIT,SCORES,MECHANICS)})
    output = BASE / "audit.json"
    assert not output.exists()
    write(output,result)
    print(demo_stats)
    print(policies)


if __name__ == "__main__":
    run()
