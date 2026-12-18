"""Build causal role-contact labels on the original frozen clean observations."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from continue_native import filehash, write
from gate import FEATURES
from placement_support import REGISTRATION, ROOT
from restart_registry import read


HERE = Path(__file__).resolve().parent
ROLE_LOCK = HERE.parent / "pose_matched/placement_support_lock_v2.json"


def gripper_history(raw, commands):
    closed = 0
    previous = -10
    result = {}
    openings = []
    for time, command in zip(raw, commands, strict=True):
        if time != previous + 1:
            closed = 0
        if command > 0:
            closed += 1
        else:
            if closed >= 8:
                openings.append(int(time))
            closed = 0
        result[int(time)] = closed
        previous = time
    return result, openings


def held_at(runs, time):
    values = []
    for step in range(time - 2, time + 1):
        interval = next((r for r in runs if r[0] <= step < r[1]), None)
        if interval is None or interval[2] != 1:
            return None
        values.append(interval[4])
    return all(v == 3 for v in values)


def summarize(rows):
    output = {}
    for name in ("train", "validation"):
        for scope, selected in (
            ("closed", [r for r in rows if r["split"] == name]),
            ("preopening", [r for r in rows if r["split"] == name and r["near_opening"]]),
            ("other_held_negative", [r for r in rows if r["split"] == name and not r["held"] and r["other_held"]]),
        ):
            output[f"{name}_{scope}"] = dict(rows=len(selected), episodes=len({r["episode"] for r in selected}),
                                              held=sum(r["held"] for r in selected),
                                              not_held=sum(not r["held"] for r in selected),
                                              intended_unheld_other_held=sum(r["other_held"] and not r["held"] for r in selected),
                                              tasks=len({r["task"] for r in selected}))
    return output


def run(output):
    role_lock = read(ROLE_LOCK)
    assert role_lock["protected_cases_read"] == 0
    assert all(filehash(p) == h for p, h in role_lock["sources"].items())
    original = read(REGISTRATION)
    assert original["plus_inputs"] == original["protected_cases_read"] == 0
    cases = {int(k): v for k, v in original["cases"].items()}
    assert Counter(x["split"] for x in cases.values()) == {"train": 308, "validation": 70}
    history, openings = {}, {}
    for episode, item in cases.items():
        path = ROOT / item["source_input"]
        assert filehash(path) == item["source_input_sha256"]
        with np.load(path, allow_pickle=False) as source:
            history[episode], openings[episode] = gripper_history(source["raw_frames"], source["expert_actions"][:, 6])

    features = read(FEATURES / "verified.json")
    assert features["protected_cases_read"] == features["plus_inputs"] == 0
    rows = []
    missing = Counter()
    for task in range(10):
        roles = {}
        for split, path in role_lock["role_files"][str(task)].items():
            source = read(Path(path))
            assert source["plus_inputs"] == 0
            for item in source["rows"]:
                e = item["episode"]
                if e not in cases or cases[e]["split"] != split:
                    continue
                assert cases[e]["task"] == task
                for event in item["events"]:
                    identity = e, tuple(event["goal"])
                    assert identity not in roles
                    roles[identity] = event["runs"]
        label_file = Path(features["raw_records"][str(task)]["labels"])
        assert filehash(label_file) == features["sources"][str(label_file)]
        for frame in read(label_file)["rows"]:
            assert frame["task"] == task and frame["frame"] == frame["raw"]
            episode, t = frame["episode"], frame["raw"]
            close = history[episode].get(t, 0)
            if close < 8:
                missing["not_sufficiently_closed_or_raw_unavailable"] += 1
                continue
            role = tuple(frame["role"])
            label = held_at(roles[episode, role], t + 1)
            if label is None:
                missing["no_causal_contact_label"] += 1
                continue
            future = next((u for u in openings[episode] if u > t), None)
            rows.append(dict(episode=episode, task=task, frame=t, role=role, split=cases[episode]["split"],
                             held=label, closed=min(close, 32),
                             near_opening=future is not None and 0 <= future - t - 1 < 8))
    by_frame = defaultdict(list)
    for row in rows:
        by_frame[row["episode"], row["frame"]].append(row)
    for row in rows:
        row["other_held"] = any(r["held"] and r["role"][1] != row["role"][1]
                                for r in by_frame[row["episode"], row["frame"]])
    counts = summarize(rows)
    result = dict(role_lock=filehash(ROLE_LOCK), feature_receipt=filehash(FEATURES / "verified.json"),
                  missing=dict(missing), groups=counts, rows=rows, protected_cases_read=0,
                  original_clean_only=True, learned_weights=0)
    write(output, result)
    print(counts)


if __name__ == "__main__":
    run(HERE / "grasp_support.json")
