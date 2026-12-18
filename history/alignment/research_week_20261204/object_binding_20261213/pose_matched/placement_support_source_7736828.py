"""Audit clean LIBERO-10 support for receiver-relative decisions near opening."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from continue_native import filehash, read, write
from gate import FEATURES


HERE = Path(__file__).resolve().parent
PANEL = HERE.parent / "contact_deadline"
ROOT = HERE.parents[3]
REGISTRATION = PANEL / "phase_visual_raw_lock.json"
LEAD_BINS = ("01-16", "17-32")


def contact_at(runs, frame):
    interval = next((r for r in runs if r[0] <= frame < r[1]), None)
    return interval is not None and interval[2] == 1 and interval[4] == 3


def candidate_openings(item, hashes):
    path = ROOT / item["source_input"]
    hashes[str(path)] = filehash(path)
    assert hashes[str(path)] == item["source_input_sha256"]
    with np.load(path, allow_pickle=False) as trace:
        raw = trace["raw_frames"]
        gripper = trace["expert_actions"][:, 6]
        assert np.all(np.diff(raw) > 0) and len(raw) == len(gripper)
        return [
            int(raw[i]) for i in np.flatnonzero(gripper < 0)
            if i >= 8 and np.all(gripper[i - 8:i] > 0) and np.all(np.diff(raw[i - 8:i + 1]) == 1)
        ]


def run(lock_path, output):
    lock = read(lock_path)
    assert all(filehash(k) == sha for k, sha in lock["sources"].items())
    registration = read(REGISTRATION)
    assert registration["plus_inputs"] == registration["protected_cases_read"] == 0
    cases = {int(k): v for k, v in registration["cases"].items()}
    split = {name: {e for e, spec in cases.items() if spec["split"] == name} for name in ("train", "validation")}
    assert len(split["train"]) == 308 and len(split["validation"]) == 70 and not split["train"] & split["validation"]

    all_rows = defaultdict(list)
    events = {}
    feature_receipt = read(FEATURES / "verified.json")
    assert feature_receipt["plus_inputs"] == feature_receipt["protected_cases_read"] == 0
    for task in range(10):
        source = PANEL / f"phase_raw_{feature_receipt['label_job']}_{task}.json"
        assert filehash(source) == feature_receipt["sources"][str(source)]
        for row in read(source)["rows"]:
            assert row["frame"] == row["raw"] and cases[row["episode"]]["task"] == row["task"] == task
            all_rows[row["episode"], tuple(row["role"])].append(row)
        for name, path in lock["role_files"][str(task)].items():
            document = read(Path(path))
            assert document["plus_inputs"] == 0
            for episode in document["rows"]:
                e = episode["episode"]
                if e not in split[name]:
                    continue
                assert episode["task"] == cases[e]["task"] == task
                for role in episode["events"]:
                    key = (e, tuple(role["goal"]))
                    assert key not in events
                    events[key] = role
    assert set(all_rows) <= set(events)

    examples = defaultdict(list)
    for (e, role), event in events.items():
        if e in split["train"] and event["terminal_predicate"] and event["sustained"]:
            assert event["terminal_contact"] == 0 and event["detached_tail_frames"] >= 8
            examples[cases[e]["task"], role].append((e, event["relative_xyz"][:2]))
    references = {}
    for key in {(cases[e]["task"], role) for e, role in events}:
        measured = examples[key]
        if len(measured) < 12:
            references[key] = None
        else:
            values = np.asarray([point for _, point in measured])
            center = np.median(values, axis=0)
            radius = max(.005, float(np.quantile(np.linalg.norm(values - center, axis=1), .9)))
            references[key] = dict(center_m=center.tolist(), radius_m=radius, training_episodes=sorted(e for e, _ in measured))

    source_hashes = {}
    opening = {e: candidate_openings(item, source_hashes) for e, item in cases.items()}
    windows = []
    availability = []
    for (e, role), event in sorted(events.items()):
        item = cases[e]
        task, name = item["task"], item["split"]
        reference = references[task, role]
        eligible = next((t for t in opening[e] if any(contact_at(event["runs"], i) for i in range(t - 2, t + 1))), None)
        role_windows = {}
        if eligible is not None:
            for row in all_rows.get((e, role), []):
                frame = row["raw"]
                lead = eligible - frame - 1
                if 1 <= lead <= 32 and contact_at(event["runs"], frame + 1):
                    bin_name = LEAD_BINS[0] if lead <= 16 else LEAD_BINS[1]
                    if bin_name not in role_windows or lead < role_windows[bin_name][0]:
                        role_windows[bin_name] = (lead, row)
        availability.append(dict(task=task, episode=e, role=role, split=name, usable_reference=reference is not None,
                                 first_opening=eligible, visual_windows=sorted(role_windows)))
        if reference is not None:
            for bin_name, (lead, row) in sorted(role_windows.items()):
                delta = np.asarray(row["subject"][:2]) - np.asarray(row["receiver"][:2])
                margin = reference["radius_m"] - float(np.linalg.norm(delta - reference["center_m"]))
                windows.append(dict(task=task, episode=e, split=name, role=role, lead=lead, opening=eligible,
                                    lead_bin=bin_name, frame=row["raw"], relative_m=delta.tolist(),
                                    inside=margin >= 0, margin_m=margin))

    group_stats = []
    for name in sorted(split):
        for task, role in sorted(references):
            scope = [r for r in availability if r["split"] == name and r["task"] == task and r["role"] == role]
            if not scope:
                continue
            for bin_name in LEAD_BINS:
                sample = [r for r in windows if r["task"] == task and r["role"] == role
                          and r["split"] == name and r["lead_bin"] == bin_name]
                assert len(sample) == len({r["episode"] for r in sample})
                group_stats.append(dict(split=name, task=task, role=role, lead_bin=bin_name,
                                        role_episodes=len(scope),
                                        stable_train_episodes=len(examples[task, role]),
                                        episodes_with_contact_opening=sum(r["first_opening"] is not None for r in scope),
                                        episodes_with_registered_window=sum(bin_name in r["visual_windows"] for r in scope),
                                        scored_episodes=len(sample), inside=sum(r["inside"] for r in sample)))
    total = {
        name: dict(episodes=len(split[name]), role_episodes=sum(r["split"] == name for r in availability),
                   episodes_with_supported_windows=len({r["episode"] for r in windows if r["split"] == name}),
                   windows=sum(r["split"] == name for r in windows),
                   inside=sum(r["split"] == name and r["inside"] for r in windows))
        for name in sorted(split)
    }
    payload = dict(lock=filehash(lock_path), protected_cases_read=0, plus_inputs=0, new_training=0, raw_inputs=source_hashes,
                   references=[dict(task=task, role=role, reference=r) for (task, role), r in sorted(references.items())],
                   totals=total, group_counts=group_stats, windows=windows, role_episodes=availability)
    write(output, payload)
    print(total, flush=True)
    print(f"Supported task/role references {sum(r is not None for r in references.values())}/{len(references)}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.lock, args.output)
