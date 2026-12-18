"""Compare recorded clean placement durations to the archived handoff budget."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write


HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
REGISTERED = WEEK / "registered_continuation"
PHYSICS = REGISTERED / "physics_CPU_7606283/verified.json"
HANDOFF = REGISTERED / "handoff_readback.json"
TERMINAL = WEEK / "placement_pose_retrieval/terminal_CPU_7588782/verified.json"
BANK = WEEK / "scene_visual/bank_7557976"
APPROACH_STEPS = 32
STEP_LIMIT = 520


def placement_suffix(commands, event):
    release = event["release_raw_index"] - 1
    support = event["first_sustained_support"] - 1
    grip = commands[:, 6]
    assert 0 <= release < support < len(grip) and grip[release] == -1
    starts = np.flatnonzero((grip[:-1] == -1) & (grip[1:] == 1)) + 1
    before = starts[starts < release]
    if not len(before):
        return None
    ending = int(before[-1])
    if ending < 4 or release - ending < 4 or not np.all(grip[ending:release] == 1):
        return None
    if not np.all(grip[ending-4:ending] == -1):
        return None
    return dict(at_close_steps=support-ending, approach_steps=support-max(0, ending-APPROACH_STEPS))


def main():
    clean = read(TERMINAL)
    assert clean["unique_training_episodes"] == 308 and clean["plus_inputs"] == 0
    assert all(sha(Path(p)) == value for p, value in clean["sources"].items())
    proof = {str(p): sha(p) for p in (Path(__file__), PHYSICS, HANDOFF, TERMINAL)}
    roles = defaultdict(list)
    for task in range(10):
        bank = BANK / f"task_{task}/library.npz"
        registry = read(bank.with_name("verified.json"))
        proof[str(bank)] = sha(bank)
        assert proof[str(bank)] == registry["bank"]
        observations = [r for r in clean["rows"] if r["task"] == task]
        assert {r["episode"] for r in observations} == set(registry["train_ids"])
        with np.load(bank, allow_pickle=False) as arrays:
            for r in observations:
                commands = arrays[f'e{r["episode"]}_cmd']
                for event in r["qualifying"]:
                    duration = placement_suffix(commands, event)
                    if duration:
                        roles[task, "/".join(event["goal"])].append(dict(episode=r["episode"], **duration))

    physics = read(PHYSICS)
    assert physics["counts"]["both_failed"] == 8 and physics["plus_training_inputs"] == 0
    mapping = {r["case"]: r["bank_task"] for r in read(HANDOFF)["rows"]}
    rows = []
    for cid, r in sorted(physics["rows"].items()):
        result = r["arms"]["first_only"]
        if result["outcome"]:
            continue
        assert not r["arms"]["through_native"]["outcome"]
        remaining = STEP_LIMIT-r["common_prefix"]
        targets = []
        for goal in result["predicates"]:
            if goal["at_handoff"]:
                continue
            name = "/".join(goal["goal"])
            entries = roles.get((mapping[cid], name), [])
            targets.append(dict(role=name, clean_suffixes=len(entries),
                                close_start_fits=sum(x["at_close_steps"] <= remaining for x in entries),
                                approach_start_fits=sum(x["approach_steps"] <= remaining for x in entries),
                                fastest_close=min((x["at_close_steps"] for x in entries), default=None),
                                fastest_approach=min((x["approach_steps"] for x in entries), default=None)))
        rows.append(dict(case=cid, task=mapping[cid], actual_handoff=r["common_prefix"], available_steps=remaining,
                         missing=targets))
    assert sum(len(r["missing"]) for r in rows) == 11
    placement = [goal for r in rows for goal in r["missing"]]
    counts = dict(instances=len(placement), observed_clean_suffix=sum(g["clean_suffixes"] > 0 for g in placement),
                  at_least_one_from_close=sum(g["close_start_fits"] > 0 for g in placement),
                  at_least_one_with_approach=sum(g["approach_start_fits"] > 0 for g in placement),
                  at_least_five_with_approach=sum(g["approach_start_fits"] >= 5 for g in placement))
    write(HERE/"handoff_budget.json", dict(sources=proof, rows=rows, counts=counts, limit_steps=STEP_LIMIT,
          approach_steps=APPROACH_STEPS, plus_training_inputs=0, policy_rollouts=0,
          scope="Recorded clean commands measure donor duration, without checking transfer or control reachability"))
    print(counts, flush=True)


if __name__ == "__main__":
    main()
