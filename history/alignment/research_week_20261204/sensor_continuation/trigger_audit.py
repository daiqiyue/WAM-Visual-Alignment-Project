"""Read back the fixed sensor trigger and historical handoff opportunities."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..registered_continuation import experiment as prior
from ..residual_goal_readout.handoff_budget import placement_suffix, BANK
from ..residual_goal_readout.oracle import TERMINAL
from .evaluate import FIT, HERE, LOCK, locked, ARM


def audited_roles():
    roles = defaultdict(set)
    inventory = read(TERMINAL)
    assert inventory["unique_training_episodes"] == 308 and inventory["plus_inputs"] == 0
    by_task = defaultdict(list)
    for r in inventory["rows"]:
        by_task[r["task"]].append(r)
    for task, entries in by_task.items():
        path = BANK/f"task_{task}/library.npz"
        assert read(path.with_name("verified.json"))["bank"] == sha(path)
        with np.load(path, allow_pickle=False) as archive:
            for row in entries:
                commands = archive[f"e{row['episode']}_cmd"]
                roles[task].update("/".join(event["goal"]) for event in row["qualifying"]
                                   if placement_suffix(commands, event))
    return roles


def audit_clean():
    file = FIT/"clean_validation_predictions.json"
    assert sha(file) == read(FIT/"verified.json")["predictions_sha256"]
    active = audited_roles()
    groups = defaultdict(dict)
    for row in read(file):
        assert row["split"] == "validation"
        groups[row["task"],row["episode"],row["frame"]][row["role"]] = row
    counts = Counter()
    details = []
    for (task, episode, frame), group in sorted(groups.items()):
        truth = {role:r["label"] == 1 for role,r in group.items()}
        observed = {role:r["probabilities"][ARM] >= .5 for role,r in group.items()}
        predicted_remaining = sorted(r for r in active[task] & group.keys() if not observed[r])
        target = predicted_remaining[0] if any(observed.values()) and predicted_remaining else None
        possible = any(truth.values()) and any(not truth[r] for r in active[task] & group.keys())
        counts["frames"] += 1
        counts["actual_partial_with_supported_goal"] += possible
        counts["proposed"] += target is not None
        counts["proposed_in_actual_partial"] += target is not None and possible
        counts["proposed_already_complete_goal"] += target is not None and truth[target]
        counts["proposed_without_actual_partial"] += target is not None and not possible
        if target is not None:
            details.append(dict(task=task,episode=episode,frame=frame,role=target,
                                actual_partial_with_supported_goal=possible,target_complete=truth[target]))
    return dict(counts=dict(counts),episodes=len({key[1] for key in groups}),rows=details,
                scope="Offline clean predicate trigger only. No command, geometry, gripper, or budget availability check.")


def read_old_starts(plan):
    source = prior.HERE/"verified.json"
    reference = read(source)
    assert reference["lock"] == sha(prior.LOCK)
    rows = []
    for r in reference["rows"]:
        if not r["warped_steps"]:
            continue
        case = plan["cases"][r["case"]]
        receipt = Path(r["receipt"])
        detail = receipt.with_name("continuation.json")
        assert sha(detail) == read(receipt)["continuation"]
        length = read(detail)["donor_length"]
        boundary = ((length+7)//8)*8
        baseline = Path(case["reference"])
        path = baseline.with_name("actions.npy")
        assert sha(path) == read(baseline)["assets"]["actions.npy"]
        actions = np.load(path, allow_pickle=False)
        reached = boundary < len(actions)
        rows.append(dict(case=r["case"],donor_length=length,boundary=boundary,remaining=520-boundary,
                         reached_boundary=bool(reached),commanded_open=bool(reached and actions[boundary-1,6]==-1)))
    return dict(source_sha256=sha(source),rows=rows,
                scope="Historical opportunity only. Benchmark outcomes do not select the fixed pilot or eval cases.")


if __name__ == "__main__":
    plan = locked()
    clean, old = audit_clean(), read_old_starts(plan)
    write(HERE/"trigger_audit.json", dict(lock=sha(LOCK),clean=clean,old=old, plus_training_inputs=0))
    print(clean["counts"], flush=True)
    print("Historical open boundaries", sum(r["commanded_open"] for r in old["rows"]), "/", len(old["rows"]), flush=True)
