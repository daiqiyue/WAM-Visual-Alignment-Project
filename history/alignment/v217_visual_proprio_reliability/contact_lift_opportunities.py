"""Measure where the frozen lift rule would trigger on archived background trajectories."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from v33.common import sha, write
from v166_clean_object_motion_readout.probe import read


ROOT = Path(__file__).resolve().parent / "contact_observability"


def opportunity(actions, rows, threshold, minimum_close):
    lookup = {row["frame"]: row for row in rows}
    close_run = 0
    used = {"ungated": False, "contact_gate": False}
    events = {arm: [] for arm in used}
    for frame in range(0, len(actions), 8):
        chunk = actions[frame:frame + 8]
        if frame >= 16 and close_run >= minimum_close and len(chunk) >= 4:
            observation = lookup[frame]
            first_four = chunk[:4]
            upward = float(first_four[:, 2].mean())
            if (first_four[:, 6] > 0).all() and upward >= threshold:
                for arm in used:
                    if not used[arm] and (arm == "ungated" or observation["score"] < .5):
                        events[arm].append(dict(observation, nominal_upward=upward))
                        used[arm] = True
        releases = np.flatnonzero(chunk[:, 6] < 0)
        if releases.size:
            close_run = len(chunk) - 1 - int(releases[-1])
            used = dict.fromkeys(used, False)
        else:
            close_run += len(chunk)
    return events


def summarize(cases):
    output = {"trajectories": len(cases)}
    for arm in ("ungated", "contact_gate"):
        triggered = [case for case in cases if case["events"][arm]]
        output[arm] = dict(
            trajectories_with_attempt=len(triggered),
            trajectories_with_empty_attempt=sum(any(not event["held"] for event in row["events"][arm])
                                                for row in triggered),
            stable_attempts=sum(event["held"] for row in triggered for event in row["events"][arm]),
            empty_attempts=sum(not event["held"] for row in triggered for event in row["events"][arm]),
        )
    return output


def run():
    transfer_plan = ROOT / "background_transfer/plan.json"
    transfer_readback = ROOT / "background_transfer/verified.json"
    lift_plan = ROOT / "lift_policy/plan.json"
    archive, transfer, lift = (read(path) for path in (transfer_plan, transfer_readback, lift_plan))
    assert transfer["plan"] == archive["identity_sha256"] and transfer["eligible"] == 80
    assert lift["sources"][str(transfer_readback)] == sha(transfer_readback)
    assert not lift["fitted_on_plus"] and not transfer["fitted_on_plus"]
    traces = {(row["case"], row["arm"]): row for row in transfer["cases"]}
    cases, cohorts = [], defaultdict(list)
    for item in archive["cases"]:
        trial = item["record"]
        key = trial["case"]["case_id"], item["arm"]
        replay = traces[key]
        assert replay["replay_eligible"] and replay["archived_terminal_match"]
        assert sha(trial["actions"]) == trial["actions_sha256"]
        actions = np.load(trial["actions"], allow_pickle=False)
        assert actions.shape == (trial["steps"], 7) and np.isin(actions[:, 6], (-1, 1)).all()
        events = opportunity(actions, replay["rows"], lift["lift_mean_z_threshold"],
                             lift["close_commands_before_decision"])
        case = dict(case=key[0], archived_policy=key[1], success=trial["success"], events=events)
        cases.append(case)
        cohorts[key[1] + ("_success" if trial["success"] else "_failure")].append(case)
    metrics = {name: summarize(rows) for name, rows in cohorts.items()}
    result = dict(scope="counterfactual trigger only on unmodified archived actions; no new actions sampled",
                  frozen_threshold=lift["lift_mean_z_threshold"], fitted_on_plus=False,
                  source_sha256={str(path): sha(path) for path in (transfer_plan, transfer_readback, lift_plan)},
                  metrics=metrics, cases=cases)
    output = ROOT / "lift_policy/archived_background_trigger_coverage.json"
    if output.exists():
        assert read(output) == result
    else:
        write(output, result)
    print(output, metrics, flush=True)


if __name__ == "__main__":
    run()
