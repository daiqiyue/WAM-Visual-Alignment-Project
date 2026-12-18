"""Independently verify the completed same-budget physical replays."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from .entry_remaining_budget import PLAN
from .oracle import LOCK, STEP_LIMIT


def verify(root, prior, out):
    data = read(root/"verified.json")
    plan = read(PLAN)
    old = read(prior/"verified.json")
    assert sha(PLAN) == data["lock"] and plan["sources"][str(prior/"verified.json")] == sha(prior/"verified.json")
    assert all(sha(Path(p)) == h for p,h in plan["sources"].items())
    starts = read(LOCK)["cases"]
    old_rows = {r["case"]: r for r in old["rows"]}
    assert {r["case"] for r in data["rows"]} == old_rows.keys() == plan["attempts"].keys()
    results = []
    for row in data["rows"]:
        case = row["case"]
        original = old_rows[case]
        selection = plan["attempts"][case]
        assert row["before"] == original["before"]
        assert row["goals"] == original["goals"]
        prefix = starts[case]["prefix"]
        if selection is None or original["status"] == "no_budget":
            assert row["status"] == "no_budget" and row["entry_actions"] == row["fragment_actions"] == 0
            if selection:
                assert row["available"] == original["available"] < plan["min_entry"]
            else:
                assert row["available"] == STEP_LIMIT - prefix
            continue
        reserved = selection["donor_window"][1] - selection["donor_window"][0]
        assert row["available"] == STEP_LIMIT - prefix - reserved
        assert row["entry_actions"] <= row["available"] and row["fragment_actions"] <= reserved
        assert row["original_target"] == selection["goal"]
        old_path, = prior.glob(f"worker_*/{case}/suffix.npy")
        new_path, = root.glob(f"worker_*/{case}/suffix.npy")
        assert sha(old_path) == original["suffix"] and sha(new_path) == row["suffix"]
        old_actions = np.load(old_path, allow_pickle=False)
        actions = np.load(new_path, allow_pickle=False)
        assert len(old_actions) == plan["prior_entry_cap"] == 60
        assert actions.shape == (row["entry_actions"]+row["fragment_actions"], 7)
        np.testing.assert_array_equal(actions[:len(old_actions)], old_actions)
        assert row["task_completed"] == all(row["after"])
        results.append(dict(case=case, budget=row["available"], entry_steps=row["entry_actions"],
                            fragment_steps=row["fragment_actions"], completed=row["task_completed"],
                            preserved_all=all(not b or a for b,a in zip(row["before"],row["after"], strict=True))))
    assert len(results) == data["totals"]["interventions"] == 5
    assert sum(r["completed"] for r in results) == data["totals"]["complete"]
    assert sum(r["fragment_steps"] > 0 for r in results) == data["totals"]["valid_entries"]
    assert data["new_policy_scores"] == data["plus_training_inputs"] == 0
    write(out, dict(raw_source_sha256=sha(root/"verified.json"), original_sha256=sha(prior/"verified.json"),
                    identical_entry_prefixes=len(results), original_step_limit=STEP_LIMIT,
                    plus_training_inputs=0, new_policy_scores=0, cases=results, totals=data["totals"]))
    print(data["totals"])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("prior", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    verify(args.root, args.prior, args.out)
