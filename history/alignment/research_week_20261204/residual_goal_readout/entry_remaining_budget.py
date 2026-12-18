"""Spend only the actual remaining action budget on the previously frozen approach."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from . import entry


HERE = entry.HERE
BEFORE = entry.PLAN
PLAN = HERE/"entry_remaining_budget_lock.json"


def freeze(previous):
    plan = read(BEFORE)
    result = read(previous)
    assert result["lock"] == sha(BEFORE)
    totals = result["totals"]
    assert totals["interventions"] == 5 and totals["valid_entries"] == 0
    assert all(row["status"] in ("entry_timeout", "no_budget") for row in result["rows"])
    assert all(sha(Path(p)) == h for p, h in plan["sources"].items())
    additional = (BEFORE, previous, Path(__file__), HERE/"REMAINING_BUDGET.sbatch", HERE/"remaining_budget_protocol.md")
    plan["sources"].update({str(p): sha(p) for p in additional})
    plan["prior_result"] = str(previous)
    plan["prior_entry_cap"] = plan["max_entry"]
    plan["max_entry"] = entry.oracle.STEP_LIMIT
    write(PLAN, plan)


def verify(root):
    entry.verify(root)
    plan = read(PLAN)
    prior = Path(plan["prior_result"])
    last = {r["case"]: r for r in read(prior)["rows"]}
    current = read(root/"verified.json")
    assert sha(prior) == plan["sources"][str(prior)]
    compared = 0
    for row in current["rows"]:
        old = last[row["case"]]
        assert row["before"] == old["before"]
        if old["status"] == "no_budget":
            assert row["status"] == "no_budget" and row["available"] == old["available"]
            continue
        assert row["entry_actions"] >= old["entry_actions"] == plan["prior_entry_cap"]
        old_path, = prior.parent.glob(f"worker_*/{row['case']}/suffix.npy")
        new_path, = root.glob(f"worker_*/{row['case']}/suffix.npy")
        assert sha(old_path) == old["suffix"] and sha(new_path) == row["suffix"]
        archived = np.load(old_path, allow_pickle=False)
        candidate = np.load(new_path, allow_pickle=False)
        np.testing.assert_array_equal(candidate[:len(archived)], archived)
        compared += 1
    assert compared == 5
    write(root/"paired.json", dict(source=sha(root/"verified.json"), prior=sha(prior), identical_entry_prefixes=compared,
                                   original_step_limit=entry.oracle.STEP_LIMIT, new_policy_scores=0, plus_training_inputs=0))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "step", "verify"))
    cli.add_argument("--previous", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--shard", type=int)
    args = cli.parse_args()
    if args.mode == "freeze":
        freeze(args.previous)
    else:
        entry.PLAN = PLAN
        entry.MAX_ENTRY = entry.oracle.STEP_LIMIT
        if args.mode == "step":
            entry.step(args.root, args.shard)
        else:
            verify(args.root)
