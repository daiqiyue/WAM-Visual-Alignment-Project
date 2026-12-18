"""Compare the staged entry to the direct archived fragment and read its final commands."""

from pathlib import Path
import sys

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from .entry import PLAN


def compare(root, direct, destination):
    proof = read(root/"verified.json")
    baseline = read(direct)
    assert proof["lock"] == sha(PLAN)
    assert proof["plus_training_inputs"] == proof["new_policy_scores"] == 0
    old_cases = {r["case"]: r for r in baseline["rows"]}
    paired = []
    for row in proof["rows"]:
        cid = row["case"]
        old = old_cases[cid]
        assert old["before"] == row["before"] and old["goals"] == row["goals"]
        result = dict(case=cid, entry_status=row["status"], budget=row["available"], executed=row["entry_actions"],
                      direct_lost_previous=any(b and not a for b,a in zip(row["before"], old["after"], strict=True)),
                      guarded_lost_previous=any(b and not a for b,a in zip(row["before"], row["after"], strict=True)))
        if row["entry_actions"]:
            file, = root.glob(f"worker_*/{cid}/suffix.npy")
            assert sha(file) == row["suffix"]
            sequence = np.load(file, allow_pickle=False)[:row["entry_actions"]]
            assert (sequence[:, 6] == -1).all()
            # The per-axis clamp can only make the decoded pre-command error smaller.
            # Neither bound describes the observation after the last command.
            last = sequence[-1, :6]
            result.update(last_entry_command=last.tolist(),
                          horizontal_saturated=bool((np.abs(last[:2]) >= .4 - 1e-12).any()),
                          pre_last_position_error_lower_bound_m=float(.2*np.linalg.norm(last[:3])),
                          pre_last_rotation_error_lower_bound_rad=float(2*np.linalg.norm(last[3:])))
        paired.append(result)
    write(destination, dict(source_sha256=sha(root/"verified.json"), direct_sha256=sha(direct), cases=paired,
                            new_policy_scores=0, plus_training_inputs=0))


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
