"""Match completed clean rollout commands to the planner's saved chunk hashes."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from verify_clean_matrix import ALIGNMENT, HERE, SOURCES, verify_rollout


def audit():
    variants = {}
    mismatches = []
    for variant, (relative_path, arm) in SOURCES.items():
        counts = dict(rollouts=0, steps=0, checked=0, matched=0, partial_final_chunks=0)
        cases = set()
        with (ALIGNMENT / relative_path).open(newline="") as stream:
            for row in csv.DictReader(stream):
                case = row["case_id"]
                if not case.startswith("clean_") or (arm is not None and row["arm"] != arm):
                    continue
                assert case not in cases
                cases.add(case)
                metadata, _, chunk_count = verify_rollout(row)
                directory = Path(row["metadata"]).parent
                actions = np.load(directory / "actions.npy", allow_pickle=False)
                assert actions.shape == (metadata["steps"], 7) and np.isfinite(actions).all()
                assert np.isin(actions[:, 6], [-1, 1]).all()
                # Binary policy gripper signals map 0 -> +1 and 1 -> -1 in the simulator.
                actions[:, 6] = actions[:, 6] < 0
                complete_chunks, remainder = divmod(len(actions), 8)
                assert complete_chunks + bool(remainder) == chunk_count
                counts["rollouts"] += 1
                counts["steps"] += len(actions)
                counts["partial_final_chunks"] += bool(remainder)
                with (directory / "action_trace.jsonl").open() as trace:
                    for i in range(complete_chunks):
                        logged = json.loads(next(trace))
                        block = actions[8 * i:8 * (i + 1)]
                        actual = hashlib.sha256(block.tobytes()).hexdigest()
                        counts["checked"] += 1
                        if actual == logged["action_sha256"]:
                            counts["matched"] += 1
                        else:
                            mismatches.append(dict(variant=variant, case_id=case, chunk_index=i,
                                                   expected=logged["action_sha256"], actual=actual))
        assert cases == {f"clean_t{task:02d}_i{init:02d}" for task in range(10) for init in (7, 8)}
        variants[variant] = counts
    return dict(variants=variants, totals={field: sum(counts[field] for counts in variants.values())
                                           for field in counts}, mismatches=mismatches,
                limitation="A partially executed final chunk cannot be reconstructed from its executed prefix.")


if __name__ == "__main__":
    result = audit()
    contents = json.dumps(result, indent=2) + "\n"
    (HERE / "executed_chunk_integrity_20261120.json").write_text(contents)
    print(contents, end="")
