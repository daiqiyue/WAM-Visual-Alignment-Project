"""Independently verify the exact late-target Slurm roster and summarize localization."""
from collections import Counter
from pathlib import Path
import base64
import gzip
import hashlib
import json
import math
import os
import statistics

STAGE = Path(__file__).parent
PLAN = STAGE / "lock.json"
ROSTER = json.loads(PLAN.read_bytes())
THRESHOLD = ROSTER["intervention_threshold_cm"]
SOURCE = ("initial", "current_narrow", "wide")


def digest(path):
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(2**20), b""):
            checksum.update(block)
        return checksum.hexdigest()


def read_log(path):
    raw = path.read_bytes()
    left = b"COSMOS_RESULTS_BEGIN\n"
    right = b"COSMOS_RESULTS_END\n"
    assert raw.count(left) == raw.count(right) == 1, path
    payload = raw.split(left, 1)[1].split(right, 1)[0]
    return json.loads(gzip.decompress(base64.b64decode(payload)))


def summaries(rows):
    grouped = {}
    for category, count in ROSTER["counts"].items():
        items = [r for r in rows if r["category"] == category]
        assert len(items) == count
        moving = [r for r in items if r["xy_motion_cm"] >= ROSTER["motion_threshold_cm"]]
        triggers = [r for r in items if r["wide_shift_cm"] >= THRESHOLD]
        assists = [r for r in triggers if r in moving and r["error_cm"]["wide"] < r["error_cm"]["initial"]]
        harmful = [r for r in triggers if r["error_cm"]["wide"] > r["error_cm"]["initial"]]
        grouped[category] = dict(cases=count, moved=len(moving),
                                 maximum_motion_cm=max(r["xy_motion_cm"] for r in items),
                                 maximum_wide_shift_cm=max(r["wide_shift_cm"] for r in items),
                                 wide_triggers=[r["case"] for r in triggers],
                                 triggers_improving_moved_estimate=[r["case"] for r in assists],
                                 triggers_worsening_estimate=[r["case"] for r in harmful],
                                 mean_error_cm={k: statistics.mean(r["error_cm"][k] for r in items) for k in SOURCE})
    return grouped


def main():
    expected = sorted(ROSTER["cases"])
    sources, rows, execution = {}, [], []
    for slot in range(3):
        path = STAGE / f"shard-{slot}.log"
        result = read_log(path)
        assert result["lock"] == digest(PLAN) and result["shard"] == slot and result["shards"] == 3
        assert result["new_policy_rollouts"] == result["plus_training_inputs"] == result["protected_cases_read"] == 0
        assert result["errors"] == {}, (path, result["errors"])
        assert [r["case"] for r in result["rows"]] == expected[slot::3]
        sources[path.name] = digest(path)
        execution.append(result["job"])
        rows.extend(result["rows"])
    for row in rows:
        spec = ROSTER["cases"][row["case"]]
        assert all(row[k] == spec[k] for k in ("category", "task", "role", "tick"))
        assert digest(Path(spec["actions"])) == ROSTER["source_hashes"][spec["actions"]]
        for arm, pos in row["positions"].items():
            error = 100*math.dist(pos[:2], row["truth"][:2])
            assert math.isclose(error,row["error_cm"][arm],abs_tol=1e-9)
        delta = 100*math.dist(row["positions"]["initial"][:2],row["positions"]["wide"][:2])
        assert math.isclose(delta,row["wide_shift_cm"],abs_tol=1e-9)
    assert Counter(r["category"] for r in rows) == Counter(ROSTER["counts"])
    groups = summaries(rows)
    background = groups["Background Textures"]
    clean = groups["Clean"]
    # Advance only with more than one measured development opportunity and no
    # worsened clean case at the already frozen 2 cm controller threshold.
    advance = len(background["triggers_improving_moved_estimate"]) >= 2 and not clean["triggers_worsening_estimate"]
    temp = STAGE / "verified.json.next"
    report = dict(plan_sha256=digest(PLAN), source_logs=sources, jobs=execution, cases=len(rows), groups=groups,
                  advance_to_matched_live_control=advance, rows=sorted(rows,key=lambda x:x["case"]),
                  plus_training_inputs=0, protected_cases_read=0, new_policy_rollouts=0)
    temp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    os.replace(temp,STAGE / "verified.json")
    print(json.dumps(dict(groups=groups, launch_matched_live=advance),indent=2))


if __name__ == "__main__":
    main()

