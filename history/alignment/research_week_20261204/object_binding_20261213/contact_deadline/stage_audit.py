"""Decompose paired endpoint outcomes using the verified two-clause task goals."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
NAMES = ("original","clean_goal","live_goal")
OTHER = {4:"(on white_yellow_mug_1 plate_2)",
         6:"(on chocolate_pudding_1 living_room_table_plate_right_region)"}
MAIN = "(on porcelain_mug_1 plate_1)"


def read(path):
    return json.loads(path.read_bytes())


def goal_check(case):
    bddl = Path(case["bddl"])
    raw = bddl.read_bytes()
    assert sha256(raw).hexdigest() == case["bddl_sha256"]
    text = " ".join(raw.decode().lower().split())
    tail = text[text.index("(:goal "):]
    expected = f"(:goal (and {MAIN} {OTHER[case['task_index']]}) ) )"
    assert tail == expected


def run(summary_path):
    summary = read(summary_path)
    plan = read(HERE/"lock.json")
    fields = {}
    for label in summary["segments"]:
        segment = HERE/label["archive"]
        assert sha256(segment.read_bytes()).hexdigest() == label["sha256"]
        rows = read(segment)["rows"]
        for expected,item in zip(plan["cases"][label["slot"]],rows,strict=True):
            spec = expected["case"]
            goal_check(spec)
            assert item["case"] == spec["case_id"] and item["task"] == spec["task_index"]
            fields[item["case"]] = item
    assert len(fields) == summary["verified_cases"]
    regions = defaultdict(list)
    for row in fields.values():
        where = row["category"]
        regions[where if where in ("Clean","Language Instructions") else "primary"].append(row)
    evidence = {}
    for scope,cohort in regions.items():
        stats = {}
        for arm in NAMES:
            states = Counter()
            for case in cohort:
                result = case["arms"][arm]
                if result["success"]:
                    assert result["target_terminal"] is True
                    states["both"] += 1
                elif result["target_terminal"] is True:
                    states["mug_only"] += 1
                elif result["target_terminal"] is False:
                    states["mug_false_other_unresolved"] += 1
                else:
                    states["unresolved"] += 1
            stats[arm] = dict(states)
        changes = {}
        for ref_name in NAMES[:2]:
            for name in ("live_goal",) if ref_name=="clean_goal" else NAMES[1:]:
                local_gain = []
                lost_other_only = []
                for item in cohort:
                    ref = item["arms"][ref_name]
                    current = item["arms"][name]
                    if ref["target_terminal"] is False and current["target_terminal"] is True and not current["success"]:
                        local_gain.append(item["case"])
                    if ref["success"] and current["target_terminal"] is True and not current["success"]:
                        lost_other_only.append(dict(case=item["case"],command_budget=ref["source_commands_available"],
                                                    last_command=current["steps"],task=item["task"]))
                changes[f"{ref_name}_to_{name}"] = dict(new_mug_without_whole=local_gain,
                                                        inferred_other_failure=lost_other_only)
        evidence[scope] = dict(endpoints=stats,paired=changes)
    return dict(summary=str(summary_path),summary_sha256=sha256(summary_path.read_bytes()).hexdigest(),
                verified_all=summary["verified_all"],total=len(fields),evidence=evidence,
                endpoint_scope="the archived per-case action budget, including early successful tapes",
                method="if the main predicate holds and the AND goal fails, the single other predicate is false")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--summary",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    result = run(args.summary)
    with args.out.open("x") as f:
        json.dump(result,f,indent=2)
    print(result["total"],str(result["evidence"])[:2000])
