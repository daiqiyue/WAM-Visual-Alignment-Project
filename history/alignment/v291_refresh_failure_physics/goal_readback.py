"""Locate goal-predicate failures using the verified archived physical traces."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


BASE = Path(__file__).resolve().parent
SOURCE = BASE / "verified_full.json"
OUT = BASE / "goal_readback.json"


def trace(event, target):
    raw = Path(event["trace"]).read_bytes()
    assert sha256(raw).hexdigest() == event["sha256"]
    saved = json.loads(raw)
    goals = saved["goals"]
    assert goals and target in saved["subjects"]
    samples = [s[-1] for s in saved["samples"]]
    assert len(samples) == event["steps"] + 1 and all(len(s) == len(goals) for s in samples)
    first = [next((t for t, values in enumerate(samples) if values[i]), None) for i in range(len(goals))]
    assert first == event["goal_steps"]
    ids = [i for i, goal in enumerate(goals) if goal[1] == target]
    per_goal = [dict(predicate=goal, first=first[i], true_steps=sum(values[i] for values in samples),
                     true_at_stop=samples[-1][i]) for i,goal in enumerate(goals)]
    return dict(goals=per_goal, target_goal_ids=ids, any_goal_ever=any(t is not None for t in first),
                all_goals_ever=all(t is not None for t in first),
                max_simultaneous=max(map(sum, samples)), all_at_stop=all(samples[-1]),
                target_goal_ever=any(first[i] is not None for i in ids) if ids else None)


def main():
    raw = SOURCE.read_bytes()
    proof = json.loads(raw)
    assert proof["only_archived_actions"] and proof["no_new_scored_rollouts"]
    assert proof["pairs"] == len(proof["rows"]) == 18
    report, rows = Counter(), []
    for entry in proof["rows"]:
        case, winner, target = (entry[k] for k in ("case_id","winning_arm","target"))
        arms = {name:trace(event,target) for name,event in entry["events"].items()}
        assert set(arms) == {"native","refresh"}
        assert [key for key,item in arms.items() if item["all_at_stop"]] == [winner]
        data = entry["events"]["refresh"]
        stable_and_moved = data["sustained_bilateral"] is not None and data["moved_2cm"] is not None
        if winner == "native":
            fresh = arms["refresh"]
            report["regressions"] += 1
            report["target_predicate_defined"] += fresh["target_goal_ever"] is not None
            report["ever_any_task_predicate"] += fresh["any_goal_ever"]
            report["ever_all_task_predicates_individually"] += fresh["all_goals_ever"]
            report["ever_a_target_predicate"] += fresh["target_goal_ever"] is True
            report["stable_and_moved"] += stable_and_moved
            report["stable_and_moved_with_target_predicate"] += stable_and_moved and fresh["target_goal_ever"] is not None
            report["stable_and_moved_without_reaching_target_predicate"] += stable_and_moved and fresh["target_goal_ever"] is False
        rows.append(dict(case_id=case, category=entry["category"], winner=winner, target=target,
                         refresh_stable_and_moved=stable_and_moved, arms=arms))
    assert len({r["case_id"] for r in rows}) == len(rows)
    result = dict(scope="Existing outcome flips only. No policy sampling, fitting or new scores.",
                  source=str(SOURCE), source_sha256=sha256(raw).hexdigest(), regressions=dict(report), rows=rows)
    with OUT.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(dict(report))


if __name__ == "__main__":
    main()
