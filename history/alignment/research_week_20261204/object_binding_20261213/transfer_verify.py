"""Verify task exclusion and all published world/wrist errors."""

from collections import Counter, defaultdict
from math import dist
from statistics import mean

from transfer import ARMS, HERE, LOCK, SOURCE, wide


def main():
    train=wide.read(SOURCE/"input_lock.json")["cases"]["train"]
    source_tasks={r["task"] for r in train.values()}
    result=wide.read(HERE/"transfer_verified.json")
    models=wide.read(HERE/"transfer_weights.json")
    assert result["weights"]==wide.digest(HERE/"transfer_weights.json")
    assert result["lock"]==models["lock"]==wide.digest(LOCK)
    assert result["protected_cases_read"]==result["new_policy_scores"]==result["plus_training_inputs"]==0
    tasks={r["task"] for r in result["rows"]}
    assert tasks==set(map(int,models["models"]))
    for task in tasks:
        model=models["models"][str(task)]
        expected={r["episode"] for r in train.values() if r["task"]!=task}
        assert set(model["source_tasks"])==source_tasks-{task}
        assert model["source_episodes"]==len(expected)
    val=wide.read(SOURCE/"input_lock.json")["cases"]["validation"]
    wanted={(r["task"],r["episode"],r["lead"],r["goal"][1]):r["xyz"] for r in val.values()}
    assert len(wanted)==len(result["rows"])==165
    groups=defaultdict(list)
    for r in result["rows"]:
        assert r["true_xyz"]==wanted[r["task"],r["episode"],r["lead"],r["role"]]
        for a in ARMS:
            assert abs(r["errors"][a]-dist(r["true_xyz"][:2],r["predictions"][a][:2])*100)<1e-10
        groups[r["lead"],r["episode"]].append(r)
    for lead in (16,8,0):
        group=[r for (k,e),r in groups.items() if k==lead]
        actual=result["by_lead"][str(lead)]
        assert actual["episodes"]==len(group)
        for arm in ARMS:
            assert abs(actual["xy_cm"][arm]-mean(mean(r["errors"][arm] for r in v) for v in group))<1e-10
    receipt=dict(source=wide.digest(HERE/"transfer_verified.json"),checked=165,validation_tasks=sorted(tasks),
                 original_clean_episodes=46,coverage_per_lead=dict(Counter(r["lead"] for r in result["rows"])),
                 enforced_leave_task_out=True)
    wide.write(HERE/"transfer_independent.json",receipt)
    print(receipt,flush=True)


if __name__=="__main__":
    main()
