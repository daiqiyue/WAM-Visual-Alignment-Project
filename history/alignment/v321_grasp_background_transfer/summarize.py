"""Report fixed same-state background transfer and the prior common-failure subgroup."""

from pathlib import Path

import numpy as np

from v33.common import now, sha, write
from v227_clean_metric_geometry.depth import read


BASE = Path(__file__).resolve().parent
PREVIOUS = BASE.parent / "reports/native784_shared_failures_6arms_20261121.json"
ARMS = ("proprio_time", "memory", "dino")
SCOPES = ("all", "prior_all_six_failed")
VIEWS = ("agentview", "robot0_eye_in_hand")


def aggregate(rows, groups):
    tasks = np.unique(groups)
    draws = np.random.default_rng(321).integers(0, len(tasks), (10000, len(tasks)))
    summary = {}
    clean = {a: np.array([x["clean"][a] for x in rows]) for a in ARMS}
    bg = {a: np.array([x["background"][a] for x in rows]) for a in ARMS}
    for arm in ARMS:
        delta = bg[arm] - bg[ARMS[0]]
        per_task_delta = np.array([delta[groups == t].mean() for t in tasks])
        summary[arm] = dict(clean_px=float(clean[arm].mean()), background_px=float(bg[arm].mean()),
                            change_px=float((bg[arm]-clean[arm]).mean()),
                            background_better_than_proprio_n=int((delta < 0).sum()),
                            background_minus_proprio_task_bootstrap_95=np.quantile(per_task_delta[draws].mean(axis=1), [.025,.975]).tolist())
    dino = bg["dino"] - bg["memory"]
    delta = np.array([dino[groups == t].mean() for t in tasks])
    return dict(n=len(rows), tasks=len(tasks), readouts=summary,
                dino_minus_native_background_px=float(dino.mean()),
                dino_minus_native_background_task_bootstrap_95=np.quantile(delta[draws].mean(axis=1), [.025,.975]).tolist())


def run():
    new = BASE/"verified.json"
    evidence = read(new)
    prior = {r["case_id"]: r for r in read(PREVIOUS)["rows"] if r["category"] == "Background Textures"}
    cases = evidence["rows"]
    assert len(prior) == len(cases) == evidence["pairs"] == 40 and prior.keys() == cases.keys()
    assert evidence["clean_only_fit"] and evidence["new_rollouts"] == evidence["new_policy_updates"] == 0
    summaries = {}
    for view in VIEWS:
        summaries[view] = {}
        for scope in SCOPES:
            selected = [case for case in cases if view in cases[case]["scores"] and
                        (scope == SCOPES[0] or not any(prior[case]["outcomes"].values()))]
            observed = [cases[case]["scores"][view] for case in selected]
            task = np.array([prior[case]["task_index"] for case in selected])
            summaries[view][scope] = aggregate(observed, task)
    output = BASE/"summary.json"
    assert not output.exists()
    write(output, dict(utc=now(), sources={str(f):sha(f) for f in (new, PREVIOUS, Path(__file__))},
                      scope="same archived physical states, localization only, fixed prior failures annotated after fitting",
                      no_policy_updates=True, summary=summaries))
    print(summaries, flush=True)


if __name__ == "__main__":
    run()
