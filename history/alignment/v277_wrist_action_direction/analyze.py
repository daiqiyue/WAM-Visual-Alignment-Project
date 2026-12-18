"""Quantify direction and non-additivity in the verified wrist-memory interventions."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v251_pregrasp_action_causality import diagnose as original
from v273_wrist_region_action_causality import diagnose as region


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
RESULT = BASE / "verified.json"
INTERVENTIONS = region.ARMS[1:]


def decomposition(restoration, truth):
    magnitude = float(np.linalg.norm(truth))
    if magnitude <= 1e-8:
        return None
    parallel = float(restoration @ truth / magnitude**2)
    perpendicular = float(np.linalg.norm(restoration - parallel*truth) / magnitude)
    remaining = float(np.linalg.norm(restoration-truth) / magnitude)
    assert np.isclose(remaining**2, (1-parallel)**2+perpendicular**2, atol=1e-8, rtol=1e-8)
    return dict(parallel=parallel, perpendicular=perpendicular, remaining=remaining)


def fixture():
    assert decomposition(np.array([3., 4.]), np.array([5., 0.])) == {
        "parallel": .6, "perpendicular": .8, "remaining": np.sqrt(20)/5}
    assert decomposition(np.array([1., 0.]), np.zeros(2)) is None
    assert decomposition(np.array([-4., 0.]), np.array([2., 0.]))["parallel"] == -2


def freeze():
    fixture()
    assert not PLAN.exists()
    jobs = (region.BASE/"submission.txt").read_text().splitlines()
    for job in jobs:
        slurm_done(job)
    raw = region.BASE/f"GPU_{jobs[0]}/completed.json"
    accepted = read(region.RESULT)
    assert accepted["digest"] == sha(raw) and len(accepted["rows"]) == 80
    historical = original.BASE / "GPU_7222482/completed.json"
    sources = (Path(__file__), raw, region.RESULT, region.PLAN, historical, region.BASE/"submission.txt")
    p = dict(utc=now(), original_interventions=str(raw), old_actions=str(historical), expected=80,
             no_fit=True, no_new_rollouts=True, leads=[16,32],
             measure="relative parallel and perpendicular projection of first four XYZ changes toward archived native clean action",
             interaction="full-wrist change minus sum of exclusive four-cell and remaining-wrist changes",
             primary="compare whole wrist and foreground on identical states; separate fraction of restoration from movement magnitude",
             sources={str(f):sha(f) for f in sources})
    p["identity_sha256"] = digest(p)
    write(PLAN, p)
    print(p["identity_sha256"], flush=True)


def get_rows(archive, expected):
    assert set(archive["rows"]) == set(expected["rows"])
    rows = []
    for key,row in archive["rows"].items():
        old = expected["rows"][key]
        assert old["exact_physics"] == row["physics"]
        xyz = lambda action: np.asarray(action, dtype=np.float64)[:4,:3].ravel()
        baseline = xyz(row["actions"]["ood"])
        np.testing.assert_array_equal(baseline, xyz(old["blocks"]["ood"]))
        reference = xyz(old["blocks"]["clean"])-baseline
        if not row["regions"]:
            rows.append(dict(case=row["case"], task=row["task"], lead=row["lead"], visible=False))
            continue
        delta = {arm: xyz(row["actions"][arm])-baseline for arm in INTERVENTIONS}
        value = {k: decomposition(x, reference) for k,x in delta.items()}
        interaction = delta["entire_wrist"]-delta["foreground"]-delta["remaining_wrist"]
        rows.append(dict(case=row["case"], task=row["task"], lead=row["lead"], visible=True, metrics=value,
                         original_xyzgap_rms=float(np.sqrt(np.mean(reference**2))),
                         interaction=decomposition(interaction, reference)))
    return rows


def summarize(rows):
    qualified = [r for r in rows if r["visible"] and r["metrics"]["foreground"] is not None]
    tasks = sorted({r["task"] for r in qualified})
    draws = np.random.default_rng(277).integers(0,len(tasks),(10000,len(tasks)))

    def contrast(methods, key):
        pair = lambda r: np.array([r["metrics"][m][key] for m in methods], dtype=float)
        task_stats = np.stack([np.mean([pair(r) for r in qualified if r["task"]==t],axis=0) for t in tasks])
        if len(methods)==1:
            delta = task_stats[:,0]
        else:
            delta = task_stats[:,0]-task_stats[:,1]
        return dict(mean=float(delta.mean()), ci95=np.quantile(delta[draws].mean(1), [.025,.975]).tolist())

    return dict(total=len(rows), qualified=len(qualified),
        methods={a:{k:contrast([a],k) for k in ("parallel","perpendicular","remaining")} for a in INTERVENTIONS},
        mean_signed_parallel_advantage_whole_over_target=contrast(["entire_wrist","foreground"],"parallel"),
        mean_signed_parallel_advantage_target_over_equal_context=contrast(["foreground","equal_context"],"parallel"),
        median_interaction_parallel=float(np.median([x["interaction"]["parallel"] for x in qualified])),
        median_interaction_perpendicular=float(np.median([x["interaction"]["perpendicular"] for x in qualified])))


def analyze():
    fixture()
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    rows = get_rows(read(p["original_interventions"]),read(p["old_actions"]))
    assert len(rows) == p["expected"]
    summary = {str(lead):summarize([x for x in rows if x["lead"]==lead]) for lead in p["leads"]}
    assert not RESULT.exists()
    write(RESULT,dict(utc=now(),status="completed",plan=p["identity_sha256"],summary=summary,rows=rows,
                      no_fit=True,new_rollouts=0))
    for lead,r in summary.items():
        print(lead, {k:v["parallel"]["mean"] for k,v in r["methods"].items()}, r["median_interaction_perpendicular"])


if __name__ == "__main__":
    a = ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("freeze","analyze"))
    freeze() if a.parse_args().stage=="freeze" else analyze()
