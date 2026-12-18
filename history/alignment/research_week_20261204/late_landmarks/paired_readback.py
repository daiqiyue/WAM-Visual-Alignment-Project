"""Verify validation provenance and summarize paired landmark error changes."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..camera_geometry_gate.qualify import read,sha,write


def compare(rows,baseline,rng):
    by_task=defaultdict(lambda:defaultdict(list))
    for r in rows:
        by_task[r["task"]][r["episode"]].append(100*(r["errors_m"]["current_image_late_head"]-r["errors_m"][baseline]))
    counts=np.array([len(episodes) for episodes in by_task.values()])
    totals=np.array([sum(np.mean(e) for e in episodes.values()) for episodes in by_task.values()])
    draws=rng.integers(len(counts),size=(20000,len(counts)))
    intervals=np.quantile(totals[draws].sum(1)/counts[draws].sum(1),[.025,.975])
    return dict(late_minus_reference_cm=float(totals.sum()/counts.sum()), task_resampled95_cm=intervals.tolist(),
                tasks=len(counts), episodes=int(counts.sum()), targets=len(rows))


def run(folder,out):
    proof=read(folder/"verified.json")
    labels=folder/"validation.json"
    assert proof["tasks"]==list(range(10)) and len(proof["sources"])==10
    assert all(sha(Path(p))==h for p,h in proof["sources"].items())
    assert sha(folder/"models.json")==proof["models_sha256"]
    assert sha(labels)==proof["validation_sha256"]
    assert proof["plus_training_inputs"]==proof["policy_rollouts"]==0
    rows=read(labels)
    rng=np.random.default_rng(61207)
    groups={"all":rows, "early":[r for r in rows if r["stage"]=="early"],
            "partial":[r for r in rows if r["stage"]=="partial"]}
    paired={}
    for scope,cohort in groups.items():
        results={}
        for baseline in ("initial_image","current_image_initial_head"):
            results[baseline]=compare(cohort,baseline,rng)
            reported=proof["leaderboard"][scope]["estimates"]
            np.testing.assert_allclose(results[baseline]["late_minus_reference_cm"],
                                       reported["current_image_late_head"]["mean_cm"]-reported[baseline]["mean_cm"])
        paired[scope]=results
    inspection=groups["partial"]
    win=sum(r["errors_m"]["current_image_late_head"]<=.02<r["errors_m"]["initial_image"] for r in inspection)
    lose=sum(r["errors_m"]["initial_image"]<=.02<r["errors_m"]["current_image_late_head"] for r in inspection)
    write(out,dict(source=sha(folder/"verified.json"),future_deployment_gate=proof["passed_full_gate"],paired=paired,
                   partial_within_2cm_changes={"wins":win,"losses":lose},plus_training_inputs=0,rollouts=0))
    print(paired, "within 2 cm transitions",win,lose,flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("folder",type=Path)
    a.add_argument("out",type=Path)
    args=a.parse_args()
    run(args.folder,args.out)
