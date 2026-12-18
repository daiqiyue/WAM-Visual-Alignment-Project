"""Summarize paired closed-loop effects once all four arms are independently verified."""

import argparse
from pathlib import Path

import numpy as np

from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import evaluate, train
from v333_dinov3_spatial_edges import experiment as dino3
from v335_spatial_video_gradient_cap import experiment as capped

from . import experiment


ARMS={"v2":train.BASE,"v3":dino3.BASE,"v2_cap":capped.BASE,"v3_cap":experiment.BASE}
CONTRASTS={"teacher_uncapped":("v2","v3"),"teacher_capped":("v2_cap","v3_cap"),
           "cap_dinov2":("v2","v2_cap"),"cap_dinov3":("v3","v3_cap")}
ANCHORS=("matched_native","v184")


def match():
    files={}
    for name,base in ARMS.items():
        files[name]=[base/"plan.json",base/"development/paired.json"]
    plans={name:read(files[name][0]) for name in ARMS}
    common=plans["v2"]
    for p in plans.values():
        assert all(common[k]==p[k] for k in ("schedule","cases","protocol","checkpoint","control"))
        assert p["original_clean_only"] and p["no_plus_in_fit_or_selection"]
    assert plans["v3_cap"]["matched_dinov3_plan"]==plans["v3"]["identity_sha256"]
    assert plans["v3_cap"]["matched_dinov2_capped_plan"]==plans["v2_cap"]["identity_sha256"]
    evidence={name:read(files[name][1]) for name in ARMS}
    raw={}
    for name,report in evidence.items():
        assert report["clean_training_only"] and report["fixed_development_subset"] and not report["teacher_in_policy"]
        assert all(sha(p)==h for p,h in report["sources"].items())
        for anchor in ANCHORS:
            assert report["rows"][anchor]==evidence["v2"]["rows"][anchor]
        raw[name]=[dict(r,arm=name) for r in report["rows"][evaluate.ARM]]
    raw.update({name:evidence["v2"]["rows"][name] for name in ANCHORS})
    for group in raw.values():
        assert [r["case_id"] for r in group]==common["cases"]
        assert all(a[k]==b[k] for a,b in zip(group,raw["v2"],strict=True) for k in evaluate.IDENTITY)
    return common,raw,{str(f):sha(f) for pair_ in files.values() for f in pair_}


def interaction(cases):
    tasks=sorted({r["task_index"] for r in cases})
    scores={t:[] for t in tasks}
    for r in cases:
        scores[r["task_index"]].append(r["v3_cap"]-r["v3"]-r["v2_cap"]+r["v2"])
    by_task=np.array([np.mean(scores[t]) for t in tasks])
    draws=np.random.default_rng(338).integers(len(tasks),size=(10000,len(tasks)))
    return dict(task_equal_mean_pp=float(by_task.mean()*100),
                task_interval_pp=(100*np.quantile(by_task[draws].mean(1),[.025,.975])).tolist())


def run(*jobs):
    assert len(jobs)==4
    for job in jobs:
        slurm_done(job)
    common,raw,sources=match()
    table={}
    for tag,count in evaluate.BY_CATEGORY.items():
        cohort={name:[r for r in group if r["category"]==tag or (tag=="OOD" and r["suite"]=="plus")] for name,group in raw.items()}
        assert all(len(group)==count for group in cohort.values())
        row={name:sum(r["success"] for r in group) for name,group in cohort.items()}
        effects={}
        contrasts={**CONTRASTS,**{f"{name}_vs_{anchor}":(anchor,name) for name in ARMS for anchor in ANCHORS}}
        for label,(reference,candidate) in contrasts.items():
            examples=cohort[reference]+cohort[candidate]
            effects[label]=dict(**paired(examples,reference,candidate),
                                task_cluster_95pp=cluster_interval(examples,reference,candidate))
        paired_cases=[dict(task_index=a["task_index"],**{name:r["success"] for name,r in zip(ARMS,(a,b,c,d),strict=True)})
                      for a,b,c,d in zip(*(cohort[name] for name in ARMS),strict=True)]
        table[tag]=dict(cases=count,successes=row,contrasts=effects,interaction=interaction(paired_cases))
    out=experiment.BASE/"factorial_paired.json"
    assert not out.exists()
    write(out,dict(utc=now(),clean_training_only=True,development_only=True,protocol=common["protocol"],
                   metrics=table,rows=raw,sources=sources))
    print(table,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("jobs",nargs=4)
    run(*cli.parse_args().jobs)
