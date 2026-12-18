"""Independently compare the two teacher arms on identical completed rollouts."""

import argparse

from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import evaluate, train

from . import experiment


def compare(dino2_job,dino3_job):
    for job in (dino2_job,dino3_job):
        slurm_done(job)
    sources=(train.BASE/"development/paired.json",experiment.OUT/"paired.json")
    old, new=map(read,sources)
    plans=[read(path) for path in (train.PLAN,experiment.PLAN)]
    assert plans[1]["matched_dinov2_plan"]==plans[0]["identity_sha256"]
    assert all(plans[1][k]==plans[0][k] for k in ("cases","protocol","schedule","checkpoint","control"))
    assert all(x["fixed_development_subset"] and x["clean_training_only"] and not x["teacher_in_policy"] for x in (old,new))
    old_rows,new_rows=[x["rows"] for x in (old,new)]
    assert all(old_rows[k]==new_rows[k] for k in ("matched_native","v184"))
    a,b=[x[evaluate.ARM] for x in (old_rows,new_rows)]
    assert [r["case_id"] for r in a]==[r["case_id"] for r in b]==plans[0]["cases"]
    assert all(u[k]==v[k] for u,v in zip(a,b,strict=True) for k in evaluate.IDENTITY)
    rows=[dict(r,arm=name) for name,records in (("dinov2",a),("dinov3",b)) for r in records]
    table={}
    for tag,count in evaluate.BY_CATEGORY.items():
        cohort=[r for r in rows if r["category"]==tag or (tag=="OOD" and r["suite"]=="plus")]
        assert len(cohort)==2*count
        score={a:sum(r["success"] for r in cohort if r["arm"]==a) for a in ("dinov2","dinov3")}
        table[tag]=dict(successes=score,**paired(cohort,"dinov2","dinov3"),
                        task_cluster_95pp=cluster_interval(cohort,"dinov2","dinov3"))
    dest=experiment.BASE/"paired_teacher_contrast.json"
    assert not dest.exists()
    write(dest,dict(utc=now(),original_clean_only=True,protocol=plans[0]["protocol"],
                    development_only=True,matched_controls_verified=True,metrics=table,rows=rows,
                    sources={str(p):sha(p) for p in (*sources,train.PLAN,experiment.PLAN)}))
    print(table,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dino2_job")
    parser.add_argument("dino3_job")
    args=parser.parse_args()
    compare(args.dino2_job,args.dino3_job)
