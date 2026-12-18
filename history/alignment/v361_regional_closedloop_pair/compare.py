"""Pair the two regional policies on exactly the same direct development cases."""

from argparse import ArgumentParser
from pathlib import Path

from v33.common import digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import evaluate as scoring
from v348_target_vs_displaced import schedule


BASE = Path(__file__).resolve().parent
RUN = BASE.parent/"v351_region_array_recovery"
FIT_JOBS = ("7234594","7234598")
EVAL_JOBS = ("7234597","7234600")
ARMS = schedule.ARMS


def pair_contract():
    data = {arm:read(schedule.PLANS/f"{arm}.json") for arm in ARMS}
    for arm,p in data.items():
        assert arm == p["region"] and p["identity_sha256"] == digest({k:v for k,v in p.items() if k!="identity_sha256"})
        assert p["original_clean_only"] and p["native_784"] and p["teacher_only_in_loss"]
        assert p["no_plus_in_fit_or_selection"] and p["teacher"] == "DINOv3 ViT-B/16"
        assert len(p["schedule"]) == 5000 and len(p["auxiliary_stream"]) == 1250
        assert len(p["cases"]) == len(set(p["cases"])) == 140
        assert all(item["window"]["split"]=="train" for item in (*p["schedule"],*p["auxiliary_stream"]))
    left,right = data.values()
    assert {k:v for k,v in left.items() if k not in ("region","identity_sha256")} == {
            k:v for k,v in right.items() if k not in ("region","identity_sha256")}
    return data


def run():
    plans = pair_contract()
    reports,cohort,sources = {},{},{}
    for arm,fit_job,eval_job in zip(ARMS,FIT_JOBS,EVAL_JOBS,strict=True):
        slurm_done(fit_job)
        slurm_done(eval_job)
        root = RUN/arm
        official = root/"verified.json"
        proof = read(official)
        assert proof["plan"] == plans[arm]["identity_sha256"] and proof["training_job"] == fit_job
        assert proof["actual_updates"] == 5000 and proof["updated_clean_episodes"] == 308
        assert proof["complete_restore"] and proof["only_original_clean"] and proof["no_teacher_in_policy"]
        path = root/"development/paired.json"
        r = read(path)
        assert r["fixed_development_subset"] and r["clean_training_only"] and not r["teacher_in_policy"]
        assert all(sha(p)==h for p,h in r["sources"].items())
        rows = r["rows"][scoring.ARM]
        p = plans[arm]
        assert [row["case_id"] for row in rows] == p["cases"]
        receipt = proof["point"]["receipt"]
        assert proof["point"]["step"] == 15000 and sha(receipt["path"]) == receipt["sha256"]
        assert all(row["checkpoint_sha256"] == receipt["sha256"] for row in rows)
        reports[arm] = r
        cohort[arm] = [dict(row,arm=arm) for row in rows]
        sources.update({str(f):sha(f) for f in (official,path,schedule.PLANS/f"{arm}.json")})
    first,second = reports.values()
    for ref in ("matched_native","v184"):
        assert first["rows"][ref] == second["rows"][ref]
        cohort[ref] = first["rows"][ref]
    for group in cohort.values():
        assert all(a[k]==b[k] for a,b in zip(group,cohort[ARMS[0]],strict=True) for k in scoring.IDENTITY)
    metrics = {}
    for tag,n in scoring.BY_CATEGORY.items():
        block = {arm:[r for r in rows if r["category"]==tag or (tag=="OOD" and r["suite"]=="plus")]
                 for arm,rows in cohort.items()}
        assert all(len(rows)==n for rows in block.values())
        contrasts = {}
        for ref in ("displaced_neighborhood","matched_native","v184"):
            pair = block[ref]+block["target_neighborhood"]
            contrasts[ref] = dict(**paired(pair,ref,"target_neighborhood"),
                task_cluster95pp=cluster_interval(pair,ref,"target_neighborhood"))
        metrics[tag] = dict(cases=n,successes={arm:sum(r["success"] for r in rows) for arm,rows in block.items()},
                            target_vs=contrasts)
    out = BASE/"verified.json"
    assert not out.exists()
    write(out,dict(utc=now(),metrics=metrics,rows=cohort,sources=sources,original_clean_training_only=True,
                   teacher_outside_execution=True,new_scored_rollouts=0,direct_development_results=True))
    print({k:v["successes"] for k,v in metrics.items()},flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("preflight","run"))
    if p.parse_args().stage == "preflight":
        contract = pair_contract()
        print("REGIONAL_PAIR_PROTOCOL",len(contract[ARMS[0]]["cases"]),flush=True)
    else:
        run()
