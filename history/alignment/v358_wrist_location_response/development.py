"""Direct fixed-case evaluation of one trained joint-supervision policy."""

from argparse import ArgumentParser
from contextlib import contextmanager
import os
from pathlib import Path
from unittest.mock import patch

from v33.common import digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import evaluate as endpoint

from . import experiment


BASE = experiment.BASE
OUT = BASE/"development"
REGISTRY = OUT/"registry.json"
ARM = "location_and_response"
REFS = ("matched_native", "location_only", "response_only")
STEP = 10000
RESPONSE = BASE.parent/"v202_joint_response_training/development"
QUALIFIED = ("compute-node", "compute-node", "compute-node")


def historical():
    p = experiment.checked()
    a = read(endpoint.ANCHOR)
    assert a["complete_protocol"] and a["protocol"] == p["protocol"]
    assert a["checkpoints"]["native"] == p["controls"]["native"]["receipt"]["sha256"]
    assert [r["case_id"] for r in a["rows"]] == p["cases"]
    response_ref = RESPONSE/"paired_verified_prefix_plus120.json"
    b = read(response_ref)
    assert b["full_protocol"] and b["protocol"] == p["protocol"]
    assert [r["case_id"] for r in b["rows"]] == p["cases"]
    raw_paths = [RESPONSE/f"verified_shard{i}.json" for i in range(7)]
    sources = {str(f):sha(f) for f in (endpoint.ANCHOR,response_ref,*raw_paths)}
    replies = []
    for f in raw_paths:
        source = read(f)
        slurm_done(source["job"])
        assert sha(f) == b["source_sha256"][str(f)]
        replies.extend(source["rows"])
    for x,y,z in zip(a["rows"],b["rows"],replies,strict=True):
        assert all(x[k] == z[k] for k in endpoint.IDENTITY)
        assert y["case_id"] == x["case_id"] and y["native"] == x["native"]
        assert y["wrist_v184"] == x["candidate"] and y["joint_response"] == z["success"]
    refs = dict(matched_native=[dict(r,arm="matched_native",success=r["native"]) for r in a["rows"]],
                location_only=[dict(r,arm="location_only",success=r["candidate"]) for r in a["rows"]],
                response_only=[dict(r,arm="response_only") for r in replies])
    return refs,sources


def freeze(job):
    slurm_done(job)
    p = experiment.checked()
    verified = BASE/"verified_full.json"
    result = read(verified)
    assert result["plan"] == p["identity_sha256"] and result["updates"] == experiment.FULL
    assert result["restore_exact"] and result["shared_writes"] == 0 and result["teacher_absent"]
    assert result["original_clean_only"] and result["coverage"]["unique_episodes"] == 308
    audit_path = Path(result["trace"]).with_name("completed.json")
    receipt = result["checkpoint"]
    assert sha(audit_path) == result["qualification_sha256"] and sha(receipt["path"]) == receipt["sha256"]
    point = dict(step=STEP,receipt=receipt,fingerprint=result["fingerprint"],full_restore_exact=True)
    manifest,protocol = endpoint.REFERENCE.checked()
    assert manifest["case_ids"] == p["cases"] and p["protocol"] == protocol["identity_sha256"]
    _,sources = historical()
    available,fs = endpoint.quota(),os.statvfs(BASE)
    assert min(available["hard_limit_bytes"]-available["used_bytes"],fs.f_bavail*fs.f_frsize) >= endpoint.shared.hard.LOCAL_BYTES
    assert min(available["file_limit"]-available["files"],fs.f_favail) >= 3000
    files = (Path(__file__),BASE/"SCORE_GPU.sbatch",BASE/"DEVELOPMENT_CPU.sbatch",verified,
             experiment.PLAN,endpoint.REFERENCE.MANIFEST,endpoint.RENDERER.CONTRACT,audit_path)
    sources.update({str(f):sha(f) for f in files})
    plan = dict(utc=now(),arm=ARM,point=point,cases=p["cases"],protocol=p["protocol"],
                clean_fixture=manifest["fixtures"]["clean_t00_i07"], replan_steps=8,
                renderer=endpoint.RENDERER.checked(endpoint.RENDERER.CONTRACT)["identity_sha256"],
                original_clean_fit_only=True,plus_not_used_for_fit=True,shared_writes=0,sources=sources)
    plan["identity_sha256"] = digest(plan)
    destination = OUT/ARM/"plan.json"
    assert not destination.exists()
    write(destination,plan)
    registry = dict(utc=now(),arms={ARM:dict(path=str(destination),identity_sha256=plan["identity_sha256"])},
                    protocol=p["protocol"],candidate_clean_minimum=0,development_only=True,
                    fixed_endpoint=True,original_clean_only=True)
    registry["identity_sha256"] = digest(registry)
    write(REGISTRY,registry)


@contextmanager
def evaluator(arm):
    assert arm == ARM
    directory = OUT/arm
    with patch.multiple(endpoint.RUNNER,BASE=BASE,OUT=directory,PLAN=directory/"plan.json",
                        ARM=arm,ASSET_ROOT=directory/"private_rollouts",LAST=STEP,
                        EVAL_BYTES=endpoint.shared.hard.LOCAL_BYTES,fit_plan=experiment.checked,
                        Budget=endpoint.shared.hard.case_budget):
        yield


def compare(registry):
    p = read(registry["arms"][ARM]["path"])
    refs,sources = historical()
    scored = []
    for index in range(7):
        proof_path = OUT/ARM/f"verified_shard{index}.json"
        record = read(proof_path)
        slurm_done(record["job"])
        assert record["eval_plan_sha256"] == p["identity_sha256"] and len(record["rows"]) == 20
        assert all(r["checkpoint_sha256"] == p["point"]["receipt"]["sha256"] for r in record["rows"])
        sources[str(proof_path)] = sha(proof_path)
        scored.extend(record["rows"])
    assert [r["case_id"] for r in scored] == p["cases"]
    for rows in refs.values():
        assert all(a[k] == b[k] for a,b in zip(scored,rows,strict=True) for k in endpoint.IDENTITY)
    results,cohort = {},{ARM:scored,**refs}
    for key,count in endpoint.BY_CATEGORY.items():
        selection = {arm:[r for r in rows if r["category"] == key or (key == "OOD" and r["suite"] == "plus")]
                     for arm,rows in cohort.items()}
        assert all(len(r) == count for r in selection.values())
        contrasts = {}
        for label in REFS:
            batch = selection[label] + selection[ARM]
            contrasts[label] = dict(**paired(batch,label,ARM), task_cluster_95pp=cluster_interval(batch,label,ARM))
        results[key] = dict(cases=count,successes={k:sum(r["success"] for r in ls) for k,ls in selection.items()},
                            contrasts=contrasts)
    target = OUT/"paired.json"
    assert not target.exists()
    write(target,dict(utc=now(),registry=registry["identity_sha256"],direct_fixed_development=True,
          new_training_for_evaluation=0,metrics=results,rows=cohort,sources=sources))


def dispatch(job):
    if not REGISTRY.exists():
        freeze(job)
    shared = endpoint.shared
    submit = shared.submit

    def submit_score(args):
        assert Path(args[-3]) == BASE/"GPU.sbatch" and args[-2] == ARM
        return submit([*args[:-3],str(BASE/"SCORE_GPU.sbatch"),*args[-2:]])

    with patch.multiple(shared,BASE=BASE,OUT=OUT,REGISTRY=REGISTRY,ARMS=(ARM,),
                        qualified_nodes=lambda _:list(QUALIFIED),evaluator=evaluator,summarize=compare,
                        submit=submit_score):
        shared.dispatch()


def score(arm,shard):
    with evaluator(arm), patch.object(endpoint.RENDERER,"score_cases",endpoint.shared.hard.compact_video.score_cases):
        endpoint.RUNNER.score(int(shard))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("dispatch","score","historical"))
    parser.add_argument("args",nargs="*")
    args = parser.parse_args()
    if args.stage == "historical":
        refs,_ = historical()
        print("FIXED_HISTORICAL_MATCH", {k:len(v) for k,v in refs.items()},flush=True)
    else:
        {"dispatch":dispatch,"score":score}[args.stage](*args.args)
