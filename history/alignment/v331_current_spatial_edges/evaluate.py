"""Direct LIBERO and LIBERO-Plus development scoring for the clean-trained policy."""

from argparse import ArgumentParser
from contextlib import contextmanager
import os
from pathlib import Path
from unittest.mock import patch

from v33.common import digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v110_key_selected_evaluation.dispatch_ood import observe
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v300_soft_stereo_closed_loop import evaluate as shared
from v305_stereo_distillation_development.evaluate import IDENTITY, quota

from . import train


BASE = train.BASE
OUT = BASE / "development"
REGISTRY = OUT / "registry.json"
ARM = "current_spatial_edges"
ARMS = (ARM,)
RUNNER = shared.OBS
REFERENCE = shared.hard.reference
RENDERER = shared.hard.renderer
ANCHOR = shared.hard.pairing.ANCHOR
MATCHED = train.baseline.control.OUT.parent / "development/matched_native"
BY_CATEGORY = {"Clean":20,"OOD":120,"Light Conditions":40,"Background Textures":40,"Sensor Noise":40}


def freeze(audit_job):
    slurm_done(audit_job)
    assert not REGISTRY.exists()
    p=train.checked()
    verified=BASE/"verified.json"
    score=read(verified)
    assert score["plan"]==p["identity_sha256"] and score["actual_updates"]==5000
    assert score["complete_restore"] and score["only_original_clean"] and score["no_teacher_in_policy"]
    assert all(sha(f)==h for f,h in score["sources"].items())
    point=score["point"]
    archive=BASE/"archive_receipt.json"
    if archive.exists():
        archived=read(archive)
        if archived["status"]=="archived":
            assert archived["sha256"]==point["receipt"]["sha256"] and sha(archived["path"])==archived["sha256"]
            point=dict(point,receipt=dict(point["receipt"],path=archived["path"]))
    assert point["step"]==15000 and sha(point["receipt"]["path"])==point["receipt"]["sha256"]
    manifest,protocol=REFERENCE.checked()
    assert p["cases"]==manifest["case_ids"] and p["protocol"]==protocol["identity_sha256"]
    assert p["protocol"]==read(ANCHOR)["protocol"] and len(manifest["case_ids"])==140
    files=[Path(__file__),BASE/"DEVELOPMENT_GPU.sbatch",BASE/"DEVELOPMENT_CPU.sbatch",
           train.PLAN,verified,REFERENCE.MANIFEST,RENDERER.CONTRACT,ANCHOR]
    for i in range(7):
        f=MATCHED/f"verified_shard{i}.json"
        proof=read(f)
        slurm_done(proof["job"])
        assert len(proof["rows"])==20
        assert all(r["checkpoint_sha256"]==p["control"]["receipt"]["sha256"] for r in proof["rows"])
        assert [r["case_id"] for r in proof["rows"]]==manifest["case_ids"][20*i:20*(i+1)]
        files.append(f)
    available=quota()
    assert available["hard_limit_bytes"]-available["used_bytes"]>=shared.hard.LOCAL_BYTES
    assert available["file_limit"]-available["files"]>=3000
    renderer=RENDERER.checked(RENDERER.CONTRACT)["identity_sha256"]
    eval_plan=dict(utc=now(),arm=ARM,point=point,cases=p["cases"],protocol=p["protocol"],
                   clean_fixture=manifest["fixtures"]["clean_t00_i07"],renderer=renderer,
                   replan_steps=8,original_clean_fit_only=True,plus_not_used_for_fit=True,shared_writes=0,
                   sources={str(f):sha(f) for f in files})
    eval_plan["identity_sha256"]=digest(eval_plan)
    path=OUT/ARM/"plan.json"
    assert not path.exists()
    write(path,eval_plan)
    registry=dict(utc=now(),arms={ARM:dict(path=str(path),identity_sha256=eval_plan["identity_sha256"])},
                  protocol=p["protocol"],original_clean_only=True,candidate_clean_minimum=0,
                  score_all_fixed_plus_even_if_clean_regresses=True,direct_policy=True,
                  matched_checkpoint=p["control"]["receipt"]["sha256"])
    registry["identity_sha256"]=digest(registry)
    write(REGISTRY,registry)


@contextmanager
def evaluator(arm):
    assert arm==ARM
    directory=OUT/arm
    with patch.multiple(RUNNER,BASE=BASE,OUT=directory,PLAN=directory/"plan.json",ARM=arm,
                        ASSET_ROOT=directory/"private_rollouts",LAST=15000,EVAL_BYTES=shared.hard.LOCAL_BYTES,
                        fit_plan=train.checked,Budget=shared.hard.case_budget):
        yield


def summarize(registry):
    plan=read(registry["arms"][ARM]["path"])
    anchor=read(ANCHOR)
    sources={str(ANCHOR):sha(ANCHOR)}
    candidate, matched = [], []
    for index in range(7):
        output=OUT/ARM/f"verified_shard{index}.json"
        control=MATCHED/output.name
        candidate_proof,control_proof=read(output),read(control)
        assert candidate_proof["eval_plan_sha256"]==plan["identity_sha256"]
        for f, data, digest_ in ((output,candidate_proof,plan["point"]["receipt"]["sha256"]),
                                 (control,control_proof,registry["matched_checkpoint"])):
            assert observe(data["job"])==("COMPLETED","0:0") and len(data["rows"])==20
            assert all(r["checkpoint_sha256"]==digest_ for r in data["rows"])
            sources[str(f)]=sha(f)
        candidate.extend(candidate_proof["rows"])
        matched.extend(dict(r,arm="matched_native") for r in control_proof["rows"])
    baseline=[dict(r,arm="v184",success=r["candidate"]) for r in anchor["rows"]]
    assert len(candidate)==len(matched)==len(baseline)==140 and len(set(plan["cases"]))==140
    for i,(a,b,c) in enumerate(zip(candidate,matched,baseline,strict=True)):
        assert all(a[key]==b[key]==c[key] for key in IDENTITY)
        assert a["case_id"]==plan["cases"][i] and a["arm"]==ARM
    scores={}
    for group,count in BY_CATEGORY.items():
        all_rows=[r for r in (*candidate,*matched,*baseline) if r["category"]==group or (group=="OOD" and r["suite"]=="plus")]
        assert len(all_rows)==3*count
        result={name:sum(r["success"] for r in all_rows if r["arm"]==name) for name in (ARM,"matched_native","v184")}
        contrasts={}
        for ref in ("matched_native","v184"):
            block=[r for r in all_rows if r["arm"] in (ARM,ref)]
            contrasts[ref]=dict(**paired(block,ref,ARM),task_cluster_95pp=cluster_interval(block,ref,ARM))
        scores[group]=dict(count=count,successes=result,contrasts=contrasts)
    dst=OUT/"paired.json"
    assert not dst.exists()
    write(dst,dict(utc=now(),registry=registry["identity_sha256"],teacher_in_policy=False,
                   clean_training_only=True,fixed_development_subset=True,metrics=scores,
                   rows={ARM:candidate,"matched_native":matched,"v184":baseline},sources=sources))


def dispatch(audit_job):
    OUT.mkdir(exist_ok=True)
    if not REGISTRY.exists():
        freeze(audit_job)
    with patch.multiple(shared,BASE=BASE,OUT=OUT,REGISTRY=REGISTRY,ARMS=ARMS,
                        evaluator=evaluator,summarize=summarize):
        shared.dispatch()


def score(shard):
    with evaluator(ARM),patch.object(RENDERER,"score_cases",shared.hard.compact_video.score_cases):
        RUNNER.score(shard)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    mode=cli.add_subparsers(dest="stage",required=True)
    mode.add_parser("dispatch").add_argument("audit_job")
    gpu=mode.add_parser("score")
    gpu.add_argument("arm",choices=ARMS)
    gpu.add_argument("shard",type=int,choices=range(7))
    args=cli.parse_args()
    dispatch(args.audit_job) if args.stage=="dispatch" else score(args.shard)
