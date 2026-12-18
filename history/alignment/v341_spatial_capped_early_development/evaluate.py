"""Directly test a predeclared early capped checkpoint against exact-budget native."""

from argparse import ArgumentParser
from contextlib import contextmanager
import hashlib
from pathlib import Path
from unittest.mock import patch

from v33.common import digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v110_key_selected_evaluation.dispatch_ood import observe
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import evaluate as endpoint
from v335_spatial_video_gradient_cap import experiment as capped
from v336_spatial_matched_750 import control


BASE=Path(__file__).resolve().parent
OUT=BASE/"development"
REGISTRY=OUT/"registry.json"
ARMS=("capped_750","native_750")
STAGE=10750
AUDIT="7233435"
NATIVE_JOB="7233434"
FIXED_ACTION_FACTOR=1.03
FIXED_EDGE_FACTOR=.95


def payload_identity(receipt,plan):
    import torch
    from v92_checkpoint_io.checkpoint import decompress,stream_sha

    path=Path(receipt["path"])
    assert path.stat().st_size==receipt["bytes"] and sha(path)==receipt["sha256"]
    with path.open("rb") as stream:
        data=decompress(stream)
    assert data.getbuffer().nbytes==receipt["uncompressed_bytes"]
    assert stream_sha(data)==receipt["uncompressed_sha256"]
    checkpoint=torch.load(data,map_location="cpu",weights_only=False)
    assert checkpoint["version"]=="v84_head_fit_v1" and checkpoint["step"]==STAGE
    assert checkpoint["plan_sha256"]==plan["identity_sha256"] and checkpoint["sources"]==plan["sources"]
    assert checkpoint["coverage"]["split"]=="train" and checkpoint["coverage"]["unique_episodes"]==308
    assert checkpoint["exact_training_resume_available"] and checkpoint["optimizer"] is not None
    value=hashlib.sha256()
    for name,param in checkpoint["parameters"].items():
        assert torch.isfinite(param).all()
        value.update(name.encode())
        value.update(param.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return value.hexdigest()


def eligible(metrics):
    return (all(metrics[k]["candidate"]<=FIXED_ACTION_FACTOR*metrics[k]["reference"] for k in ("mae","first_four"))
            and metrics["spatial"]["candidate"]<=FIXED_EDGE_FACTOR*metrics["spatial"]["reference"]
            and metrics["spatial"]["delta95"][1]<0)


def freeze():
    slurm_done(AUDIT)
    proof_file=control.BASE/"paired_10750_capped.json"
    proof=read(proof_file)
    assert proof["native_job"]==NATIVE_JOB and proof["training_job"]=="7233342"
    assert proof["same_budget"]==750 and proof["clean_only"] and proof["not_a_closed_loop_result"]
    assert all(sha(f)==h for f,h in proof["sources"].items())
    admitted=eligible(proof["metrics"])
    write(OUT/"admission.json",dict(utc=now(),admitted=admitted,metrics=proof["metrics"],
                    action_limit=FIXED_ACTION_FACTOR,edge_limit=FIXED_EDGE_FACTOR,
                    check_only_original_clean=True,result_never_uses_plus=True,evidence=sha(proof_file)))
    if not admitted:
        return False
    files={ARMS[0]:capped.PLAN,ARMS[1]:control.PLAN}
    plans={arm:read(path) for arm,path in files.items()}
    base=endpoint.train.checked()
    assert plans[ARMS[0]]["schedule"]==base["schedule"] and plans[ARMS[1]]["native_plan"]==base["identity_sha256"]
    candidate_files=(capped.BASE/"verified_stage_10750.json",
                     capped.BASE/"GPU_7233342_full/checkpoint_10750_receipt.json")
    native_finished=control.BASE/f"GPU_{NATIVE_JOB}/completed.json"
    candidate,cap_receipt=map(read,candidate_files)
    native=read(native_finished)
    assert candidate["checkpoint"]==cap_receipt["sha256"] and candidate["confirmed_updates"]==750
    assert native["actual_updates"]==750 and native["all_archived_action_video_losses_bitwise"] and native["restore_exact"]
    receipts={ARMS[0]:cap_receipt,ARMS[1]:native["receipt"]}
    manifest,protocol=endpoint.REFERENCE.checked()
    assert manifest["case_ids"]==base["cases"] and protocol["identity_sha256"]==base["protocol"]
    limits=endpoint.quota()
    assert limits["hard_limit_bytes"]-limits["used_bytes"]>=2*endpoint.shared.hard.LOCAL_BYTES
    assert limits["file_limit"]-limits["files"]>=6000
    source_paths=[Path(__file__),BASE/"GPU.sbatch",BASE/"CPU.sbatch",*files.values(),proof_file,
                  *candidate_files,native_finished,endpoint.REFERENCE.MANIFEST,endpoint.RENDERER.CONTRACT]
    sources={str(f):sha(f) for f in source_paths}
    arms={}
    for arm in ARMS:
        receipt=receipts[arm]
        p=dict(utc=now(),arm=arm,point=dict(step=STAGE,receipt=receipt,
                           fingerprint=payload_identity(receipt,plans[arm])),train_plan=str(files[arm]),
               cases=manifest["case_ids"],protocol=protocol["identity_sha256"],
               clean_fixture=manifest["fixtures"]["clean_t00_i07"],replan_steps=8,
               renderer=endpoint.RENDERER.checked(endpoint.RENDERER.CONTRACT)["identity_sha256"],
               sources=sources,original_clean_fit_only=True,shared_writes=0,plus_not_used_for_fit=True)
        p["identity_sha256"]=digest(p)
        destination=OUT/arm/"plan.json"
        assert not destination.exists()
        write(destination,p)
        arms[arm]=dict(path=str(destination),identity_sha256=p["identity_sha256"])
    r=dict(utc=now(),arms=arms,protocol=protocol["identity_sha256"],stage=STAGE,
           candidate_clean_minimum=0,development_only=True,clean_only_admission=True)
    r["identity_sha256"]=digest(r)
    write(REGISTRY,r)
    return True


@contextmanager
def evaluator(arm):
    directory=OUT/arm
    config=directory/"plan.json"
    with patch.multiple(endpoint.RUNNER,BASE=BASE,OUT=directory,PLAN=config,ARM=arm,
                        ASSET_ROOT=directory/"private_rollouts",LAST=STAGE,EVAL_BYTES=endpoint.shared.hard.LOCAL_BYTES,
                        fit_plan=lambda:read(read(config)["train_plan"]),Budget=endpoint.shared.hard.case_budget):
        yield


def summarize(registry):
    results,sources={},{}
    for arm in ARMS:
        plan=read(registry["arms"][arm]["path"])
        rows=[]
        for shard in range(7):
            path=OUT/arm/f"verified_shard{shard}.json"
            proof=read(path)
            assert proof["eval_plan_sha256"]==plan["identity_sha256"] and len(proof["rows"])==20
            assert observe(proof["job"])==("COMPLETED","0:0")
            assert all(r["checkpoint_sha256"]==plan["point"]["receipt"]["sha256"] for r in proof["rows"])
            rows.extend(proof["rows"])
            sources[str(path)]=sha(path)
        assert [r["case_id"] for r in rows]==plan["cases"]
        results[arm]=rows
    assert all(a[k]==b[k] for a,b in zip(*results.values(),strict=True) for k in endpoint.IDENTITY)
    scores={}
    for label,count in endpoint.BY_CATEGORY.items():
        cohort=[r for rows in results.values() for r in rows if r["category"]==label or label=="OOD" and r["suite"]=="plus"]
        assert len(cohort)==2*count
        scores[label]=dict(**paired(cohort,ARMS[1],ARMS[0]),task_cluster_95pp=cluster_interval(cohort,ARMS[1],ARMS[0]),
                           successes={arm:sum(r["success"] for r in cohort if r["arm"]==arm) for arm in ARMS})
    dst=OUT/"paired.json"
    assert not dst.exists()
    write(dst,dict(utc=now(),registry=registry["identity_sha256"],metrics=scores,rows=results,sources=sources,
                   original_clean_only=True,development_only=True,same_budget=750))


def dispatch():
    OUT.mkdir(exist_ok=True)
    if not REGISTRY.is_file() and not freeze():
        return
    with patch.multiple(endpoint.shared,BASE=BASE,OUT=OUT,REGISTRY=REGISTRY,ARMS=ARMS,
                        evaluator=evaluator,summarize=summarize):
        endpoint.shared.dispatch()


def score(arm,shard):
    with evaluator(arm),patch.object(endpoint.RENDERER,"score_cases",endpoint.shared.hard.compact_video.score_cases):
        endpoint.RUNNER.score(shard)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    mode=cli.add_subparsers(dest="stage",required=True)
    mode.add_parser("dispatch")
    gpu=mode.add_parser("score")
    gpu.add_argument("arm",choices=ARMS)
    gpu.add_argument("shard",type=int,choices=range(7))
    args=cli.parse_args()
    dispatch() if args.stage=="dispatch" else score(args.arm,args.shard)
