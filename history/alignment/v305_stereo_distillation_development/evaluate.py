"""Run a paired, immutable clean/Plus development evaluation of v303 endpoints."""
from argparse import ArgumentParser
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

from v33.common import digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v110_key_selected_evaluation.dispatch_ood import observe
from v227_clean_metric_geometry.depth import read
from v300_soft_stereo_closed_loop import evaluate as shared
from v303_stereo_attention_distill import train

BASE = Path(__file__).resolve().parent
OUT = BASE / "development"
REGISTRY = OUT / "registry.json"
ARMS = ("stereo_distillation", "matched_native")
STEP = train.START + train.STEPS
RUNNER = shared.OBS
REFERENCE = shared.hard.reference
RENDERER = shared.hard.renderer
ARM_BYTES = shared.hard.LOCAL_BYTES
AUDIT = train.BASE / "verified.json"
NODE_PROOFS = ((7230014, "compute-node"),
               (7230310, "compute-node"),
               (7229888, "compute-node"))
IDENTITY = ("case_id", "suite", "category", "task_index", "init_state_id",
            "policy_seed", "protocol_sha256")


def qualified_nodes(_protocol):
    return [node for _, node in NODE_PROOFS]


def quota():
    output = subprocess.check_output(["lfs", "quota", "-u", str(os.getuid()), "/path/to/workspace"], text=True)
    row = next(line.split() for line in output.splitlines() if line.lstrip().startswith("/path/to/workspace"))
    used, limit, files, ilim = (int(row[i]) for i in (1, 3, 5, 7))
    return dict(used_bytes=used*1024, hard_limit_bytes=limit*1024, files=files, file_limit=ilim)


def freeze():
    assert not REGISTRY.exists()
    verified, training = read(AUDIT), train.checked()
    assert verified["plan"] == training["identity_sha256"] and verified["qualification_passed"]
    assert verified["actual_updates_each"] == train.STEPS and verified["new_rollouts"] == 0
    assert verified["independent_clean_fit_and_validation"] and training["teacher_available_only_in_loss"]
    assert training["original_clean_only"] and training["unchanged_native_action_architecture"]
    assert observe("7230333") == ("COMPLETED", "0:0")
    raw = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", "7230332",
                                   "-o", "JobID,JobIDRaw,State,ExitCode"], text=True).splitlines()
    actual_jobs = {job: raw_job for job,raw_job,state,code in map(lambda r:r.split("|"),raw)
                   if (state,code) == ("COMPLETED","0:0")}
    for i,arm in enumerate(train.ARMS):
        assert actual_jobs[f"7230332_{i}"] == verified["jobs"][str(i)]
    for job, node in NODE_PROOFS:
        row = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", str(job), "-o",
                                       "JobID,State,ExitCode,NodeList"], text=True).strip().splitlines()
        assert [str(job), "COMPLETED", "0:0", node] in [r.split("|") for r in row]
    manifest, protocol = REFERENCE.checked()
    anchor = shared.hard.pairing.ANCHOR
    archived = read(anchor)
    assert archived["complete_protocol"] and archived["protocol"] == protocol["identity_sha256"]
    assert [r["case_id"] for r in archived["rows"]] == manifest["case_ids"]
    assert archived["checkpoints"]["candidate"] == training["initial"]["receipt"]["sha256"]
    assert len(manifest["case_ids"]) == 140
    points, receipts = {}, []
    for arm in ARMS:
        receipt = verified["receipts"][arm]
        checkpoint = Path(receipt["path"])
        evidence = checkpoint.with_name("completed.json")
        report = read(evidence)
        assert report["arm"] == arm and report["receipt"] == receipt
        assert report["restore_exact"] and report["plan"] == verified["plan"]
        assert report["original_clean_only"] and report["no_teacher_in_policy"]
        assert report["actual_updates"] == train.STEPS and report["coverage"]["unique_episodes"] == 308
        assert report["job"] == verified["jobs"][str(train.ARMS.index(arm))]
        assert checkpoint.stat().st_size == receipt["bytes"] and sha(checkpoint) == receipt["sha256"]
        points[arm] = dict(step=STEP, receipt=receipt, fingerprint=report["fingerprint"], full_restore_exact=True)
        receipts.append(evidence)
    assert points[ARMS[0]]["fingerprint"] != points[ARMS[1]]["fingerprint"]
    free = quota()
    fs = os.statvfs(BASE)
    assert 2*ARM_BYTES <= min(free["hard_limit_bytes"]-free["used_bytes"], fs.f_bavail*fs.f_frsize)
    assert 6000 <= min(free["file_limit"]-free["files"], fs.f_favail)
    sources = (Path(__file__), BASE/"CPU.sbatch", BASE/"GPU.sbatch",
               Path(shared.__file__), Path(RUNNER.__file__), Path(shared.hard.compact_video.__file__),
               Path(shared.hard.locked_policy.__file__), AUDIT, train.PLAN, anchor, REFERENCE.MANIFEST,
               RENDERER.CONTRACT, *receipts)
    registry = dict(utc=now(), arms={}, protocol=protocol["identity_sha256"], sources={str(p):sha(p) for p in sources},
                    comparison="fixed matched 10512-step endpoints, no further updates",
                    selection="pre-existing clean-only held-out gate; finish all six development Plus shards if clean >=19/20",
                    candidate_clean_minimum=19, original_clean_fit_only=True, plus_not_used_for_fit=True,
                    private_quota=free, private_bound_per_arm_bytes=ARM_BYTES, shared_writes=0)
    for arm in ARMS:
        path = OUT/arm/"plan.json"
        assert not path.exists()
        p = dict(utc=now(), arm=arm, point=points[arm], cases=manifest["case_ids"], protocol=registry["protocol"],
                 clean_fixture=manifest["fixtures"]["clean_t00_i07"],
                 renderer=RENDERER.checked(RENDERER.CONTRACT)["identity_sha256"], replan_steps=8,
                 original_clean_fit_only=True, plus_not_used_for_fit=True, sources=registry["sources"])
        p["identity_sha256"] = digest(p)
        write(path,p)
        registry["arms"][arm] = dict(path=str(path), identity_sha256=p["identity_sha256"])
    registry["identity_sha256"] = digest(registry)
    write(REGISTRY,registry)


@contextmanager
def evaluator(arm):
    directory = OUT/arm
    with patch.multiple(RUNNER, BASE=BASE, OUT=directory, PLAN=directory/"plan.json", ARM=arm,
                        ASSET_ROOT=directory/"private_rollouts", LAST=STEP, EVAL_BYTES=ARM_BYTES,
                        fit_plan=lambda:read(train.PLAN), Budget=shared.hard.case_budget):
        yield


def summarize(registry):
    arm_rows, evidence = {}, {}
    for arm in ARMS:
        p = read(registry["arms"][arm]["path"])
        with evaluator(arm):
            rows = []
            for shard in range(7):
                path = RUNNER.proof(shard)
                proof = read(path)
                assert proof["eval_plan_sha256"] == p["identity_sha256"]
                assert observe(proof["job"]) == ("COMPLETED", "0:0")
                evidence[str(path)] = sha(path)
                assert all(r["checkpoint_sha256"] == p["point"]["receipt"]["sha256"] for r in proof["rows"])
                rows.extend(proof["rows"])
            assert [r["case_id"] for r in rows] == p["cases"]
            arm_rows[arm] = rows
    candidate,control = (arm_rows[a] for a in ARMS)
    assert len(candidate) == len(control) == 140
    for a,b in zip(candidate,control,strict=True):
        assert all(a[key] == b[key] for key in IDENTITY)
    metrics = {}
    for group in ("Clean", "OOD", "Light Conditions", "Background Textures", "Sensor Noise"):
        rows = [r for r in (*control,*candidate) if r["category"]==group or (group=="OOD" and r["suite"]=="plus")]
        metrics[group] = dict(**paired(rows,ARMS[1],ARMS[0]),
                              successes={arm:sum(r["success"] for r in rows if r["arm"]==arm) for arm in ARMS},
                              task_cluster_95pp=cluster_interval(rows,ARMS[1],ARMS[0]))
    write(OUT/"paired.json",dict(utc=now(), registry=registry["identity_sha256"], complete_development_only=True,
                                 teacher_in_deployment=False, new_optimizer_updates=0, sources=evidence,
                                 metrics=metrics, rows=arm_rows))


def dispatch():
    if not REGISTRY.is_file():
        freeze()
    with patch.multiple(shared, BASE=BASE, OUT=OUT, REGISTRY=REGISTRY, ARMS=ARMS, evaluator=evaluator,
                        summarize=summarize, qualified_nodes=qualified_nodes):
        shared.dispatch()


def score(arm,shard):
    with evaluator(arm), patch.object(RENDERER, "score_cases", shared.hard.compact_video.score_cases):
        RUNNER.score(shard)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","dispatch","score"))
    parser.add_argument("arm",nargs="?",choices=ARMS)
    parser.add_argument("shard",nargs="?",type=int,choices=range(7))
    args = parser.parse_args()
    if args.stage == "score":
        score(args.arm,args.shard)
    elif args.stage == "dispatch":
        dispatch()
    else:
        freeze()
