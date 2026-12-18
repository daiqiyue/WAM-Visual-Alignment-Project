"""Score the frozen projection candidate directly, then pair with both early references."""

from argparse import ArgumentParser
from contextlib import contextmanager
import os
from pathlib import Path
import time
from unittest.mock import patch

from v33.common import digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v110_key_selected_evaluation.dispatch_ood import observe
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import evaluate as endpoint
from v343_spatial_early_recovery import evaluate as early

from . import experiment


BASE = experiment.BASE
OUT = BASE / "development"
REGISTRY = OUT / "registry.json"
ARM = "action_projection"
REFERENCE_NAMES = early.ARMS
ARMS = (ARM,)
REFERENCE_DISPATCHER = "7233748"
SCREEN_DECISION = endpoint.BASE / "development/verified_clean_comparison.json"


def freeze(audit_job):
    slurm_done(audit_job)
    proof_path = BASE / "verified.json"
    proof = read(proof_path)
    training = experiment.checked()
    assert proof["plan"] == training["identity_sha256"] and proof["clean_only_admission"] and proof["no_rollouts"]
    assert proof["steps"] == 750 and proof["held_episodes"] == 71
    assert all(sha(f) == h for f, h in proof["sources"].items())
    reason = read(SCREEN_DECISION)
    assert reason["candidate_success"] == reason["matched_native_success"] == 20
    assert all(sha(f) == h for f, h in reason["source_sha256"].items())
    baseline = read(early.OUT / "registry.json")
    manifest, protocol = endpoint.REFERENCE.checked()
    assert baseline["protocol"] == training["protocol"] == protocol["identity_sha256"]
    assert training["cases"] == manifest["case_ids"] and len(training["cases"]) == 140
    point = proof["checkpoint"]
    assert point["step"] == experiment.STAGE and point["full_restore_exact"]
    assert sha(point["receipt"]["path"]) == point["receipt"]["sha256"]
    available = endpoint.quota()
    space = os.statvfs(BASE)
    assert min(available["hard_limit_bytes"] - available["used_bytes"], space.f_bavail * space.f_frsize) >= endpoint.shared.hard.LOCAL_BYTES
    assert min(available["file_limit"] - available["files"], space.f_favail) >= 3000
    paths = (Path(__file__), BASE / "SCORE_GPU.sbatch", BASE / "DEVELOPMENT_CPU.sbatch", SCREEN_DECISION,
             experiment.PLAN, proof_path, early.OUT / "registry.json",
             endpoint.REFERENCE.MANIFEST, endpoint.RENDERER.CONTRACT)
    evaluation = dict(utc=now(), arm=ARM, point=point, cases=training["cases"],
                      protocol=training["protocol"], clean_fixture=manifest["fixtures"]["clean_t00_i07"],
                      renderer=endpoint.RENDERER.checked(endpoint.RENDERER.CONTRACT)["identity_sha256"],
                      replan_steps=8, sources={str(f): sha(f) for f in paths},
                      original_clean_fit_only=True, shared_writes=0, plus_not_used_for_fit=True)
    evaluation["identity_sha256"] = digest(evaluation)
    destination = OUT / ARM / "plan.json"
    assert not destination.exists()
    write(destination, evaluation)
    registry = dict(utc=now(), arms={ARM: dict(path=str(destination), identity_sha256=evaluation["identity_sha256"])},
                    protocol=training["protocol"], candidate_clean_minimum=0,
                    development_only=True, same_budget=750)
    registry["identity_sha256"] = digest(registry)
    write(OUT / "admission.json", dict(utc=now(), admitted=True,
          passed_predeclared_clean_screen=proof["admit_direct_development"],
          selection_inputs="none; fixed recovered checkpoint",
          validation=dict(path=str(proof_path), sha256=sha(proof_path)),
          source_for_scoring_independent_of_offline_screen=str(SCREEN_DECISION)))
    write(REGISTRY, registry)


@contextmanager
def evaluator(arm):
    assert arm == ARM
    directory = OUT / arm
    with patch.multiple(endpoint.RUNNER, BASE=BASE, OUT=directory, PLAN=directory / "plan.json",
                        ARM=arm, ASSET_ROOT=directory / "private_rollouts", LAST=experiment.STAGE,
                        EVAL_BYTES=endpoint.shared.hard.LOCAL_BYTES, fit_plan=experiment.checked,
                        Budget=endpoint.shared.hard.case_budget):
        yield


def compare(registry):
    baseline_path = early.OUT / "paired.json"
    while not baseline_path.exists():
        current = observe(REFERENCE_DISPATCHER)
        if current[0] not in ("PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "not_yet_visible"):
            if not baseline_path.exists():
                # Candidate shards are already independently retained.
                raise RuntimeError(f"Reference dispatcher exited as {current} without a full paired result")
        time.sleep(25)
    baseline = read(baseline_path)
    assert baseline["development_only"] and baseline["same_budget"] == 750 and baseline["original_clean_only"]
    assert all(sha(f) == h for f, h in baseline["sources"].items())
    plan = read(registry["arms"][ARM]["path"])
    assert baseline["registry"] == read(early.OUT / "registry.json")["identity_sha256"]
    sources = {str(baseline_path): sha(baseline_path)}
    candidate = []
    for shard in range(7):
        path = OUT / ARM / f"verified_shard{shard}.json"
        record = read(path)
        slurm_done(record["job"])
        assert record["eval_plan_sha256"] == plan["identity_sha256"] and len(record["rows"]) == 20
        assert all(r["arm"] == ARM and r["checkpoint_sha256"] == plan["point"]["receipt"]["sha256"] for r in record["rows"])
        candidate.extend(record["rows"])
        sources[str(path)] = sha(path)
    assert [r["case_id"] for r in candidate] == plan["cases"]
    raw = {ARM: candidate, **{arm: baseline["rows"][arm] for arm in REFERENCE_NAMES}}
    assert all([r["case_id"] for r in rows] == plan["cases"] for rows in raw.values())
    assert all(a[k] == b[k] == c[k] for a, b, c in zip(*raw.values(), strict=True) for k in endpoint.IDENTITY)
    metrics = {}
    for group, count in endpoint.BY_CATEGORY.items():
        batch = {arm: [r for r in rows if r["category"] == group or (group == "OOD" and r["suite"] == "plus")]
                 for arm, rows in raw.items()}
        assert all(len(rows) == count for rows in batch.values())
        effects = {}
        for reference in REFERENCE_NAMES:
            cohort = batch[reference] + batch[ARM]
            effects[reference] = dict(**paired(cohort, reference, ARM),
                                      task_cluster95pp=cluster_interval(cohort, reference, ARM))
        metrics[group] = dict(cases=count, successes={arm: sum(r["success"] for r in rows) for arm, rows in batch.items()},
                              contrasts=effects)
    assert not (OUT / "paired.json").exists()
    write(OUT / "paired.json", dict(utc=now(), registry=registry["identity_sha256"],
                                    direct_policy=True, development_only=True, same_budget=750,
                                    metrics=metrics, sources=sources, rows=raw))


def dispatch(job):
    OUT.mkdir(exist_ok=True)
    if not REGISTRY.is_file():
        freeze(job)
    shared = endpoint.shared
    submit = shared.submit

    def submit_score(args):
        assert Path(args[-3]) == BASE / "GPU.sbatch" and args[-2] == ARM
        return submit([*args[:-3], str(BASE / "SCORE_GPU.sbatch"), *args[-2:]])

    with patch.multiple(shared, BASE=BASE, OUT=OUT, REGISTRY=REGISTRY, ARMS=ARMS,
                        evaluator=evaluator, summarize=compare, submit=submit_score):
        shared.dispatch()


def score(arm, shard):
    with evaluator(arm), patch.object(endpoint.RENDERER, "score_cases", endpoint.shared.hard.compact_video.score_cases):
        endpoint.RUNNER.score(shard)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="stage", required=True)
    mode.add_parser("dispatch").add_argument("job")
    gpu = mode.add_parser("score")
    gpu.add_argument("arm", choices=ARMS)
    gpu.add_argument("shard", type=int, choices=range(7))
    args = parser.parse_args()
    if args.stage == "dispatch":
        dispatch(args.job)
    else:
        score(args.arm, args.shard)
