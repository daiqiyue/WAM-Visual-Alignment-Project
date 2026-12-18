"""Read only independently verified paired shards of the four fixed 5k endpoints."""

from argparse import ArgumentParser
from pathlib import Path

from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v166_clean_object_motion_readout.probe import slurm_done
from v331_current_spatial_edges import evaluate
from v338_dinov3_spatial_gradient_cap.factorial import ARMS


BASE = Path(__file__).resolve().parent


def run(name):
    branch = ARMS[name]
    folder = branch / "development"
    arm = evaluate.ARM
    source = folder / arm / "plan.json"
    plan = evaluate.read(source)
    training_proof = branch / "verified.json"
    trained = evaluate.read(training_proof)
    candidate_sha = trained["point"]["receipt"]["sha256"]
    assert candidate_sha == plan["point"]["receipt"]["sha256"] and plan["point"]["step"] == 15000
    assert trained["actual_updates"] == 5000 and trained["complete_restore"]
    old = evaluate.read(evaluate.ANCHOR)
    assert old["protocol"] == plan["protocol"] and old["complete_protocol"]
    assert [r["case_id"] for r in old["rows"]] == plan["cases"]
    initial = {r["case_id"]: dict(r, arm="common_10k", success=r["candidate"]) for r in old["rows"]}
    native_sha = trained["matched_point"]["receipt"]["sha256"]
    sources = {str(p): sha(p) for p in (source, training_proof, evaluate.ANCHOR)}
    cohort = []
    shards = []
    for index in range(7):
        new_path = folder / arm / f"verified_shard{index}.json"
        if not new_path.is_file():
            continue
        control_path = evaluate.MATCHED / new_path.name
        new, control = [evaluate.read(p) for p in (new_path, control_path)]
        for proof in (new, control):
            slurm_done(proof["job"])
        assert new["eval_plan_sha256"] == plan["identity_sha256"]
        for p, proof, expected_sha in ((new_path, new, candidate_sha), (control_path, control, native_sha)):
            assert [r["case_id"] for r in proof["rows"]] == plan["cases"][20 * index:20 * (index + 1)]
            assert all(r["checkpoint_sha256"] == expected_sha for r in proof["rows"])
            sources[str(p)] = sha(p)
        for a, b in zip(new["rows"], control["rows"], strict=True):
            c = initial[a["case_id"]]
            assert all(a[k] == b[k] == c[k] for k in evaluate.IDENTITY)
            cohort.extend([dict(a, arm=name), dict(b, arm="matched_native"), c])
        shards.append(index)
    if not shards:
        print("No independently verified candidate shards yet.", flush=True)
        return
    metrics = {}
    for group, expected in evaluate.BY_CATEGORY.items():
        batch = [r for r in cohort if r["category"] == group or (group == "OOD" and r["suite"] == "plus")]
        cases = len(batch) // 3
        assert 3 * cases == len(batch) and cases <= expected
        if not cases:
            continue
        scores = {label: sum(r["success"] for r in batch if r["arm"] == label)
                  for label in (name, "matched_native", "common_10k")}
        contrast = {}
        for ref in ("matched_native", "common_10k"):
            pair = [r for r in batch if r["arm"] in (name, ref)]
            contrast[ref] = paired(pair, ref, name)
            if cases == expected:
                contrast[ref]["task_cluster_95pp"] = cluster_interval(pair, ref, name)
        metrics[group] = dict(cases=cases, total=expected, successes=scores, paired=contrast)
        print(group, cases, expected, scores, flush=True)
    result = dict(utc=now(), branch=name, endpoint_additional_updates=5000, shared_completed_shards=shards,
                  full_fixed_development=shards==list(range(7)), original_clean_training_only=True,
                  metrics=metrics, verified_rows=cohort, source_sha256=sources)
    label = "".join(map(str, shards))
    destination = BASE / f"{name}_shards_{label}.json"
    if not destination.exists():
        write(destination, result)
    else:
        stored = evaluate.read(destination)
        assert all(stored[k] == value for k, value in result.items() if k != "utc")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("branch", choices=ARMS)
    run(parser.parse_args().branch)
