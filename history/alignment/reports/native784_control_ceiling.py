"""Measure retrospective coverage of completed policies on the fixed exposed development trials."""

from collections import Counter
import csv
from itertools import combinations
from pathlib import Path

from v33.common import now, sha, write
from v224_pose_surface_prior.paired_progress import ANCHOR, IDENTITY, read


REPORTS = Path(__file__).resolve().parent
ALIGNMENT = REPORTS.parent
OLD = REPORTS / "fixed_development_completed_matrix_20261120_et1236_waypoint.json"
NATIVE = REPORTS / "verified_native784_prefix_140_140_140_140_140_140_20261121.json"
SIGNED = {
    "v168_clean_object_motion_alignment": "object_motion",
    "v173_full_motion_alignment": "full_motion",
    "v180_dense_wrist_policy": "dense_wrist",
    "v184_query_free_wrist_policy": "v184",
    "v188_inference_grounded_policy": "inference_grounded",
    "v191_motion_choice_policy": "motion_choice",
}
PAIRED = {
    "v202_joint_response_training": ("joint_response", "metadata"),
    "v210_foreground_direct_trial": ("foreground", "foreground_video"),
}
FIELDS = ("case_id", "task_index", "category", "suite", "perturbation", "init_state_id", "policy_seed")


def validate_file(path, sources):
    data = read(path)
    collected = data["sources"] if "sources" in data else data["source_sha256"]
    for source, checksum in collected.items():
        if source not in sources:
            assert sha(source) == checksum, source
            sources[source] = checksum
        else:
            assert sources[source] == checksum, source
    sources[str(path)] = sha(path)
    return data


def checked_guard(path, case, score, checkpoint=None):
    metadata = read(path)
    guard = read(path.with_name("canonical_start_guard.json"))
    assert metadata["status"] == "completed" and not metadata["exceptions"] and guard["passed"], path
    assert metadata["reset_and_all_chunk_seeds_verified"]
    assert metadata.get("policy_seed", metadata.get("initialization_seed")) == 7
    assert metadata["case_id"] == case and int(metadata["success"]) == score
    if checkpoint is not None:
        assert metadata["checkpoint_sha256"] == checkpoint
    return guard["actual"]


def coverage(keys, outcomes):
    counts = {method: sum(row[key] for key in keys) for method,row in outcomes.items()}
    unique_union = {key for key in keys if any(score[key] for score in outcomes.values())}
    return dict(cases=len(keys), best_single=max(counts.values()), best_settings=sorted(
                method for method,n in counts.items() if n == max(counts.values())),
                retrospective_union=len(unique_union), failed_by_every_setting=sorted(set(keys)-unique_union))


def top_unions(keys, outcomes):
    bits = {name: sum(row[key] << i for i, key in enumerate(keys)) for name,row in outcomes.items()}
    return {str(n): dict(cases=best[0], settings=list(best[1])) for n in (2, 3) if (
        best := max(((summed_bits(methods, bits), methods) for methods in combinations(sorted(bits), n)),
                    key=lambda item: item[0]))}


def summed_bits(methods, bits):
    joint = 0
    for name in methods:
        joint |= bits[name]
    return joint.bit_count()


def main():
    sources = {}
    anchor = validate_file(ANCHOR, sources)
    assert anchor["complete_protocol"] and len(anchor["rows"]) == 140
    canonical = {r["case_id"]: r for r in anchor["rows"]}
    guards = {key: checked_guard(Path(row["candidate_video"]).with_name("metadata.json"), key,
                                row["candidate"], anchor["checkpoints"]["candidate"])
              for key,row in canonical.items()}
    outcomes = {}

    initial = validate_file(OLD, sources)
    prior = ALIGNMENT / "v100_native_relation_evaluation/full_results/rollouts.csv"
    assert str(prior) in initial["source_sha256"]
    with prior.open(newline="") as source:
        rows = [r for r in csv.DictReader(source) if r["arm"] == "none"]
    assert {r["case_id"] for r in rows} == set(canonical) and len(rows) == 140
    for row in rows:
        key = row["case_id"]
        assert all(str(canonical[key][k]) == row[k] for k in FIELDS)
        path = Path(row["metadata"])
        assert sha(path) == row["metadata_sha256"]
        assert checked_guard(path, key, int(row["success"]), row["checkpoint_sha256"]) == guards[key]
    for arm in initial["rates"]:
        outcomes[arm] = {r["case_id"]: int(r["scores"][arm]) for r in initial["rows"]}

    for folder, method in SIGNED.items():
        name = "verified_paired_10k_clean20_plus120.json"
        data = validate_file(ALIGNMENT / folder / "development" / name, sources)
        assert data["complete_protocol"] and data["protocol"] == anchor["protocol"]
        for row in data["rows"]:
            key = row["case_id"]
            assert all(row[field] == canonical[key][field] for field in (*FIELDS, "protocol_sha256"))
            path = Path(row["candidate_video"]).with_name("metadata.json")
            assert checked_guard(path, key, row["candidate"], data["checkpoints"]["candidate"]) == guards[key]
        outcomes[method] = {row["case_id"]: int(row["candidate"]) for row in data["rows"]}

    for folder, (method, video) in PAIRED.items():
        data = validate_file(ALIGNMENT / folder / "development/paired_verified_prefix_plus120.json", sources)
        assert data["full_protocol"] and data.get("protocol", anchor["protocol"]) == anchor["protocol"]
        for row in data["rows"]:
            key = row["case_id"]
            path = Path(row[video]).with_name("metadata.json")
            meta = read(path)
            assert all(canonical[key][k] == meta[k] for k in ("task_index", "category", "init_state_id", "protocol_sha256"))
            assert checked_guard(path, key, row[method]) == guards[key]
        outcomes[method] = {row["case_id"]: int(row[method]) for row in data["rows"]}

    current = validate_file(NATIVE, sources)
    assert current["protocol"] == anchor["protocol"]
    for method, record in current["samples"].items():
        assert record["accepted_shard_trials"] == 140
        for row in record["rows"]:
            assert all(row[field] == canonical[row["case_id"]][field] for field in IDENTITY)
        outcomes[method] = {row["case_id"]: int(row["candidate_success"]) for row in record["rows"]}

    assert len(outcomes) == len(initial["rates"]) + len(SIGNED) + len(PAIRED) + len(current["samples"])
    assert all(set(row) == set(canonical) and set(row.values()) <= {0, 1} for row in outcomes.values())
    assert Counter(r["category"] for r in canonical.values()) == {
        "Clean": 20, "Light Conditions": 40, "Background Textures": 40, "Sensor Noise": 40}
    groups = {name: [key for key,r in canonical.items() if name in (r["category"], r["suite"])]
              for name in ("Clean", "plus", "Light Conditions", "Background Textures", "Sensor Noise")}
    results = {group: coverage(keys,outcomes) for group,keys in groups.items()}
    by_task = {str(task): {group: coverage([key for key in keys if canonical[key]["task_index"] == task], outcomes)
                           for group,keys in groups.items()} for task in range(10)}
    output = REPORTS / "native784_control_ceiling_20261121.json"
    assert not output.exists()
    write(output, dict(utc=now(), status="completed", settings=len(outcomes), scored_trials=len(outcomes)*140,
                       outcome_vectors=len({tuple(row[k] for k in canonical) for row in outcomes.values()}),
                       scope="known completed settings on the exposed fixed development cases; earlier v100 protocol label differs but starts and seed matched",
                       interpretation="retrospective coverage of already scored trajectories; no oracle or deployment result",
                       metrics=results, by_task=by_task, best_2_3_plus_unions=top_unions(groups["plus"],outcomes),
                       best_2_3_background_unions=top_unions(groups["Background Textures"],outcomes),
                       rows={key: {method: values[key] for method,values in outcomes.items()} for key in canonical},
                       sources=sources, training_updates=0, new_rollouts=0))
    print(output, flush=True)
    for k,v in results.items():
        print(k, v["best_single"], v["retrospective_union"], v["cases"], flush=True)


if __name__ == "__main__":
    main()
